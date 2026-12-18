# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TransNetV2 stages: download and GPU admission, native-cadence decoding, scene policy, and source outcomes."""

import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import av
import numpy as np
import pyarrow as pa
import pytest
import ray
import torch
from botocore.exceptions import ClientError
from ray.data import ActorPoolStrategy
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data.context import DataContext

from cosmos_curator.core.utils import environment
from cosmos_curator.models import transnetv2 as model_module
from cosmos_curator.models.registry import resolve_registered_model
from cosmos_curator.next.append.attempts import AppendAttempt, reconcile_and_select_attempt
from cosmos_curator.next.append.execution import checkpointed_processing
from cosmos_curator.next.core.fanout_checkpoints import FANOUT_RESUME_COLUMN, FANOUT_RESUME_FIELD
from cosmos_curator.next.core.ray_autoscaling import ReleasePendingDownloadActors
from cosmos_curator.next.filters.base import FilterFrame
from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.collector import FilterFrameCollector
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.contracts import FILTER_RESULTS_FIELD, FilterResult
from cosmos_curator.next.filters.frames import GPU_FRAMES_TYPE, GpuFrames, frames_column
from cosmos_curator.next.filters.gates import SourceGatesConfig
from cosmos_curator.next.filters.object_presence.config import ObjectPresenceFilterConfig
from cosmos_curator.next.filters.stage import FrameFilterStage
from cosmos_curator.next.media.decoded_frames import DECODED_FRAMES_TYPE, DecodedFrames
from cosmos_curator.next.media.failures import InvalidMediaError, UnsupportedMediaError
from cosmos_curator.next.media.fetch import FetchMediaBytes
from cosmos_curator.next.media.ffmpeg import VideoMetadata, probe_video_path
from cosmos_curator.next.recipes.video_cut import pipeline, transnetv2, transnetv2_nvdec
from cosmos_curator.next.recipes.video_cut.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_cut.config import (
    ExecutionConfig,
    ResolvedVideoCutConfig,
    TransNetV2Config,
)
from cosmos_curator.next.recipes.video_cut.contracts import (
    SOURCE_SCHEMA,
    make_source_id,
    make_span_id,
    validate_source_results,
)
from cosmos_curator.next.recipes.video_cut.discovery import discover_items
from cosmos_curator.next.utils import media_reader
from tests.cosmos_curator.next.filters.helpers import PlainConfig, SideDataProbe, VectorConfig
from tests.cosmos_curator.next.gpu_filter_fakes import FakeGpuFilterConfig, stub_gpu_filter
from tests.cosmos_curator.next.recipes.video_cut.conftest import SOURCE_URIS

_URI = "s3://test-bucket/source.mp4"


@pytest.fixture
def downloaded_source(video_path: Path) -> dict[str, Any]:
    """Return the decode-task input for one successfully downloaded fixture video."""
    return {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "listed_size_bytes": video_path.stat().st_size,
        "media_bytes": video_path.read_bytes(),
        "media_error": None,
    }


@pytest.fixture
def blocky_video_path(tmp_path: Path) -> Path:
    """Encode a tiny source whose eight-pixel boundaries dominate its interiors."""
    path = tmp_path / "blocky.mp4"
    tiles = np.indices((6, 8)).sum(axis=0) % 2
    frame_rgb = np.repeat(np.repeat(tiles, 8, axis=0), 8, axis=1)
    frame_rgb = np.repeat((frame_rgb * 255).astype(np.uint8)[..., np.newaxis], 3, axis=2)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(4):
            frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 25)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


def _blockiness_block(*, max_score: float | None, evaluate_all: bool = False) -> FilterBlockConfig:
    """Build one blockiness filter block for decode integration tests."""
    return FilterBlockConfig(
        evaluate_all=evaluate_all,
        filters=(
            BlockinessFilterConfig(
                kind="blockiness",
                name="blockiness",
                sample_fps=25.0,
                max_score=max_score,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("transitions", "expected"),
    [
        ([False, False, False, False], [(0, 1_000_000_000), (1_000_000_000, 1_300_000_000)]),
        ([False, True, False, False], [(0, 200_000_000), (700_000_000, 1_300_000_000)]),
        ([True, True, False, True], [(700_000_000, 1_000_000_000)]),
        ([True, True, True, True], []),
    ],
)
def test_scene_boundaries_use_timestamps_and_include_the_last_frame(
    transitions: list[bool], expected: list[tuple[int, int]]
) -> None:
    """Transition runs are omitted, long scenes tile, and the last scene includes the final decoded frame."""
    spans = transnetv2.scene_spans(
        np.asarray(transitions),
        np.asarray([0, 200_000_000, 700_000_000, 1_000_000_000]),
        duration_ns=2_000_000_000,
        source_frame_rate=30.0,
        split=TransNetV2Config(min_duration_s=0.1, max_duration_s=1.0),
    )
    assert [(span.start_ns, span.end_ns) for span in spans] == expected


def test_final_scene_stops_at_the_late_start_videos_decoded_extent() -> None:
    """No final-scene tile starts beyond the decoded frames, and the last frame remains inside the span."""
    timestamps_ns = np.asarray([0, 500_000_000, 1_000_000_000], dtype=np.int64)
    frame_period_ns = int(timestamps_ns[-1] - timestamps_ns[-2])

    spans = transnetv2.scene_spans(
        np.zeros(len(timestamps_ns), dtype=np.bool_),
        timestamps_ns,
        duration_ns=525_200_000_000,
        source_frame_rate=30.0,
        split=TransNetV2Config(min_duration_s=0.1, max_duration_s=60.0),
    )

    decoded_extent_ns = int(timestamps_ns[-1]) + frame_period_ns
    assert all(span.start_ns < decoded_extent_ns for span in spans)
    assert spans[-1].start_ns <= timestamps_ns[-1] < spans[-1].end_ns


def test_final_scene_normal_source_differs_from_probed_duration_by_at_most_one_frame() -> None:
    """A normal source ends at its decoded extent without moving farther than its final frame period."""
    timestamps_ns = np.asarray([0, 600_000_000, 800_000_000], dtype=np.int64)
    frame_period_ns = int(timestamps_ns[-1] - timestamps_ns[-2])
    duration_ns = 1_100_000_000

    spans = transnetv2.scene_spans(
        np.zeros(len(timestamps_ns), dtype=np.bool_),
        timestamps_ns,
        duration_ns=duration_ns,
        source_frame_rate=30.0,
        split=TransNetV2Config(min_duration_s=0.1, max_duration_s=60.0),
    )

    assert spans[-1].end_ns == int(timestamps_ns[-1]) + frame_period_ns
    assert 0 <= duration_ns - spans[-1].end_ns <= frame_period_ns


def test_single_frame_scene_uses_the_probed_frame_period() -> None:
    """A single decoded frame has no observed spacing, so its source rate supplies the final frame period."""
    spans = transnetv2.scene_spans(
        np.zeros(1, dtype=np.bool_),
        np.zeros(1, dtype=np.int64),
        duration_ns=1_000_000_000,
        source_frame_rate=25.0,
        split=TransNetV2Config(min_duration_s=0.01, max_duration_s=1.0),
    )

    assert [(span.start_ns, span.end_ns) for span in spans] == [(0, 40_000_000)]


def test_short_scenes_and_tails_are_dropped() -> None:
    """The minimum applies to both detected scenes and the remainder of a long scene."""
    timestamps_ns = np.arange(0, 1_300_000_000, 100_000_000, dtype=np.int64)
    transitions = np.zeros(len(timestamps_ns), dtype=np.bool_)
    transitions[1] = True
    spans = transnetv2.scene_spans(
        transitions,
        timestamps_ns,
        duration_ns=1_300_000_000,
        source_frame_rate=10.0,
        split=TransNetV2Config(min_duration_s=0.2, max_duration_s=1.0),
    )
    assert [(span.start_ns, span.end_ns) for span in spans] == [(200_000_000, 1_200_000_000)]


def test_decode_retains_native_pts_and_resizes(video_path: Path) -> None:
    """Decoding does not replace variable frame timing with average-FPS estimates."""
    decoded = transnetv2.decode_source_frames(video_path, threads=1, collector=None)
    assert decoded.frames.shape == (4, 27, 48, 3)
    assert decoded.frames.dtype == np.uint8
    np.testing.assert_array_equal(decoded.pts_ns, [0, 40_000_000, 120_000_000, 240_000_000])


def test_threaded_decode_resizes_frames_in_order(video_path: Path) -> None:
    """A long source's extra decoder threads and resize thread reproduce single-threaded output."""
    decoded = transnetv2.decode_source_frames(video_path, threads=1, collector=None)
    threaded = transnetv2.decode_source_frames(video_path, threads=4, collector=None)
    np.testing.assert_array_equal(threaded.frames, decoded.frames)
    np.testing.assert_array_equal(threaded.pts_ns, decoded.pts_ns)


@pytest.mark.parametrize(
    ("duration_s", "frame_rate", "threads"),
    [(600, 30.0, 1), (700, 30.0, 2), (3600, 30.0, 6), (7200, 60.0, 8), (None, 30.0, 1), (600, None, 1)],
)
def test_long_sources_decode_on_more_threads(duration_s: int | None, frame_rate: float | None, threads: int) -> None:
    """Most sources keep one efficient thread; long ones add threads so they do not hold up a run."""
    media = {"source_duration_ns": None if duration_s is None else duration_s * 1_000_000_000}
    media["source_frame_rate"] = frame_rate
    assert transnetv2.decoder_threads(1, media) == threads
    assert transnetv2.decoder_threads(3, media) == max(3, threads)


def test_local_selection_reads_and_decodes_without_remote_storage(
    config: ResolvedVideoCutConfig, video_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local config and discovery feed the existing source reader and CPU decode stage."""
    settings = config.model_dump(mode="json")
    settings["input"] = {"uris": [str(video_path), video_path.as_uri()]}
    settings["split"] = {"method": "transnetv2"}
    config = ResolvedVideoCutConfig.resolve_data(settings)
    monkeypatch.setattr(
        media_reader, "get_storage_client", lambda *_a, **_k: pytest.fail("local source must not access remote storage")
    )
    source = discover_items(config).to_pylist()
    assert source == [
        {
            "source_id": make_source_id(str(video_path)),
            "source_uri": str(video_path),
            "listed_size_bytes": video_path.stat().st_size,
        }
    ]
    downloaded = FetchMediaBytes(transnetv2.source_media_fetch(config.execution))(source[0])
    assert downloaded["media_bytes"] == video_path.read_bytes()
    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded]), execution=config.execution, gates=None, block=None
    ).to_pylist()[0]
    assert decoded["source_id"] == source[0]["source_id"]
    assert decoded["error_stage"] is None
    assert decoded["source_size_bytes"] == video_path.stat().st_size
    assert decoded["decoded_frames"]["pts_ns"] == [0, 40_000_000, 120_000_000, 240_000_000]


def test_decode_transport_preserves_frames_and_drops_encoded_bytes(
    video_path: Path, downloaded_source: dict[str, Any]
) -> None:
    """Mixed success/error batches carry only small RGB frames and exact PTS across Arrow."""
    execution = ExecutionConfig()
    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist(
            [
                downloaded_source,
                downloaded_source
                | {
                    "media_bytes": None,
                    "media_error": {"type": "MediaObjectError", "message": "missing source", "code": None},
                },
            ]
        ),
        execution=execution,
        gates=None,
        block=None,
    )
    assert "decoded_frames" in decoded.column_names
    assert decoded.schema.field("decoded_frames") == pa.field("decoded_frames", DECODED_FRAMES_TYPE)
    assert {"media_bytes", "frame_bytes", "timestamps_ns"}.isdisjoint(decoded.column_names)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, decoded.schema) as writer:
        writer.write_table(decoded)
    received = pa.ipc.open_stream(sink.getvalue()).read_all()
    frames, failed_frames = DecodedFrames.from_arrow(received["decoded_frames"])
    rows = received.drop_columns(["decoded_frames"]).to_pylist()
    decoded_source = transnetv2.decode_source_frames(video_path, threads=execution.transnetv2.cpus, collector=None)
    assert frames is not None
    np.testing.assert_array_equal(frames.frames, decoded_source.frames)
    assert frames.pts_ns.dtype == np.int64
    np.testing.assert_array_equal(frames.pts_ns, [0, 40_000_000, 120_000_000, 240_000_000])
    assert rows[0]["source_size_bytes"] == video_path.stat().st_size
    assert rows[0]["source_duration_ns"] == probe_video_path(video_path).duration_ns
    assert rows[1]["error_stage"] == "source-read"
    assert rows[1]["error_message"] == "missing source"
    assert failed_frames is None


def test_empty_decode_batch_keeps_typed_frame_column(downloaded_source: dict[str, Any]) -> None:
    """An empty batch still has the same nullable payload type."""
    empty = pa.Table.from_pylist([downloaded_source]).slice(0, 0)
    decoded = transnetv2.decode_sources(empty, execution=ExecutionConfig(), gates=None, block=None)

    assert decoded.num_rows == 0
    assert decoded.schema.field("decoded_frames") == pa.field("decoded_frames", DECODED_FRAMES_TYPE)


def test_ungated_decode_skips_indexing_without_carrying_the_video_bit_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ungated, unfiltered inputs skip packet indexing and carry no video bit rate."""
    metadata = VideoMetadata(
        1_000_000_000,
        64,
        48,
        30.0,
        30,
        "h264",
    )
    monkeypatch.setattr(transnetv2, "probe_video_path", Mock(return_value=metadata))
    index_source = Mock(return_value=Mock(bit_rate_bps=2000))
    monkeypatch.setattr(transnetv2, "index_packets", index_source)
    monkeypatch.setattr(
        transnetv2,
        "decode_source_frames",
        Mock(
            return_value=DecodedFrames(
                np.zeros((1, 27, 48, 3), dtype=np.uint8),
                np.array([0], dtype=np.int64),
            )
        ),
    )
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": b"synthetic",
        "media_error": None,
    }

    (row,) = transnetv2.decode_sources(
        pa.Table.from_pylist([source]), execution=ExecutionConfig(), gates=None, block=None
    ).to_pylist()

    assert "source_video_bit_rate" not in row
    index_source.assert_not_called()


def test_cheap_gate_rejection_skips_indexing_and_decoding(
    video_path: Path, downloaded_source: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source failing a cheap metadata gate stops before packet indexing and decoding."""
    monkeypatch.setattr(
        transnetv2, "index_packets", Mock(side_effect=AssertionError("cheap rejection stays unindexed"))
    )
    monkeypatch.setattr(
        transnetv2, "decode_source_frames", Mock(side_effect=AssertionError("rejected sources stay undecoded"))
    )
    metadata = probe_video_path(video_path)
    gates = SourceGatesConfig(min_duration_s=metadata.duration_ns / 1e9 + 1.0, min_bit_rate_bps=1)

    (row,) = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]), execution=ExecutionConfig(), gates=gates, block=None
    ).to_pylist()

    assert row["rejection_reason"] == "min_duration"
    assert row["decoded_frames"] is None
    assert row["error_stage"] is None
    assert row["source_duration_ns"] == metadata.duration_ns


def test_indexed_bit_rate_rejection_skips_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """A measured rate below the configured minimum rejects after indexing and before decoding."""
    metadata = VideoMetadata(1_000_000_000, 64, 48, 30.0, 30, "h264")
    monkeypatch.setattr(transnetv2, "probe_video_path", Mock(return_value=metadata))
    monkeypatch.setattr(
        transnetv2,
        "index_packets",
        Mock(return_value=Mock(bit_rate_bps=999)),
    )
    monkeypatch.setattr(
        transnetv2, "decode_source_frames", Mock(side_effect=AssertionError("rate rejection stays undecoded"))
    )
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": b"synthetic",
        "media_error": None,
    }

    (row,) = transnetv2.decode_sources(
        pa.Table.from_pylist([source]),
        execution=ExecutionConfig(),
        gates=SourceGatesConfig(min_bit_rate_bps=1000),
        block=None,
    ).to_pylist()

    assert row["rejection_reason"] == "min_bit_rate"
    assert row["decoded_frames"] is None


def test_bit_rate_gate_precedes_filter_collector_extent_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the configured bit-rate gate ahead of collector extent validation."""
    metadata = VideoMetadata(1_000_000_000, 64, 48, 30.0, 30, "h264")
    monkeypatch.setattr(transnetv2, "probe_video_path", Mock(return_value=metadata))
    monkeypatch.setattr(transnetv2, "index_packets", Mock(return_value=Mock(bit_rate_bps=999)))
    collector_constructor = Mock(side_effect=InvalidMediaError("Source frames extend past the probed duration"))
    monkeypatch.setattr(transnetv2, "FilterFrameCollector", collector_constructor)
    monkeypatch.setattr(
        transnetv2, "decode_source_frames", Mock(side_effect=AssertionError("rate rejection stays undecoded"))
    )
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": b"synthetic",
        "media_error": None,
    }

    (row,) = transnetv2.decode_sources(
        pa.Table.from_pylist([source]),
        execution=ExecutionConfig(),
        gates=SourceGatesConfig(min_bit_rate_bps=1000),
        block=_blockiness_block(max_score=0.5),
    ).to_pylist()

    assert (row["rejection_reason"], row["error_stage"]) == ("min_bit_rate", None)
    collector_constructor.assert_not_called()


def test_a_source_passing_its_gates_is_decoded(video_path: Path, downloaded_source: dict[str, Any]) -> None:
    """A source that passes its configured gates is decoded, and its row names no rejection."""
    metadata = probe_video_path(video_path)
    gates = SourceGatesConfig(max_duration_s=metadata.duration_ns / 1e9 + 1.0)

    (row,) = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]), execution=ExecutionConfig(), gates=gates, block=None
    ).to_pylist()

    assert row["rejection_reason"] is None
    decoded_source = transnetv2.decode_source_frames(video_path, threads=1, collector=None)
    assert row["decoded_frames"]["pts_ns"] == decoded_source.pts_ns.tolist()


def test_blockiness_rejection_becomes_a_valid_source_outcome(
    blocky_video_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed blockiness threshold persists its measurements and rejects before inference."""
    monkeypatch.setattr(model_module, "load_transnetv2_model", Mock())
    monkeypatch.setattr(transnetv2, "validate_weights", Mock(return_value=Path("/config/models/test.pth")))
    inference = Mock(side_effect=AssertionError("filter rejections must not reach inference"))
    monkeypatch.setattr(transnetv2, "predict_transitions", inference)
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": blocky_video_path.read_bytes(),
        "media_error": None,
    }
    block = _blockiness_block(max_score=0.1)
    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist([source]),
        execution=ExecutionConfig(),
        gates=None,
        block=block,
    )
    planner = transnetv2.TransNetV2Planner(split=TransNetV2Config(), execution=ExecutionConfig())

    result = planner(decoded)

    validate_source_results(result.to_batches()[0])
    (row,) = result.to_pylist()
    assert row["rejection_reason"] == "filter:blockiness"
    assert row["filter_results"][0]["passed"] is False
    assert row["filter_results"][0]["score"] > 0.1
    assert row["spans"] == []
    inference.assert_not_called()


def test_cpu_rejection_never_serializes_the_decoded_frames(
    blocky_video_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source a CPU filter rejects has a null payload without packing its frames."""
    pack = Mock(side_effect=AssertionError("CPU-rejected sources must not pack their frames"))
    monkeypatch.setattr(DecodedFrames, "to_arrow", pack)
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": blocky_video_path.read_bytes(),
        "media_error": None,
    }

    (row,) = transnetv2.decode_sources(
        pa.Table.from_pylist([source]),
        execution=ExecutionConfig(),
        gates=None,
        block=_blockiness_block(max_score=0.1),
    ).to_pylist()

    assert row["rejection_reason"] == "filter:blockiness"
    assert row["decoded_frames"] is None
    pack.assert_not_called()


@pytest.mark.parametrize("evaluate_all", [False, True])
def test_score_only_blockiness_is_measured_without_rejecting(
    blocky_video_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    evaluate_all: bool,
) -> None:
    """A blockiness filter without a threshold records a null decision and permits cutting."""
    loader = Mock(return_value=lambda inputs: torch.zeros((*inputs.shape[:2], 1)))
    monkeypatch.setattr(model_module, "load_transnetv2_model", loader)
    monkeypatch.setattr(transnetv2, "validate_weights", Mock(return_value=Path("/config/models/test.pth")))
    monkeypatch.setattr(transnetv2, "predict_transitions", partial(transnetv2.predict_transitions, device="cpu"))
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": blocky_video_path.read_bytes(),
        "media_error": None,
    }
    block = _blockiness_block(max_score=None, evaluate_all=evaluate_all)
    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist([source]),
        execution=ExecutionConfig(),
        gates=None,
        block=block,
    )
    planner = transnetv2.TransNetV2Planner(
        split=TransNetV2Config(min_duration_s=0.01),
        execution=ExecutionConfig(),
    )

    (row,) = planner(decoded).to_pylist()

    assert row["rejection_reason"] is None
    assert row["filter_results"][0]["passed"] is None
    assert row["filter_results"][0]["score"] > 0
    assert row["spans"]


def test_source_filter_sampling_uses_the_transnet_decode_call(
    downloaded_source: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The source is decoded once while producing both TransNetV2 and filter inputs."""
    decode = Mock(wraps=transnetv2.decode_source_frames)
    monkeypatch.setattr(transnetv2, "decode_source_frames", decode)

    (row,) = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]),
        execution=ExecutionConfig(),
        gates=None,
        block=_blockiness_block(max_score=None),
    ).to_pylist()

    decode.assert_called_once()
    assert row["decoded_frames"] is not None
    assert row["filter_results"][0]["score"] is not None


@contextmanager
def _record_arrow_row_conversions() -> Iterator[list[str]]:
    """Record columns converted to Python rows, including direct frame reads.

    A direct ``to_pylist`` on the frame struct is recorded as ``decoded_frames``
    because the array does not carry its table column name.
    """
    converted_columns: list[str] = []

    def observe(_code: object, _offset: int, callee: object, arg: object) -> None:
        if getattr(callee, "__name__", None) != "to_pylist":
            return
        receiver = getattr(callee, "__self__", arg)
        if isinstance(receiver, (pa.Table, pa.RecordBatch)):
            converted_columns.extend(receiver.column_names)
        elif isinstance(receiver, (pa.ChunkedArray, pa.StructArray)) and receiver.type.equals(DECODED_FRAMES_TYPE):
            converted_columns.append("decoded_frames")

    monitoring = sys.monitoring
    tool = next(tool for tool in (3, 4) if monitoring.get_tool(tool) is None)
    monitoring.use_tool_id(tool, "planner-arrow-conversion-test")
    try:
        monitoring.register_callback(tool, monitoring.events.CALL, observe)
        monitoring.set_events(tool, monitoring.events.CALL)
        yield converted_columns
    finally:
        monitoring.set_events(tool, 0)
        monitoring.register_callback(tool, monitoring.events.CALL, None)
        monitoring.free_tool_id(tool)


def test_planner_reads_only_accepted_frames_across_chunks(
    downloaded_source: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recorded filter rejection keeps its outcome without reading its non-null payload."""
    rejected = DecodedFrames(np.full((2, 27, 48, 3), 11, dtype=np.uint8), np.array([0, 60_000_000], dtype=np.int64))
    accepted = DecodedFrames(
        np.full((3, 27, 48, 3), 22, dtype=np.uint8), np.array([0, 80_000_000, 140_000_000], dtype=np.int64)
    )
    monkeypatch.setattr(transnetv2, "decode_source_frames", Mock(side_effect=[rejected, accepted]))
    monkeypatch.setattr(model_module, "load_transnetv2_model", Mock())
    monkeypatch.setattr(transnetv2, "validate_weights", Mock(return_value=Path("/config/models/test.pth")))
    infer = Mock(return_value=np.zeros(len(accepted.frames), dtype=np.bool_))
    monkeypatch.setattr(transnetv2, "predict_transitions", infer)
    uris = [f"s3://test-bucket/{name}.mp4" for name in ("missing", "rejected", "accepted")]
    sources = [downloaded_source | {"source_id": make_source_id(uri), "source_uri": uri} for uri in uris]
    sources[0].update(media_bytes=None, media_error={"type": "MediaObjectError", "message": "missing", "code": None})
    execution = ExecutionConfig()
    decoded = transnetv2.decode_sources(pa.Table.from_pylist(sources), execution=execution, gates=None, block=None)
    summaries = [
        None,
        FilterResult.to_column([FilterResult("blockiness", "blockiness", passed=False, score=0.9)]),
        FilterResult.to_column([FilterResult("blockiness", "blockiness", passed=True, score=0.1)]),
    ]
    batch = decoded.set_column(
        decoded.schema.get_field_index(FILTER_RESULTS_FIELD.name),
        FILTER_RESULTS_FIELD,
        pa.array(summaries, type=FILTER_RESULTS_FIELD.type),
    )
    payload = batch["decoded_frames"]
    # Place the accepted row at a nonzero local offset after a non-null rejection.
    pixel_chunk = pa.concat_arrays(payload.chunks[1:])
    batch = batch.set_column(
        batch.schema.get_field_index("decoded_frames"),
        batch.schema.field("decoded_frames"),
        pa.chunked_array([payload.chunk(0), pixel_chunk]),
    )
    assert batch["rejection_reason"].null_count == 3
    assert pixel_chunk.null_count == 0
    read = Mock(wraps=DecodedFrames.from_arrow)
    monkeypatch.setattr(DecodedFrames, "from_arrow", read)
    planner = transnetv2.TransNetV2Planner(
        split=TransNetV2Config(min_duration_s=0.01), execution=execution, block=_blockiness_block(max_score=0.5)
    )

    with _record_arrow_row_conversions() as converted_columns:
        result = planner(batch)

    assert converted_columns
    assert "decoded_frames" not in converted_columns, "Planner row conversion must not materialize decoded_frames"
    read.assert_called_once()
    infer.assert_called_once()
    inferred_frames = infer.call_args.args[1]
    np.testing.assert_array_equal(inferred_frames, accepted.frames)
    assert np.shares_memory(inferred_frames, np.frombuffer(pixel_chunk.field("frames").buffers()[2], dtype=np.uint8))
    assert result.schema.equals(SOURCE_SCHEMA, check_metadata=True)
    rows = result.to_pylist()
    assert [row["source_uri"] for row in rows] == uris
    assert (rows[0]["error_stage"], rows[0]["spans"]) == ("source-read", [])
    assert (rows[1]["rejection_reason"], rows[1]["spans"]) == ("filter:blockiness", [])
    assert rows[1]["filter_results"] == summaries[1]
    assert rows[2]["spans"] == [
        {"span_id": make_span_id(rows[2]["source_id"], 0, 200_000_000), "start_ns": 0, "end_ns": 200_000_000}
    ]


def test_planner_keeps_filter_results_when_scene_spans_refuses(
    downloaded_source: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After filters accept a source, a scene-planning media error keeps evaluated filter results."""
    monkeypatch.setattr(model_module, "load_transnetv2_model", Mock())
    monkeypatch.setattr(transnetv2, "validate_weights", Mock(return_value=Path("/config/models/test.pth")))
    frame_count = 4
    monkeypatch.setattr(
        transnetv2,
        "predict_transitions",
        Mock(return_value=np.zeros(frame_count, dtype=np.bool_)),
    )
    block = _blockiness_block(max_score=None)
    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]),
        execution=ExecutionConfig(),
        gates=None,
        block=block,
    )
    duration_index = decoded.schema.get_field_index("source_duration_ns")
    decoded = decoded.set_column(
        duration_index,
        decoded.schema.field(duration_index),
        pa.array([1], type=decoded.schema.field(duration_index).type),
    )
    planner = transnetv2.TransNetV2Planner(
        split=TransNetV2Config(),
        execution=ExecutionConfig(),
        block=block,
    )

    result = planner(decoded)

    validate_source_results(result.to_batches()[0])
    (row,) = result.to_pylist()
    assert row["error_stage"] == "source-decode"
    assert row["error_message"] == "Decoded frame timestamps do not fit the source video timeline"
    assert row["filter_results"][0]["name"] == "blockiness"
    assert row["filter_results"][0]["passed"] is None


def test_planner_scene_planning_error_without_filters_keeps_null_filter_results(
    downloaded_source: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scene-planning media error without configured filters leaves filter_results null."""
    monkeypatch.setattr(model_module, "load_transnetv2_model", Mock())
    monkeypatch.setattr(transnetv2, "validate_weights", Mock(return_value=Path("/config/models/test.pth")))
    frame_count = 4
    monkeypatch.setattr(
        transnetv2,
        "predict_transitions",
        Mock(return_value=np.zeros(frame_count, dtype=np.bool_)),
    )
    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]),
        execution=ExecutionConfig(),
        gates=None,
        block=None,
    )
    duration_index = decoded.schema.get_field_index("source_duration_ns")
    decoded = decoded.set_column(
        duration_index,
        decoded.schema.field(duration_index),
        pa.array([1], type=decoded.schema.field(duration_index).type),
    )
    planner = transnetv2.TransNetV2Planner(split=TransNetV2Config(), execution=ExecutionConfig())

    (row,) = planner(decoded).to_pylist()

    assert row["error_stage"] == "source-decode"
    assert row["filter_results"] is None


def test_missing_filter_sample_becomes_a_source_decode_error(
    downloaded_source: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An indexed sample absent from the decode is a terminal media outcome at the decode stage."""
    monkeypatch.setattr(
        FilterFrameCollector,
        "finish",
        Mock(side_effect=InvalidMediaError("sampled frame missing from decoded frames")),
    )

    (row,) = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]),
        execution=ExecutionConfig(),
        gates=None,
        block=_blockiness_block(max_score=None),
    ).to_pylist()

    assert row["error_stage"] == "source-decode"
    assert row["error_message"] == "sampled frame missing from decoded frames"
    assert row["decoded_frames"] is None
    assert row["filter_results"] is None


@pytest.mark.parametrize(("config_type", "exported"), [(VectorConfig, True), (PlainConfig, False)])
def test_source_decode_applies_declared_decoder_settings(
    blocky_video_path: Path, config_type: type[PlainConfig], *, exported: bool
) -> None:
    """A threaded source decode exports the side data a filter declares, and only then."""
    duration_ns = probe_video_path(blocky_video_path).duration_ns
    index = transnetv2.index_packets(blocky_video_path, duration_ns)
    probe = SideDataProbe(config_type(name="probe", sample_fps=25.0))
    collector = FilterFrameCollector([probe], index, duration_ns)
    transnetv2.decode_source_frames(blocky_video_path, threads=2, collector=collector)
    assert len(probe.seen) == 4
    assert any(probe.seen) is exported


@pytest.mark.parametrize(
    ("operation", "stage"), [("probe_video_path", "source-probe"), ("decode_source_frames", "source-decode")]
)
@pytest.mark.parametrize("failure", [InvalidMediaError, RuntimeError])
def test_decode_failure_classification(
    video_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, stage: str, failure: type[RuntimeError]
) -> None:
    """Moving CPU work upstream preserves terminal media errors and retryable operational failures."""
    monkeypatch.setattr(transnetv2, operation, Mock(side_effect=failure("injected failure")))
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": video_path.read_bytes(),
        "media_error": None,
    }
    batch = pa.Table.from_pylist([source])
    if failure is RuntimeError:
        with pytest.raises(RuntimeError, match="injected failure"):
            transnetv2.decode_sources(batch, execution=ExecutionConfig(), gates=None, block=None)
    else:
        row = transnetv2.decode_sources(
            batch,
            execution=ExecutionConfig(),
            gates=None,
            block=None,
        ).to_pylist()[0]
        assert row["source_id"] == source["source_id"]
        assert row["error_stage"] == stage
        assert row["error_message"] == "injected failure"
        assert row["source_duration_ns"] is None
        assert row["decoded_frames"] is None


def test_weights_must_be_staged_without_checksum_verification(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preflight requires a file and leaves its contents to staging and model loading."""
    monkeypatch.setattr(environment, "CONTAINER_PATHS_MODEL_WEIGHT_CACHE_DIR", tmp_path)
    path = tmp_path / resolve_registered_model("transnetv2").model_id / "transnetv2-pytorch-weights.pth"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"staged checkpoint")
    assert transnetv2.validate_weights() == path
    path.unlink()
    with pytest.raises(FileNotFoundError, match="checkpoint file is not staged"):
        transnetv2.validate_weights()
    path.mkdir()
    with pytest.raises(FileNotFoundError, match="checkpoint file is not staged"):
        transnetv2.validate_weights()


@pytest.mark.parametrize(
    ("code", "terminal"),
    [
        ("404", True),
        ("NoSuchKey", True),
        ("InvalidObjectState", True),
        ("NoSuchBucket", False),
        ("AccessDenied", False),
        ("SlowDown", False),
    ],
)
def test_download_failure_classification(code: str, monkeypatch: pytest.MonkeyPatch, *, terminal: bool) -> None:
    """Missing or archived objects are terminal, as in fixed-stride; environment failures propagate."""
    error = ClientError({"Error": {"Code": code}}, "GetObject")
    monkeypatch.setattr(
        media_reader, "get_storage_client", lambda *_a, **_k: SimpleNamespace(stat=Mock(side_effect=error))
    )
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    monkeypatch.setattr(
        media_reader, "s3_client", lambda _: SimpleNamespace(s3=SimpleNamespace(head_bucket=lambda **_: {}))
    )
    downloader = FetchMediaBytes(transnetv2.source_media_fetch(ExecutionConfig(media_attempts=1)))
    source = {"source_id": make_source_id(_URI), "source_uri": _URI}
    if terminal:
        result = downloader(source)
        assert code in result["media_error"]["message"]
        assert result["media_bytes"] is None
    else:
        with pytest.raises((media_reader.MediaTransportError, media_reader.MediaSystemicError)):
            downloader(source)


def test_source_limit_can_be_raised_without_a_terminal_outcome(tmp_path: Path) -> None:
    """A source rejected by execution tuning remains eligible after increasing the limit."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"media")
    source = {"source_id": make_source_id(_URI), "source_uri": path.as_uri()}
    downloader = FetchMediaBytes(transnetv2.source_media_fetch(ExecutionConfig(source_max_bytes=4)))
    with pytest.raises(media_reader.MediaSizeLimitError):
        downloader(source)
    resumed = FetchMediaBytes(transnetv2.source_media_fetch(ExecutionConfig(source_max_bytes=5)))(source)
    assert resumed["media_bytes"] == b"media"
    assert resumed["media_error"] is None


@pytest.mark.parametrize("nvdec", [False, True])
def test_actor_reuses_model_and_emits_common_source_results(
    video_path: Path, monkeypatch: pytest.MonkeyPatch, *, nvdec: bool
) -> None:
    """Actual CPU decode and windowing feed the common publication schema with stable span IDs."""
    loader = Mock(return_value=lambda inputs: torch.zeros((*inputs.shape[:2], 1)))
    monkeypatch.setattr(model_module, "load_transnetv2_model", loader)
    monkeypatch.setattr(transnetv2, "validate_weights", Mock(return_value=Path("/config/models/test.pth")))
    monkeypatch.setattr(transnetv2, "predict_transitions", partial(transnetv2.predict_transitions, device="cpu"))
    planner = transnetv2.TransNetV2Planner(
        split=TransNetV2Config(min_duration_s=0.01, decoder="nvdec" if nvdec else "pyav"),
        execution=ExecutionConfig(),
    )
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": video_path.read_bytes(),
        "media_error": None,
    }
    decode_cpu = transnetv2.decode_source_frames
    decode_gpu = Mock(side_effect=lambda path: decode_cpu(path, threads=1, collector=None))
    monkeypatch.setattr(transnetv2_nvdec, "decode_frames_nvdec", decode_gpu)
    decoded = pa.Table.from_pylist([source])
    if nvdec:
        monkeypatch.setattr(DecodedFrames, "to_arrow", Mock(side_effect=AssertionError("NVDEC must not pack frames")))
        monkeypatch.setattr(
            DecodedFrames, "from_arrow", Mock(side_effect=AssertionError("NVDEC must not read Arrow frames"))
        )
    else:
        decoded = transnetv2.decode_sources(decoded, execution=ExecutionConfig(), gates=None, block=None)
    monkeypatch.setattr(
        transnetv2,
        "decode_source_frames",
        Mock(side_effect=AssertionError("GPU actors must not decode")),
    )
    for _ in range(2):
        result = planner(decoded)
        assert result.schema.equals(SOURCE_SCHEMA, check_metadata=True)
        row = result.to_pylist()[0]
        assert row["error_stage"] is None
        duration_ns = probe_video_path(video_path).duration_ns
        assert row["spans"] == [
            {"span_id": make_span_id(source["source_id"], 0, duration_ns), "start_ns": 0, "end_ns": duration_ns}
        ]
        assert row["source_size_bytes"] == len(source["media_bytes"])
    loader.assert_called_once()
    assert decode_gpu.call_count == (2 if nvdec else 0)
    missing = pa.Table.from_pylist(
        [
            source
            | {
                "media_bytes": None,
                "media_error": {"type": "MediaObjectError", "message": "S3 source unavailable: 404", "code": None},
            }
        ]
    )
    if not nvdec:
        missing = transnetv2.decode_sources(missing, execution=ExecutionConfig(), gates=None, block=None)
    failed = planner(missing).to_pylist()[0]
    assert failed["error_stage"] == "source-read"
    assert failed["spans"] == []


def test_planner_finishes_a_gate_rejection_without_inference(
    video_path: Path, downloaded_source: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source the decode task rejected becomes a valid rejected outcome that the model never sees."""
    monkeypatch.setattr(model_module, "load_transnetv2_model", Mock())
    monkeypatch.setattr(transnetv2, "validate_weights", Mock(return_value=Path("/config/models/test.pth")))
    inference = Mock(side_effect=AssertionError("rejected sources must not reach inference"))
    monkeypatch.setattr(transnetv2, "predict_transitions", inference)
    planner = transnetv2.TransNetV2Planner(split=TransNetV2Config(), execution=ExecutionConfig())
    gates = SourceGatesConfig(min_duration_s=probe_video_path(video_path).duration_ns / 1e9 + 1.0)
    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]), execution=ExecutionConfig(), gates=gates, block=None
    )

    result = planner(decoded)

    assert result.schema.equals(SOURCE_SCHEMA, check_metadata=True)
    validate_source_results(result.to_batches()[0])
    (row,) = result.to_pylist()
    assert (row["rejection_reason"], row["spans"], row["error_stage"]) == ("min_duration", [], None)
    assert row["source_size_bytes"] == len(downloaded_source["media_bytes"])
    inference.assert_not_called()


def test_pyav_decode_invalid_data_has_source_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid data raised during frame decode uses the source-level refusal message."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"synthetic")
    stream = Mock()
    container = Mock()
    container.streams.video = [stream]
    container.decode.side_effect = av.error.InvalidDataError(0, "invalid video data")
    opened = Mock()
    opened.__enter__ = Mock(return_value=container)
    opened.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(transnetv2.av, "open", Mock(return_value=opened))

    with pytest.raises(InvalidMediaError, match=r"^Source contains invalid video data$"):
        transnetv2.decode_source_frames(path, threads=1, collector=None)


def test_nvdec_invalid_data_becomes_source_error(video_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid data found when NVDEC opens the source becomes a terminal error before GPU initialization."""
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", ModuleType("PyNvVideoCodec"))
    monkeypatch.setattr(
        transnetv2_nvdec.av, "open", Mock(side_effect=av.error.InvalidDataError(0, "invalid video data"))
    )
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": video_path.read_bytes(),
        "media_error": None,
    }
    row, frames = transnetv2._decode_source(source, ExecutionConfig(), gates=None, nvdec=True)
    assert row["error_stage"] == "source-decode"
    assert row["error_message"] == "Source contains invalid video data"
    assert frames is None


def test_nvdec_stream_mismatch_becomes_terminal_source_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A different selected stream is reported without GPU initialization or inference."""
    path = tmp_path / "multistream.mp4"
    with av.open(str(path), "w") as container:
        streams = [container.add_stream("mpeg4", rate=25) for _ in range(2)]
        for stream in streams:
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index, stream in enumerate(streams):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), index * 255, dtype=np.uint8), format="rgb24")
            container.mux(stream.encode(frame))
            container.mux(stream.encode())
    with av.open(str(path)) as container:
        assert len(container.streams.video) == 2
        selected_stream = container.streams.video[1].index

    demuxer = Mock()
    demuxer.GetVideoStreamId.return_value = selected_stream
    nvc = ModuleType("PyNvVideoCodec")
    monkeypatch.setattr(nvc, "CreateDemuxer", Mock(return_value=demuxer), raising=False)
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", nvc)
    cuda = Mock(side_effect=AssertionError("Stream mismatch must be rejected before CUDA initialization"))
    monkeypatch.setattr(torch.cuda, "current_stream", cuda)
    with pytest.raises(UnsupportedMediaError, match="different video stream"):
        transnetv2_nvdec.decode_frames_nvdec(path)

    model = Mock(side_effect=AssertionError("Unsupported sources must not reach inference"))
    monkeypatch.setattr(model_module, "load_transnetv2_model", Mock(return_value=model))
    monkeypatch.setattr(transnetv2, "validate_weights", Mock(return_value=Path("/config/models/test.pth")))
    planner = transnetv2.TransNetV2Planner(split=TransNetV2Config(decoder="nvdec"), execution=ExecutionConfig())
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": path.read_bytes(),
        "media_error": None,
    }
    result = planner(pa.Table.from_pylist([source]))
    assert result.schema.equals(SOURCE_SCHEMA, check_metadata=True)
    row = result.to_pylist()[0]
    assert row["source_id"] == source["source_id"]
    assert row["error_stage"] == "source-decode"
    assert row["error_message"] == "NVDEC selected a different video stream; use split.decoder=pyav for this source"
    assert row["spans"] == []
    cuda.assert_not_called()
    model.assert_not_called()


@pytest.mark.parametrize("failure", [InvalidMediaError, RuntimeError])
def test_nvdec_errors_preserve_retry_policy(
    video_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[RuntimeError]
) -> None:
    """Recognized media errors are terminal; NVDEC/CUDA infrastructure errors propagate."""
    monkeypatch.setattr(transnetv2_nvdec, "decode_frames_nvdec", Mock(side_effect=failure("NVDEC failed")))
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": video_path.read_bytes(),
        "media_error": None,
    }
    if failure is RuntimeError:
        with pytest.raises(RuntimeError, match="NVDEC failed"):
            transnetv2._decode_source(source, ExecutionConfig(), gates=None, nvdec=True)
    else:
        row, frames = transnetv2._decode_source(source, ExecutionConfig(), gates=None, nvdec=True)
        assert (row["error_stage"], row["error_message"]) == ("source-decode", "NVDEC failed")
        assert frames is None


def test_actor_keeps_model_failures_retryable(video_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An inference failure must never become a durably skipped bad-media source."""
    monkeypatch.setattr(model_module, "load_transnetv2_model", Mock())
    monkeypatch.setattr(transnetv2, "validate_weights", Mock(return_value=Path("/config/models/test.pth")))
    monkeypatch.setattr(transnetv2, "predict_transitions", Mock(side_effect=RuntimeError("inference failed")))
    planner = transnetv2.TransNetV2Planner(split=TransNetV2Config(decoder="pyav"), execution=ExecutionConfig())
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "media_bytes": video_path.read_bytes(),
        "media_error": None,
    }
    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist([source]),
        execution=ExecutionConfig(),
        gates=None,
        block=None,
    )
    with pytest.raises(RuntimeError, match="inference failed"):
        planner(decoded)
    monkeypatch.setattr(transnetv2, "decode_source_frames", Mock(side_effect=InvalidMediaError("invalid media")))
    failed_decode = transnetv2.decode_sources(
        pa.Table.from_pylist([source]),
        execution=ExecutionConfig(),
        gates=None,
        block=None,
    )
    row = planner(failed_decode).to_pylist()[0]
    assert row["error_stage"] == "source-decode"


def _cut_sources(config: ResolvedVideoCutConfig, *, fail: bool) -> AppendAttempt:
    """Run the recipe's plan in a checkpoint scope over a new selection of every source."""
    assert config.input.uris is not None
    attempt = reconcile_and_select_attempt(resolve_bindings(config), lambda: discover_items(config))
    with ExitStack() as stack:
        if fail:
            stack.enter_context(pytest.raises(RuntimeError, match="injected write failure"))
        with checkpointed_processing(attempt) as scope:
            pipeline.cut_sources(scope, config)
    return attempt


@pytest.mark.usefixtures("no_ray_stats")
@pytest.mark.parametrize("fail_write", [False, True])
def test_transnetv2_actor_resources_and_checkpoint_scope(
    config: ResolvedVideoCutConfig, monkeypatch: pytest.MonkeyPatch, *, fail_write: bool
) -> None:
    """CPU decode and GPU inference scale separately, without freezing startup resource capacity."""
    raw = config.model_dump(mode="json")
    raw["split"] = {"method": "transnetv2"}
    config = ResolvedVideoCutConfig.resolve_data(raw)
    context = DataContext.get_current()
    monkeypatch.setattr(context, "custom_execution_callback_classes", [ExecutionCallback])
    monkeypatch.setattr(context.autoscaling_config, "actor_pool_util_upscaling_threshold", 1.75)
    plan = Mock()
    for method in ("map", "map_batches", "repartition"):
        getattr(plan, method).return_value = plan

    def read(*_args: object, **kwargs: object) -> Mock:
        assert context.checkpoint_config.id_column == "source_id"
        assert kwargs == {
            "override_num_blocks": len(SOURCE_URIS),
            "num_cpus": None,
            "concurrency": transnetv2.READ_CONCURRENCY,
        }
        plan.context = context.copy()
        return plan

    monkeypatch.setattr(ray.data, "read_datasource", read)
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    snapshot = Mock(side_effect=AssertionError("Actor pools must not freeze startup resource capacity"))
    monkeypatch.setattr(ray, "cluster_resources", snapshot)
    if fail_write:
        plan.write_datasink.side_effect = RuntimeError("injected write failure")
    attempt = _cut_sources(config, fail=fail_write)
    assert attempt.processing_complete() is not fail_write
    download_args, download = plan.map.call_args
    assert download_args == (FetchMediaBytes,)
    assert download["resources"] == {"curator_io": 1.0}
    assert download["num_cpus"] == 0.25
    # Decoding, inference, then the shared validation before checkpointed staging.
    assert plan.map_batches.call_count == 3
    decode_args, decode = plan.map_batches.call_args_list[0]
    assert decode_args == (transnetv2.decode_sources,)
    assert (decode["num_cpus"], decode["num_gpus"], decode["memory"]) == (1, 0, 2 * 1024**3)
    assert decode["batch_size"] == 1
    assert decode["fn_kwargs"] == {"execution": config.execution, "gates": None, "block": None}
    assert "resources" not in decode
    assert "compute" not in decode  # Stateless CPU tasks release their reservations after each task.
    inference_args, inference = plan.map_batches.call_args_list[1]
    assert inference_args == (transnetv2.TransNetV2Planner,)
    assert (inference["num_cpus"], inference["num_gpus"]) == (1, 0.25)
    assert inference["batch_size"] == 1
    assert inference["memory"] == 2 * 1024**3
    assert inference["runtime_env"]["env_vars"]["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] == "0"
    assert "resources" not in inference
    for stage in (download, inference):
        assert isinstance(stage["compute"], ActorPoolStrategy)
    assert (download["compute"].max_size, inference["compute"].max_size) == (float("inf"), len(SOURCE_URIS))
    assert download["compute"].max_tasks_in_flight_per_actor == 1
    assert inference["compute"].max_tasks_in_flight_per_actor == 2
    assert plan.context.autoscaling_config.actor_pool_util_upscaling_threshold == 1.0
    assert plan.context.custom_execution_callback_classes == [ExecutionCallback, ReleasePendingDownloadActors]
    assert context.custom_execution_callback_classes == [ExecutionCallback]
    assert context.autoscaling_config.actor_pool_util_upscaling_threshold == 1.75
    assert context.checkpoint_config is None
    snapshot.assert_not_called()


def test_plan_shares_cpus_reserved_for_idle_steps(
    config: ResolvedVideoCutConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Idle writer steps would otherwise keep reserved CPUs that decoding needs, on this plan only."""
    raw = config.model_dump(mode="json")
    raw["split"] = {"method": "transnetv2"}
    config = ResolvedVideoCutConfig.resolve_data(raw)
    dataset = Mock()
    dataset.context = DataContext.get_current().copy()
    dataset.map.return_value = dataset
    dataset.map_batches.return_value = dataset
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    transnetv2.plan(dataset, config, selected_sources=1)
    assert dataset.context.op_resource_reservation_ratio == 0.0
    assert DataContext.get_current().op_resource_reservation_ratio != 0.0


def test_nvdec_shares_one_gpu_actor_with_inference(
    config: ResolvedVideoCutConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GPU decode avoids a CPU decode stage and reserves memory for the combined work."""
    raw = config.model_dump(mode="json")
    raw["split"] = {"method": "transnetv2", "decoder": "nvdec"}
    config = ResolvedVideoCutConfig.resolve_data(
        raw,
        overrides=[
            "execution.media_concurrency=2",
            "execution.transnetv2.memory_gib=3",
            "execution.transnetv2.inference_memory_gib=2",
            "execution.transnetv2.inference_concurrency=2",
        ],
    )
    dataset = Mock()
    dataset.context = DataContext.get_current().copy()
    dataset.map.return_value = dataset
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    transnetv2.plan(dataset, config, selected_sources=3)
    assert dataset.map.call_args.kwargs["compute"].max_size == 2
    dataset.map_batches.assert_called_once()
    args, settings = dataset.map_batches.call_args
    assert args == (transnetv2.TransNetV2Planner,)
    assert settings["fn_constructor_kwargs"]["split"].decoder == "nvdec"
    assert (settings["num_cpus"], settings["num_gpus"], settings["memory"]) == (1, 0.25, 5 * 1024**3)
    assert settings["compute"].max_size == 2


def test_decode_tasks_receive_the_configured_gates(
    config: ResolvedVideoCutConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CPU decode stage is given the config's gates."""
    raw = config.model_dump(mode="json") | {"split": {"method": "transnetv2"}, "source_gates": {"min_duration_s": 2.0}}
    config = ResolvedVideoCutConfig.resolve_data(raw)
    dataset = Mock()
    dataset.context = DataContext.get_current().copy()
    dataset.map.return_value = dataset
    dataset.map_batches.return_value = dataset
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    transnetv2.plan(dataset, config, selected_sources=1)
    args, settings = dataset.map_batches.call_args_list[0]
    assert args == (transnetv2.decode_sources,)
    assert settings["fn_kwargs"] == {
        "execution": config.execution,
        "gates": config.source_gates,
        "block": None,
    }


@pytest.mark.parametrize(
    "filters",
    [
        [{"kind": "blockiness", "name": "blockiness", "sample_fps": 0.2}],
        [
            {
                "kind": "object_presence",
                "name": name,
                "classes": [coco_class],
                "sample_fps": 2.0,
                "min_score": 0.5,
            }
            for name, coco_class in (("people", "person"), ("vehicles", "car"))
        ],
    ],
    ids=["one-cpu-filter", "two-rtmdet-filters"],
)
def test_plan_preflights_configured_source_filters(
    config: ResolvedVideoCutConfig, monkeypatch: pytest.MonkeyPatch, filters: list[dict[str, object]]
) -> None:
    """Each configured plugin runs its driver preflight before Ray stages are constructed."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2"},
        "source_gates": {"max_duration_s": 10.0},
        "source_filters": {"filters": filters},
    }
    config = ResolvedVideoCutConfig.resolve_data(raw)
    dataset = Mock()
    dataset.context = DataContext.get_current().copy()
    dataset.map.return_value = dataset
    dataset.map_batches.return_value = dataset
    plugins = {settings["name"]: Mock() for settings in filters}
    monkeypatch.setattr(transnetv2, "build_filter", Mock(side_effect=lambda settings: plugins[settings.name]))
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())

    transnetv2.plan(dataset, config, selected_sources=1)

    for plugin in plugins.values():
        plugin.preflight.assert_called_once_with()


def test_filter_preflight_failure_prevents_stage_construction(
    config: ResolvedVideoCutConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing plugin prerequisite fails on the driver before any Ray transform exists."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2"},
        "source_filters": {"filters": [{"kind": "blockiness", "name": "blockiness", "sample_fps": 0.2}]},
    }
    config = ResolvedVideoCutConfig.resolve_data(raw)
    dataset = Mock()
    plugin = Mock()
    plugin.preflight.side_effect = FileNotFoundError("plugin checkpoint not staged")
    monkeypatch.setattr(transnetv2, "build_filter", Mock(return_value=plugin))
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())

    with pytest.raises(FileNotFoundError, match="plugin checkpoint not staged"):
        transnetv2.plan(dataset, config, selected_sources=1)

    dataset.map.assert_not_called()
    dataset.map_batches.assert_not_called()


def test_decode_tasks_receive_the_configured_source_filters(
    config: ResolvedVideoCutConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CPU decode stage receives the complete ordered source-filter block."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2"},
        "source_filters": {"filters": [{"kind": "blockiness", "name": "blockiness", "sample_fps": 0.2}]},
    }
    config = ResolvedVideoCutConfig.resolve_data(raw)
    dataset = Mock()
    dataset.context = DataContext.get_current().copy()
    dataset.map.return_value = dataset
    dataset.map_batches.return_value = dataset
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    transnetv2.plan(dataset, config, selected_sources=1)

    args, settings = dataset.map_batches.call_args_list[0]

    assert args == (transnetv2.decode_sources,)
    assert settings["fn_kwargs"]["block"] == config.source_filters


@pytest.fixture
def gpu_filter() -> FakeGpuFilterConfig:
    """Select distinct frames from the tiny 25 fps fixture and supply a deciding threshold."""
    return FakeGpuFilterConfig(kind="blockiness", name="gpu", sample_fps=25.0, max_score=0.5)


def test_decode_packs_prepared_gpu_frames(
    downloaded_source: dict[str, Any], gpu_filter: FakeGpuFilterConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pack the native prepared samples with their timestamps and weights for the GPU stage."""
    gpu = stub_gpu_filter(gpu_filter)
    # Copies taken inside prepare: a FilterFrame and its RGB array are valid only during that
    # call, so the expected frames are never read back from the mock's recorded calls.
    crops: list[np.ndarray] = []

    def prepare(frame: FilterFrame) -> np.ndarray:
        crops.append(frame.rgb()[:4, :4].copy())
        return crops[-1]

    gpu.prepare.side_effect = prepare
    monkeypatch.setattr(transnetv2, "build_filter", Mock(return_value=gpu))

    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]),
        execution=ExecutionConfig(),
        gates=SourceGatesConfig(max_duration_s=10.0),
        block=FilterBlockConfig(filters=(gpu_filter,)),
    )

    column = decoded[frames_column(gpu_filter.name)]
    assert column.type == GPU_FRAMES_TYPE
    (payload,) = GpuFrames.from_arrow(column)
    assert payload is not None
    np.testing.assert_array_equal(payload.frames, np.stack(crops))
    np.testing.assert_array_equal(payload.pts_ns, [4_000_000_000, 4_040_000_000, 4_120_000_000, 4_240_000_000])
    np.testing.assert_array_equal(payload.weights, [1, 2, 2, 2])


def test_decode_packs_prepared_rtmdet_frames(downloaded_source: dict[str, Any]) -> None:
    """Prepare real RTMDet-m input in decode without evaluating the GPU filter."""
    objects = ObjectPresenceFilterConfig(
        kind="object_presence", name="people", classes=("person",), sample_fps=2.0, min_score=0.5, min_ratio=0.4
    )

    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]),
        execution=ExecutionConfig(),
        gates=SourceGatesConfig(max_duration_s=10.0),
        block=FilterBlockConfig(filters=(objects,)),
    )

    column_name = frames_column(objects.name)
    assert decoded.column_names.count(column_name) == 1
    (payload,) = GpuFrames.from_arrow(decoded[column_name])
    assert payload is not None
    assert payload.frames.dtype == np.uint8
    assert max(payload.frames.shape[1:3]) == 640
    assert decoded[FILTER_RESULTS_FIELD.name].to_pylist() == [[]]


def test_cpu_rejection_nulls_the_gpu_column(
    downloaded_source: dict[str, Any], gpu_filter: FakeGpuFilterConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the GPU column typed but empty for a source that the CPU host rejects."""
    cpu_config = BlockinessFilterConfig(kind="blockiness", name="cpu", sample_fps=25.0, max_score=0.5)
    cpu = Mock(config=cpu_config)
    cpu.evaluate.return_value = FilterResult(name="cpu", kind="blockiness", passed=False, score=0.9)
    gpu = stub_gpu_filter(gpu_filter)
    monkeypatch.setattr(transnetv2, "build_filter", Mock(side_effect=[cpu, gpu]))

    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]),
        execution=ExecutionConfig(),
        gates=SourceGatesConfig(max_duration_s=10.0),
        block=FilterBlockConfig(filters=(cpu_config, gpu_filter)),
    )

    assert decoded["rejection_reason"].to_pylist() == ["filter:cpu"]
    assert decoded[frames_column(gpu_filter.name)].equals(pa.chunked_array([pa.nulls(1, GPU_FRAMES_TYPE)]))


@pytest.fixture
def planner(
    gpu_filter: FakeGpuFilterConfig, monkeypatch: pytest.MonkeyPatch
) -> tuple[transnetv2.TransNetV2Planner, Mock]:
    """Construct the planner with a model-free inference spy."""
    monkeypatch.setattr(model_module, "load_transnetv2_model", Mock())
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    inference = Mock(return_value=np.zeros(4, dtype=np.bool_))
    monkeypatch.setattr(transnetv2, "predict_transitions", inference)
    return transnetv2.TransNetV2Planner(
        split=TransNetV2Config(), execution=ExecutionConfig(), block=FilterBlockConfig(filters=(gpu_filter,))
    ), inference


@pytest.fixture
def planner_input(downloaded_source: dict[str, Any]) -> pa.Table:
    """Produce a valid four-frame decode row for assertions about planner decisions."""
    return transnetv2.decode_sources(
        pa.Table.from_pylist([downloaded_source]), execution=ExecutionConfig(), gates=None, block=None
    )


def _with_gpu_results(table: pa.Table, *results: FilterResult) -> pa.Table:
    entries = pa.array([FilterResult.to_column((result,)) for result in results], type=FILTER_RESULTS_FIELD.type)
    return table.set_column(table.schema.get_field_index(FILTER_RESULTS_FIELD.name), FILTER_RESULTS_FIELD, entries)


def test_planner_returns_gpu_filter_rejection_without_inference(
    planner: tuple[transnetv2.TransNetV2Planner, Mock], planner_input: pa.Table
) -> None:
    """Persist a failed GPU result as a terminal rejection without running the model."""
    actor, inference = planner
    failed = FilterResult(name="gpu", kind="blockiness", passed=False, score=0.9)

    result = actor(_with_gpu_results(planner_input, failed))

    validate_source_results(result.to_batches()[0])
    (row,) = result.to_pylist()
    assert row["rejection_reason"] == "filter:gpu"
    assert FilterResult.from_column(row["filter_results"]) == (failed,)
    inference.assert_not_called()


def test_planner_refuses_an_undetermined_gpu_filter_outcome(
    planner: tuple[transnetv2.TransNetV2Planner, Mock], planner_input: pa.Table
) -> None:
    """A missing deciding result is a host error, not an inference input."""
    actor, inference = planner

    with pytest.raises(RuntimeError, match="filter outcome is undetermined"):
        actor(planner_input)

    inference.assert_not_called()


@pytest.fixture
def gpu_plan(config: ResolvedVideoCutConfig, monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, ResolvedVideoCutConfig]:
    """Record transforms for two GPU filters without starting Ray or loading models."""
    first = FakeGpuFilterConfig(kind="blockiness", name="first", sample_fps=2.0)
    second = FakeGpuFilterConfig(kind="blockiness", name="second", sample_fps=1.0)
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2"},
        "source_gates": {"max_duration_s": 10.0},
        "source_filters": FilterBlockConfig(filters=(first, second)),
    }
    raw["execution"]["transnetv2"]["memory_gib"] = 3
    raw["execution"]["source_filters"] = {
        "first": {"batch_size": 7, "cpus": 2, "gpus": 0.5, "memory_gib": 1, "concurrency": 2}
    }
    resolved = ResolvedVideoCutConfig.resolve_data(raw)
    dataset = Mock()
    dataset.context = DataContext.get_current().copy()
    dataset.map.return_value = dataset
    dataset.map_batches.return_value = dataset
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    monkeypatch.setattr(transnetv2, "build_filter", stub_gpu_filter)
    transnetv2.plan(dataset, resolved, selected_sources=3)
    return dataset, resolved


def test_plan_places_gpu_filters_in_configured_order_before_inference(
    gpu_plan: tuple[Mock, ResolvedVideoCutConfig],
) -> None:
    """Run CPU decode, then each configured GPU filter, then inference."""
    dataset, _ = gpu_plan
    stages = dataset.map_batches.call_args_list

    assert [stage.args[0] for stage in stages] == [
        transnetv2.decode_sources,
        FrameFilterStage,
        FrameFilterStage,
        transnetv2.TransNetV2Planner,
    ]
    assert [stage.kwargs["fn_constructor_kwargs"]["filter_config"].name for stage in stages[1:3]] == ["first", "second"]


def test_plan_configures_gpu_filter_actor_resources_and_concurrency(
    gpu_plan: tuple[Mock, ResolvedVideoCutConfig],
) -> None:
    """Cap actors by the override or the selected rows, and prefetch without overlapping model calls."""
    dataset, resolved = gpu_plan
    first, second = [stage.kwargs for stage in dataset.map_batches.call_args_list[1:3]]
    assert resolved.source_filters is not None

    assert first["fn_constructor_kwargs"] == {
        "filter_config": resolved.source_filters.filters[0],
        "block": resolved.source_filters,
        "batch_size": 7,
    }
    assert (first["num_cpus"], first["num_gpus"], first["memory"]) == (2, 0.5, 1024**3)
    for settings, ceiling in ((first, 2), (second, 3)):
        assert settings["batch_size"] == 1
        assert settings["batch_format"] == "pyarrow"
        assert settings["max_concurrency"] == 1
        pool = settings["compute"]
        assert isinstance(pool, ActorPoolStrategy)
        assert (pool.min_size, pool.max_size, pool.max_tasks_in_flight_per_actor) == (1, ceiling, 2)


def test_plan_adds_gpu_payload_to_cpu_decode_memory(gpu_plan: tuple[Mock, ResolvedVideoCutConfig]) -> None:
    """Reserve 3 GiB plus (21 + 11) prepared frames of 48 B at the 10 s bound."""
    dataset, _ = gpu_plan

    assert dataset.map_batches.call_args_list[0].kwargs["memory"] == 3_221_227_008


def test_decode_sources_keep_source_bytes_zero_copy_and_nulls_failures(
    downloaded_source: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in source_bytes stays zero-copy large_binary for survivors and nulls errors/rejections immediately."""
    good_bytes = downloaded_source["media_bytes"]
    resume_partial = {"expected_subitem_count": 2, "completed_subitem_ids": ["sp0"]}
    cpu_filter = BlockinessFilterConfig(kind="blockiness", name="cpu", sample_fps=25.0, max_score=0.5)
    gpu_filter = FakeGpuFilterConfig(kind="blockiness", name="gpu", sample_fps=25.0, max_score=0.5)

    cpu_plugin = Mock(config=cpu_filter)
    # First surviving source passes, second fails CPU deciding filter.
    cpu_plugin.evaluate.side_effect = [
        FilterResult(name="cpu", kind="blockiness", passed=True, score=0.1),
        FilterResult(name="cpu", kind="blockiness", passed=False, score=0.9),
    ]

    def build(settings: BlockinessFilterConfig | FakeGpuFilterConfig) -> Mock:
        if settings.name == "cpu":
            return cpu_plugin
        return stub_gpu_filter(gpu_filter)

    monkeypatch.setattr(transnetv2, "build_filter", build)
    media_array = pa.array([good_bytes, None, b"not-an-mp4", good_bytes, good_bytes], type=pa.binary())
    batch = pa.table(
        {
            "source_id": pa.array(
                [make_source_id(f"s3://bucket/{i}.mp4") for i in range(5)],
                type=pa.string(),
            ),
            "source_uri": pa.array([f"s3://bucket/{i}.mp4" for i in range(5)], type=pa.string()),
            "media_bytes": media_array,
            "media_error": pa.array(
                [None, {"type": "MediaObjectError", "message": "missing", "code": None}, None, None, None],
            ),
            FANOUT_RESUME_COLUMN: pa.array([resume_partial, None, None, None, None], type=FANOUT_RESUME_FIELD.type),
        }
    )

    # evaluate_all=True: row 0 passes, row 1 download error, row 2 probe error, row 3 CPU filter fail -> nulled.
    small_batch = batch.slice(0, 4)
    decoded = transnetv2.decode_sources(
        small_batch,
        execution=ExecutionConfig(),
        gates=SourceGatesConfig(max_duration_s=10.0),
        block=FilterBlockConfig(filters=(cpu_filter, gpu_filter), evaluate_all=True),
        keep_source_bytes=True,
    )

    source_bytes = decoded[transnetv2.SOURCE_BYTES_COLUMN]
    assert source_bytes.type == pa.large_binary()
    assert source_bytes.to_pylist() == [good_bytes, None, None, None]
    # Kept row shares the input Arrow binary data buffer zero-copy.
    assert source_bytes.chunk(0).buffers()[2].address == media_array.buffers()[2].address
    assert decoded[FANOUT_RESUME_COLUMN].to_pylist() == [resume_partial, None, None, None]

    # Metadata gate rejection also nulls source_bytes immediately.
    gate_rejected = transnetv2.decode_sources(
        batch.slice(0, 1),
        execution=ExecutionConfig(),
        gates=SourceGatesConfig(min_duration_s=60.0),
        block=None,
        keep_source_bytes=True,
    )
    assert gate_rejected["rejection_reason"].to_pylist() == ["min_duration"]
    assert gate_rejected[transnetv2.SOURCE_BYTES_COLUMN].to_pylist() == [None]


def test_planner_pyav_keep_source_bytes_zero_copy_and_nulls_non_spanning_outcomes(
    downloaded_source: dict[str, Any],
    gpu_filter: FakeGpuFilterConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PyAV planner preserves source_bytes zero-copy for planned spans and nulls empty/rejected/error outcomes."""
    good_bytes = downloaded_source["media_bytes"]
    resume_partial = {"expected_subitem_count": 1, "completed_subitem_ids": ["sp0"]}
    block = FilterBlockConfig(filters=(gpu_filter,))
    monkeypatch.setattr(model_module, "load_transnetv2_model", Mock())
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    # Row 0: 1 span; Row 1: 0 spans; Row 2: GPU filter rejected; Row 3: scene error.
    monkeypatch.setattr(
        transnetv2,
        "predict_transitions",
        Mock(
            side_effect=[
                np.zeros(4, dtype=np.bool_),
                np.ones(4, dtype=np.bool_),
                InvalidMediaError("bad timeline"),
            ]
        ),
    )
    gpu_plugin = stub_gpu_filter(gpu_filter)
    gpu_plugin.evaluate.side_effect = [
        FilterResult(name="gpu", kind="blockiness", passed=True, score=0.1),
        FilterResult(name="gpu", kind="blockiness", passed=True, score=0.1),
        FilterResult(name="gpu", kind="blockiness", passed=False, score=0.9),
        FilterResult(name="gpu", kind="blockiness", passed=True, score=0.1),
    ]
    monkeypatch.setattr(transnetv2, "build_filter", Mock(return_value=gpu_plugin))
    monkeypatch.setattr("cosmos_curator.next.filters.stage.build_filter", Mock(return_value=gpu_plugin))

    media_array = pa.array([good_bytes] * 4, type=pa.large_binary())
    raw_batch = pa.table(
        {
            "source_id": pa.array([make_source_id(f"s3://bucket/{i}.mp4") for i in range(4)], type=pa.string()),
            "source_uri": pa.array([f"s3://bucket/{i}.mp4" for i in range(4)], type=pa.string()),
            "media_bytes": media_array,
            "media_error": pa.array([None] * 4),
            FANOUT_RESUME_COLUMN: pa.array([resume_partial, None, None, None], type=FANOUT_RESUME_FIELD.type),
        }
    )

    decoded = transnetv2.decode_sources(
        raw_batch,
        execution=ExecutionConfig(),
        gates=SourceGatesConfig(max_duration_s=10.0),
        block=block,
        keep_source_bytes=True,
    )
    filtered = FrameFilterStage(filter_config=gpu_filter, block=block, batch_size=4)(decoded)
    assert filtered[transnetv2.SOURCE_BYTES_COLUMN].to_pylist() == [good_bytes, good_bytes, None, good_bytes]

    planner = transnetv2.TransNetV2Planner(
        split=TransNetV2Config(min_duration_s=0.05),
        execution=ExecutionConfig(),
        block=block,
        keep_source_bytes=True,
    )
    planned = planner(filtered)

    assert planned.schema.equals(
        SOURCE_SCHEMA.append(FANOUT_RESUME_FIELD).append(transnetv2.SOURCE_BYTES_FIELD),
        check_metadata=True,
    )
    rows = planned.drop_columns([transnetv2.SOURCE_BYTES_COLUMN]).to_pylist()
    assert len(rows[0]["spans"]) == 1
    assert rows[1]["spans"] == []
    assert rows[1]["error_stage"] is None
    assert rows[1]["rejection_reason"] is None
    assert rows[2]["rejection_reason"] == "filter:gpu"
    assert rows[3]["error_stage"] == "source-decode"
    assert planned[FANOUT_RESUME_COLUMN].to_pylist() == [resume_partial, None, None, None]
    out_bytes = planned[transnetv2.SOURCE_BYTES_COLUMN]
    assert out_bytes.to_pylist() == [good_bytes, None, None, None]
    assert out_bytes.chunk(0).buffers()[2].address == media_array.buffers()[2].address

    with pytest.raises(ValueError, match="requires column 'source_bytes'"):
        planner(filtered.drop_columns([transnetv2.SOURCE_BYTES_COLUMN]))


def test_planner_nvdec_keep_source_bytes_zero_copy_and_fanout_resume(
    downloaded_source: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NVDEC planner reads media_bytes zero-copy, carries fanout_resume, and nulls errors/empty plans."""
    good_bytes = downloaded_source["media_bytes"]
    resume_partial = {"expected_subitem_count": 2, "completed_subitem_ids": ["sp0"]}
    fake_frames = DecodedFrames(
        frames=np.zeros((4, 27, 48, 3), dtype=np.uint8),
        pts_ns=np.array([0, 40_000_000, 80_000_000, 120_000_000], dtype=np.int64),
    )
    monkeypatch.setattr(model_module, "load_transnetv2_model", Mock())
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    monkeypatch.setattr(
        transnetv2_nvdec,
        "decode_frames_nvdec",
        Mock(side_effect=[fake_frames, fake_frames, InvalidMediaError("nvdec corrupt")]),
    )
    monkeypatch.setattr(
        transnetv2,
        "predict_transitions",
        Mock(side_effect=[np.zeros(4, dtype=np.bool_), np.ones(4, dtype=np.bool_)]),
    )
    planner = transnetv2.TransNetV2Planner(
        split=TransNetV2Config(decoder="nvdec", min_duration_s=0.05),
        execution=ExecutionConfig(),
        keep_source_bytes=True,
    )
    media_array = pa.array([good_bytes, good_bytes, good_bytes, None], type=pa.binary())
    batch = pa.table(
        {
            "source_id": pa.array([make_source_id(f"s3://bucket/{i}.mp4") for i in range(4)], type=pa.string()),
            "source_uri": pa.array([f"s3://bucket/{i}.mp4" for i in range(4)], type=pa.string()),
            "media_bytes": media_array,
            "media_error": pa.array(
                [None, None, None, {"type": "MediaObjectError", "message": "missing", "code": None}],
            ),
            FANOUT_RESUME_COLUMN: pa.array([resume_partial, None, None, None], type=FANOUT_RESUME_FIELD.type),
        }
    )

    planned = planner(batch)

    assert planned.schema.equals(
        SOURCE_SCHEMA.append(FANOUT_RESUME_FIELD).append(transnetv2.SOURCE_BYTES_FIELD),
        check_metadata=True,
    )
    assert planned[FANOUT_RESUME_COLUMN].to_pylist() == [resume_partial, None, None, None]
    out_bytes = planned[transnetv2.SOURCE_BYTES_COLUMN]
    assert out_bytes.to_pylist() == [good_bytes, None, None, None]
    assert out_bytes.chunk(0).buffers()[2].address == media_array.buffers()[2].address
    rows = planned.drop_columns([transnetv2.SOURCE_BYTES_COLUMN]).to_pylist()
    assert len(rows[0]["spans"]) == 1
    assert rows[1]["spans"] == []
    assert rows[1]["error_stage"] is None
    assert rows[2]["error_stage"] == "source-decode"
    assert rows[3]["error_stage"] == "source-read"


@pytest.mark.parametrize("decoder", ["pyav", "nvdec"])
def test_plan_threads_keep_source_bytes_opt_in(
    config: ResolvedVideoCutConfig,
    monkeypatch: pytest.MonkeyPatch,
    decoder: str,
) -> None:
    """keep_source_bytes=True opts decode and planner stages into carrying source_bytes."""
    raw = config.model_dump(mode="json") | {"split": {"method": "transnetv2", "decoder": decoder}}
    resolved = ResolvedVideoCutConfig.resolve_data(raw)
    dataset = Mock()
    dataset.context = DataContext.get_current().copy()
    dataset.map.return_value = dataset
    dataset.map_batches.return_value = dataset
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())

    transnetv2.plan(dataset, resolved, selected_sources=2, keep_source_bytes=True)

    if decoder == "pyav":
        decode_call, planner_call = dataset.map_batches.call_args_list
        assert decode_call.kwargs["fn_kwargs"]["keep_source_bytes"] is True
        assert planner_call.kwargs["fn_constructor_kwargs"]["keep_source_bytes"] is True
    else:
        (planner_call,) = dataset.map_batches.call_args_list
        assert planner_call.kwargs["fn_constructor_kwargs"]["keep_source_bytes"] is True
