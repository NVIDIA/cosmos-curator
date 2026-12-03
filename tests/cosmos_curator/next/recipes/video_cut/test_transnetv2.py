# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TransNetV2 stages: download and GPU admission, native-cadence decoding, scene policy, and source outcomes."""

import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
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
from cosmos_curator.next.core.ray_autoscaling import ReleasePendingDownloadActors
from cosmos_curator.next.media.failures import InvalidMediaError, UnsupportedMediaError
from cosmos_curator.next.media.fetch import FetchMediaBytes
from cosmos_curator.next.media.ffmpeg import probe_video_path
from cosmos_curator.next.recipes.video_cut import pipeline, transnetv2, transnetv2_nvdec
from cosmos_curator.next.recipes.video_cut.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_cut.config import (
    ExecutionConfig,
    ResolvedVideoCutConfig,
    TransNetV2Config,
)
from cosmos_curator.next.recipes.video_cut.contracts import SOURCE_SCHEMA, make_source_id, make_span_id
from cosmos_curator.next.recipes.video_cut.discovery import discover_items
from cosmos_curator.next.utils import media_reader
from tests.cosmos_curator.next.recipes.video_cut.conftest import SOURCE_URIS

_URI = "s3://test-bucket/source.mp4"


@pytest.mark.parametrize(
    ("transitions", "expected"),
    [
        ([False, False, False, False], [(0, 1_000_000_000), (1_000_000_000, 2_000_000_000)]),
        ([False, True, False, False], [(0, 200_000_000), (700_000_000, 1_700_000_000), (1_700_000_000, 2_000_000_000)]),
        ([True, True, False, True], [(700_000_000, 1_000_000_000)]),
        ([True, True, True, True], []),
    ],
)
def test_scene_boundaries_use_timestamps_and_include_the_last_frame(
    transitions: list[bool], expected: list[tuple[int, int]]
) -> None:
    """Transition runs are omitted, long scenes tile, and the last scene ends at source duration."""
    spans = transnetv2.scene_spans(
        np.asarray(transitions),
        np.asarray([0, 200_000_000, 700_000_000, 1_000_000_000]),
        duration_ns=2_000_000_000,
        split=TransNetV2Config(min_duration_s=0.1, max_duration_s=1.0),
    )
    assert [(span.start_ns, span.end_ns) for span in spans] == expected


def test_short_scenes_and_tails_are_dropped() -> None:
    """The minimum applies to both detected scenes and the remainder of a long scene."""
    spans = transnetv2.scene_spans(
        np.asarray([False, True, False]),
        np.asarray([0, 100_000_000, 200_000_000]),
        duration_ns=1_300_000_000,
        split=TransNetV2Config(min_duration_s=0.2, max_duration_s=1.0),
    )
    assert [(span.start_ns, span.end_ns) for span in spans] == [(200_000_000, 1_200_000_000)]


def test_decode_retains_native_pts_and_resizes(video_path: Path) -> None:
    """Decoding does not replace variable frame timing with average-FPS estimates."""
    frames, timestamps = transnetv2.decode_frames(video_path, threads=1)
    assert frames.shape == (4, 27, 48, 3)
    assert frames.dtype == np.uint8
    np.testing.assert_array_equal(timestamps, [0, 40_000_000, 120_000_000, 240_000_000])


def test_threaded_decode_resizes_frames_in_order(video_path: Path) -> None:
    """A long source's extra decoder threads and resize thread reproduce single-threaded output."""
    frames, timestamps = transnetv2.decode_frames(video_path, threads=1)
    threaded_frames, threaded_timestamps = transnetv2.decode_frames(video_path, threads=4)
    np.testing.assert_array_equal(threaded_frames, frames)
    np.testing.assert_array_equal(threaded_timestamps, timestamps)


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
    decoded = transnetv2.decode_sources(pa.Table.from_pylist([downloaded]), execution=config.execution).to_pylist()[0]
    assert decoded["source_id"] == source[0]["source_id"]
    assert decoded["error_stage"] is None
    assert decoded["source_size_bytes"] == video_path.stat().st_size
    assert decoded["timestamps_ns"] == [0, 40_000_000, 120_000_000, 240_000_000]


def test_decode_transport_preserves_frames_and_drops_encoded_bytes(video_path: Path) -> None:
    """Mixed success/error batches carry only small RGB frames and exact PTS across Arrow."""
    execution = ExecutionConfig()
    source = {"source_id": make_source_id(_URI), "source_uri": _URI, "media_bytes": video_path.read_bytes()}
    decoded = transnetv2.decode_sources(
        pa.Table.from_pylist(
            [
                source | {"media_error": None},
                source
                | {
                    "media_bytes": None,
                    "media_error": {"type": "MediaObjectError", "message": "missing source", "code": None},
                },
            ]
        ),
        execution=execution,
    )
    assert "media_bytes" not in decoded.column_names
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, decoded.schema) as writer:
        writer.write_table(decoded)
    rows = pa.ipc.open_stream(sink.getvalue()).read_all().to_pylist()
    frames, timestamps = transnetv2.decode_frames(video_path, threads=execution.transnetv2.cpus)
    np.testing.assert_array_equal(np.frombuffer(rows[0]["frame_bytes"], dtype=np.uint8).reshape(frames.shape), frames)
    np.testing.assert_array_equal(rows[0]["timestamps_ns"], timestamps)
    assert rows[0]["source_size_bytes"] == video_path.stat().st_size
    assert rows[0]["source_duration_ns"] == probe_video_path(video_path).duration_ns
    assert rows[1]["error_stage"] == "source-read"
    assert rows[1]["error_message"] == "missing source"
    assert rows[1]["frame_bytes"] == b""
    assert rows[1]["timestamps_ns"] == []


@pytest.mark.parametrize(
    ("operation", "stage"), [("probe_video_path", "source-probe"), ("decode_frames", "source-decode")]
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
            transnetv2.decode_sources(batch, execution=ExecutionConfig())
    else:
        row = transnetv2.decode_sources(batch, execution=ExecutionConfig()).to_pylist()[0]
        assert row["source_id"] == source["source_id"]
        assert row["error_stage"] == stage
        assert row["error_message"] == "injected failure"
        assert row["source_duration_ns"] is None
        assert row["frame_bytes"] == b""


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
    decode_gpu = Mock(side_effect=partial(transnetv2.decode_frames, threads=1))
    monkeypatch.setattr(transnetv2_nvdec, "decode_frames_nvdec", decode_gpu)
    decoded = pa.Table.from_pylist([source])
    if not nvdec:
        decoded = transnetv2.decode_sources(decoded, execution=ExecutionConfig())
    monkeypatch.setattr(transnetv2, "decode_frames", Mock(side_effect=AssertionError("GPU actors must not decode")))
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
        missing = transnetv2.decode_sources(missing, execution=ExecutionConfig())
    failed = planner(missing).to_pylist()[0]
    assert failed["error_stage"] == "source-read"
    assert failed["spans"] == []


def test_nvdec_invalid_pyav_input_becomes_source_error(video_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Invalid data found after probing becomes a terminal decode error before GPU initialization."""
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
    row = transnetv2._decode_source(source, ExecutionConfig(), nvdec=True)
    assert row["error_stage"] == "source-decode"
    assert row["error_message"] == "Source contains invalid video data"
    assert row["frame_bytes"] == b""
    assert row["timestamps_ns"] == []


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
            transnetv2._decode_source(source, ExecutionConfig(), nvdec=True)
    else:
        row = transnetv2._decode_source(source, ExecutionConfig(), nvdec=True)
        assert (row["error_stage"], row["error_message"]) == ("source-decode", "NVDEC failed")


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
    decoded = transnetv2.decode_sources(pa.Table.from_pylist([source]), execution=ExecutionConfig())
    with pytest.raises(RuntimeError, match="inference failed"):
        planner(decoded)
    monkeypatch.setattr(transnetv2, "decode_frames", Mock(side_effect=InvalidMediaError("invalid media")))
    failed_decode = transnetv2.decode_sources(pa.Table.from_pylist([source]), execution=ExecutionConfig())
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
    assert decode["fn_kwargs"] == {"execution": config.execution}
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
