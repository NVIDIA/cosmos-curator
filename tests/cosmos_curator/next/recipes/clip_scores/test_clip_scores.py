# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise encoded clips, score-only config, and published result ownership."""

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import av
import lance
import numpy as np
import pyarrow as pa
import pytest
import ray
import torch
from pydantic import ValidationError

from cosmos_curator.models.clip_aesthetics import CLIPAestheticScorer
from cosmos_curator.models.clip_preprocessing import clip_resize_and_crop
from cosmos_curator.next.enrichment.execution import ProcessingScope
from cosmos_curator.next.filters.aesthetic import plugin as aesthetic_plugin
from cosmos_curator.next.filters.aesthetic.config import AestheticFilterConfig
from cosmos_curator.next.filters.aesthetic.plugin import AestheticFilter
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.contracts import FilterResult
from cosmos_curator.next.filters.frames import GpuFrames, frames_column
from cosmos_curator.next.filters.stage import FrameFilterStage
from cosmos_curator.next.recipes.clip_scores import processing
from cosmos_curator.next.recipes.clip_scores.bindings import resolve_bindings, scorer_contract_ids
from cosmos_curator.next.recipes.clip_scores.config import ResolvedClipScoresConfig
from cosmos_curator.next.recipes.clip_scores.contracts import READ_COLUMNS, validate_terminal_batch
from cosmos_curator.next.recipes.clip_scores.pipeline import run_config, score_clips
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA
from cosmos_curator.next.utils.media_reader import MediaSystemicError
from cosmos_curator.pipelines.builtin_pipeline_kinds import BUILTIN_PIPELINE_KINDS
from tests.cosmos_curator.next.aesthetic_video import write_aesthetic_video
from tests.cosmos_curator.next.filters.helpers import PlainConfig, SideDataProbe, VectorConfig

type ScoreConfigData = Callable[..., dict[str, Any]]


@pytest.fixture
def config_data(tmp_path: Path) -> ScoreConfigData:
    """Build run configs whose scorers can use different sample grids."""

    def make(*names: str, fps: float = 2.0) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "clip-scores",
            "input": {"media_root": str(tmp_path / "media")},
            "scorers": [
                {"kind": "blockiness", "name": name, "sample_fps": fps + index} for index, name in enumerate(names)
            ],
            "execution": {"progress": False, "publication_memory_gib": 0.25, "rows_per_checkpoint": 1},
        }

    return make


@pytest.fixture
def encoded_clip(tmp_path: Path) -> Path:
    """Encode alternating weak and strong block edges into a small H.264 clip."""
    path = tmp_path / "clip.mp4"
    y, x = np.indices((64, 64))
    light_tiles = (x // 8 + y // 8) % 2 == 0
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libopenh264", rate=4)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        for luminance in (64, 224, 64, 224):
            rgb = np.repeat(np.where(light_tiles, luminance, 16).astype(np.uint8)[..., None], 3, axis=2)
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return path


@pytest.fixture
def clip_row(encoded_clip: Path) -> dict[str, Any]:
    """Make one span with a completed transcode and unrelated source score."""
    return {
        "source_id": "source-ok",
        "source_uri": "/data/test-source.mp4",
        "stream_index": 0,
        "span_id": "span-ok",
        "start_ns": 0,
        "end_ns": 1_000_000_000,
        "filter_results": [{"name": "source", "kind": "blockiness", "passed": None, "score": 9876.0}],
        "transcode_contract_id": "transcode-v1",
        "clip_id": "clip-ok",
        "clip_uri": str(encoded_clip),
        "clip_size_bytes": encoded_clip.stat().st_size,
        "clip_duration_ns": 1_000_000_000,
        "clip_width": 64,
        "clip_height": 64,
        "clip_frame_rate": 4.0,
        "clip_frame_count": 4,
        "clip_video_codec": "h264",
    }


def test_registered_config_rejects_thresholds(config_data: ScoreConfigData) -> None:
    """The registered host accepts score-only plugins, not decisions."""
    kind = BUILTIN_PIPELINE_KINDS.get("clip-scores")
    assert kind.name == "clip-scores"

    data = config_data("blockiness")
    data["scorers"][0]["max_score"] = 1.0
    with pytest.raises(ValidationError, match="score-only"):
        ResolvedClipScoresConfig.resolve_data(data)


@pytest.mark.parametrize("root", ["{tmp_path}/media", "s3://example-bucket/curated/media"], ids=["local", "s3"])
def test_config_derives_table_and_staging_from_media_root(
    config_data: ScoreConfigData, tmp_path: Path, root: str
) -> None:
    """Default the clip table and staging root under the video-transcode media root."""
    media_root = root.format(tmp_path=tmp_path)
    data = config_data("blockiness")
    data["input"]["media_root"] = media_root
    config = ResolvedClipScoresConfig.resolve_data(data)
    assert config.input.clips_lance_uri == f"{media_root}/lance"
    assert config.output.staging_root_uri == f"{media_root}/staging/clip-scores"


def test_config_keeps_locations_set_beside_media_root(config_data: ScoreConfigData, tmp_path: Path) -> None:
    """Use an explicitly set clip table and staging root instead of the media-root defaults."""
    data = config_data("blockiness")
    data["input"]["clips_lance_uri"] = str(tmp_path / "spans.lance")
    data["output"] = {"staging_root_uri": str(tmp_path / "staging")}
    config = ResolvedClipScoresConfig.resolve_data(data)
    assert config.input.clips_lance_uri == str(tmp_path / "spans.lance")
    assert config.output.staging_root_uri == str(tmp_path / "staging")


@pytest.mark.parametrize(
    ("table", "staging"),
    [
        pytest.param("spans.lance", "spans.lance", id="same"),
        pytest.param("spans.lance", "spans.lance/staging", id="staging-inside-table"),
        pytest.param("spans.lance", ".", id="staging-contains-table"),
        pytest.param("spans.lance", "/", id="staging-is-root"),
        pytest.param("/", "staging", id="table-is-root"),
        pytest.param("spans.lance", "media/clips/staging", id="staging-inside-clips"),
        pytest.param("media/clips/spans.lance", "staging", id="table-inside-clips"),
    ],
)
def test_config_rejects_overlapping_locations(
    config_data: ScoreConfigData, tmp_path: Path, table: str, staging: str
) -> None:
    """Reject a table, staging root and clip directory that overlap, including at the filesystem root."""
    data = config_data("blockiness")
    # An absolute part replaces tmp_path, so "/" denotes the filesystem root.
    data["input"]["clips_lance_uri"] = str(tmp_path / table)
    data["output"] = {"staging_root_uri": str(tmp_path / staging)}
    with pytest.raises(ValidationError, match="separate directories"):
        ResolvedClipScoresConfig.resolve_data(data)


def test_config_accepts_sibling_staging_sharing_the_table_name_prefix(
    config_data: ScoreConfigData, tmp_path: Path
) -> None:
    """Accept a sibling staging directory whose name starts with the clip table's name."""
    data = config_data("blockiness")
    data["input"]["clips_lance_uri"] = str(tmp_path / "spans.lance")
    data["output"] = {"staging_root_uri": str(tmp_path / "spans.lance-staging")}
    config = ResolvedClipScoresConfig.resolve_data(data)
    assert config.output.staging_root_uri.endswith("spans.lance-staging")


def test_aesthetic_resolves_with_cpu_blockiness(config_data: ScoreConfigData) -> None:
    """Select the one-fps score-only GPU plugin alongside a CPU scorer."""
    data = config_data("blockiness")
    data["scorers"].insert(0, {"kind": "aesthetic", "name": "aesthetic"})
    config = ResolvedClipScoresConfig.resolve_data(data)
    aesthetic, blockiness = config.scorers
    assert isinstance(aesthetic, AestheticFilterConfig)
    assert blockiness.device == "cpu"
    assert aesthetic.sample_fps == 1.0
    assert aesthetic.min_samples is None
    assert not aesthetic.deciding


@pytest.mark.parametrize(("config_type", "exported"), [(VectorConfig, True), (PlainConfig, False)])
def test_clip_decode_applies_declared_decoder_settings(
    encoded_clip: Path, config_type: type[PlainConfig], *, exported: bool
) -> None:
    """A clip decode exports the side data a scorer declares, and only then."""
    probe = SideDataProbe(config_type(name="probe", sample_fps=4.0))
    index, _ = processing.filter_index(encoded_clip, 1_000_000_000)
    processing.decode_clip(encoded_clip, processing.FilterFrameCollector([probe], index, 1_000_000_000))
    assert len(probe.seen) == 4
    assert any(probe.seen) is exported


@pytest.fixture
def aesthetic_clip(tmp_path: Path, clip_row: dict[str, Any]) -> dict[str, Any]:
    """Build a span row for the aesthetic sample clip."""
    path = tmp_path / "aesthetic.mp4"
    write_aesthetic_video(path)
    return clip_row | {
        "end_ns": 3_000_000_000,
        "clip_uri": str(path),
        "clip_size_bytes": path.stat().st_size,
        "clip_duration_ns": 3_000_000_000,
        "clip_width": 320,
        "clip_height": 240,
        "clip_frame_rate": 2.0,
        "clip_frame_count": 6,
    }


@pytest.fixture
def mixed_scorers(config_data: ScoreConfigData) -> ResolvedClipScoresConfig:
    """Configure CPU and GPU scores together, with aesthetic first by name."""
    data = config_data("blockiness")
    data["scorers"].append({"kind": "aesthetic", "name": "aesthetic"})
    return ResolvedClipScoresConfig.resolve_data(data)


@pytest.mark.parametrize(
    ("decode_memory_max_duration_s", "frame_bytes"),
    [(1.0, 301_056), (10.0, 1_655_808)],
    ids=["1s", "10s"],
)
def test_gpu_frame_preparation_reserves_cpu_memory_plus_payload(
    config_data: ScoreConfigData,
    monkeypatch: pytest.MonkeyPatch,
    decode_memory_max_duration_s: float,
    frame_bytes: int,
) -> None:
    """Reserve memory for the decode worker from execution cap plus prepared GPU frames."""
    monkeypatch.setattr(AestheticFilter, "preflight", lambda _plugin: None)
    data = config_data("blockiness")
    data["scorers"].append({"kind": "aesthetic", "name": "aesthetic"})
    data["execution"]["decode_memory_max_duration_s"] = decode_memory_max_duration_s
    config = ResolvedClipScoresConfig.resolve_data(data)
    rows = Mock(spec=ray.data.Dataset)
    repartitioned = Mock(spec=ray.data.Dataset, context=ray.data.DataContext())
    rows.repartition.return_value = repartitioned
    result_schema = resolve_bindings(config).spec.result_schema
    scope = Mock(spec=ProcessingScope, selected_rows=1, result_schema=result_schema)
    scope.read.return_value = rows

    score_clips(scope, config)

    (prepare,) = repartitioned.map_batches.call_args_list
    assert prepare.args == (processing.prepare_gpu_batch,)
    assert prepare.kwargs["memory"] == 2 * 1024**3 + frame_bytes


def test_prepare_gpu_batch_records_each_batch_on_the_worker_report(
    aesthetic_clip: dict[str, Any],
    mixed_scorers: ResolvedClipScoresConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Count the output rows of each GPU preparation call, including terminal media failures."""
    unreadable = tmp_path / "unreadable.mp4"
    unreadable.write_bytes(b"not an MP4 container")
    reported_rows: list[int] = []

    @contextmanager
    def record_call(*, rows: int) -> Iterator[None]:
        yield
        reported_rows.append(rows)

    reader = processing.MediaObjectReader(
        storage_profile=mixed_scorers.execution.storage_profile, max_attempts=mixed_scorers.execution.media_attempts
    )
    report = SimpleNamespace(reader=reader, record_call=record_call)
    monkeypatch.setattr(processing, "_clip_reader_report", lambda *_: report)
    aesthetic, blockiness = mixed_scorers.scorers
    block = FilterBlockConfig(filters=(blockiness, aesthetic), evaluate_all=True)
    spec = resolve_bindings(mixed_scorers).spec
    ready = aesthetic_clip | {"fragment_id": 0, "row_offset": 0}
    failure = ready | {"clip_id": "clip-unreadable", "clip_uri": str(unreadable), "row_offset": 1}
    batch = pa.Table.from_pylist([ready, failure], schema=spec.read_schema(READ_COLUMNS))

    processing.prepare_gpu_batch(batch.slice(0, 1), block=block, execution=mixed_scorers.execution)
    processing.prepare_gpu_batch(batch, block=block, execution=mixed_scorers.execution)

    assert reported_rows == [1, 2]


@pytest.mark.parametrize("frame_scores", [(9.0, 2.0, 5.0), (9.0, 5.0, 2.0)], ids=["min-in-first", "min-in-last"])
def test_cpu_and_aesthetic_share_decode_and_keep_the_minimum(
    aesthetic_clip: dict[str, Any],
    mixed_scorers: ResolvedClipScoresConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frame_scores: tuple[float, float, float],
) -> None:
    """Run clip preparation and the shared actor stage, substituting only model calls."""
    aesthetic, blockiness = mixed_scorers.scorers
    block = FilterBlockConfig(filters=(blockiness, aesthetic), evaluate_all=True)
    spec = resolve_bindings(mixed_scorers).spec
    unreadable = tmp_path / "unreadable.mp4"
    unreadable.write_bytes(b"not an MP4 container")
    ready = aesthetic_clip | {"fragment_id": 0, "row_offset": 0}
    failure = ready | {"clip_id": "clip-unreadable", "clip_uri": str(unreadable), "row_offset": 1}
    decoded = []
    decode = processing.decode_clip

    def observe_decode(path: Path, collector: processing.FilterFrameCollector) -> None:
        decoded.append(path)
        decode(path, collector)

    calls: list[int] = []

    def embed(crops: torch.Tensor) -> torch.Tensor:
        calls.append(len(crops))
        assert crops.shape[1:] == (3, 224, 224)
        return crops

    def score(_embeds: torch.Tensor) -> torch.Tensor:
        return torch.tensor(frame_scores[:2] if len(calls) == 1 else frame_scores[2:])

    embedder = Mock(side_effect=embed, device=torch.device("cpu"))
    monkeypatch.setattr(processing, "decode_clip", observe_decode)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(aesthetic_plugin, "CLIPVisionEmbedder", lambda _dir, **_kwargs: embedder)
    monkeypatch.setattr(aesthetic_plugin, "load_aesthetic_head", lambda _path, **_kwargs: score)

    batch = pa.Table.from_pylist([ready, failure], schema=spec.read_schema(READ_COLUMNS))
    prepared = processing.prepare_gpu_batch(batch, block=block, execution=mixed_scorers.execution)
    assert decoded == [Path(aesthetic_clip["clip_uri"])]
    frame_column = frames_column(aesthetic.name)
    frames, skipped = GpuFrames.from_arrow(prepared[frame_column])
    assert frames is not None
    assert frames.pts_ns.tolist() == [0, 1_000_000_000, 2_000_000_000]
    assert skipped is None

    scored = FrameFilterStage(filter_config=aesthetic, block=block, batch_size=2)(prepared)
    assert calls == [2, 1]
    assert frame_column not in scored.column_names
    contracts = scorer_contract_ids(mixed_scorers)
    good, failed = processing.finish_gpu_batch(
        scored, contracts=contracts, result_schema=spec.result_schema
    ).to_pylist()
    assert good["clip_score_aesthetic"] == {
        "score": 2.0,
        "status": "ok",
        "contract_id": contracts["clip_score_aesthetic"],
        "error_type": None,
    }
    assert good["clip_score_blockiness"]["score"] > 0
    for name in contracts:
        assert failed[name]["status"] == "media_error"
        assert failed[name]["error_type"] == "invalid_media"
        assert failed[name]["score"] is None


@pytest.mark.env("default")
def test_real_aesthetic_minimum_published_to_lance(
    mixed_scorers: ResolvedClipScoresConfig, aesthetic_clip: dict[str, Any]
) -> None:
    """Compare the published minimum with reference scores of the same CPU crops of the clip frames."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA and staged clip_vit and aesthetic_scorer weights in the default runtime")
    uri = mixed_scorers.input.clips_lance_uri
    lance.write_dataset(pa.Table.from_pylist([aesthetic_clip], schema=CLIP_SCHEMA), uri, data_storage_version="2.2")
    owns_ray = not ray.is_initialized()
    try:
        assert run_config(mixed_scorers)["processed_rows"] == 1
    finally:
        if owns_ray:
            ray.shutdown()

    with av.open(aesthetic_clip["clip_uri"]) as container:
        sampled = np.stack(
            [frame.to_ndarray(format="rgb24") for i, frame in enumerate(container.decode(video=0)) if i % 2 == 0]
        )
    assert sampled.shape == (3, 240, 320, 3)
    # Legacy resizes on the GPU and the filter on the CPU, and a resized pixel can round one level apart between them,
    # so the reference scores the filter's 224 x 224 crops, which legacy's own resize and crop leave unchanged.
    crops = clip_resize_and_crop(torch.from_numpy(sampled).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).numpy()
    model = CLIPAestheticScorer()
    model.setup()
    frame_scores = model(crops).cpu().numpy()
    expected = float(frame_scores.min())
    assert float(frame_scores.max()) > expected + 1e-3
    (row,) = lance.dataset(uri).to_table().to_pylist()
    assert row["clip_score_aesthetic"]["status"] == "ok"
    assert row["clip_score_aesthetic"]["score"] == pytest.approx(expected, abs=1e-4)
    assert row["clip_score_blockiness"]["status"] == "ok"
    assert row["filter_results"] == aesthetic_clip["filter_results"]


@pytest.fixture
def score_clip_batch(clip_row: dict[str, Any], config_data: ScoreConfigData) -> Callable[..., pa.Table]:
    """Score a real video and any preceding rows in the same two-scorer batch."""
    config = ResolvedClipScoresConfig.resolve_data(config_data("blockiness", "blockiness_dense"))

    def score(*preceding_rows: dict[str, Any]) -> pa.Table:
        return _score_rows(config, *preceding_rows, clip_row)

    return score


def test_two_scorers_share_one_decode(
    score_clip_batch: Callable[[], pa.Table], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use each scorer's own sampling grid in a single clip decode."""
    decode_calls = []
    decode = processing.decode_clip

    def observe_decode(path: Path, collector: processing.FilterFrameCollector) -> None:
        decode_calls.append(path)
        decode(path, collector)

    monkeypatch.setattr(processing, "decode_clip", observe_decode)
    (row,) = score_clip_batch().to_pylist()
    # At 4 fps, 2 Hz selects weak frames 0 and 2; 3 Hz selects frames 0, 1, and 3.
    assert 0 < row["clip_score_blockiness"]["score"] < row["clip_score_blockiness_dense"]["score"]
    assert len(decode_calls) == 1


def _score_rows(config: ResolvedClipScoresConfig, *rows: dict[str, Any]) -> pa.Table:
    spec = resolve_bindings(config).spec
    batch = pa.Table.from_pylist(
        [row | {"fragment_id": 0, "row_offset": offset} for offset, row in enumerate(rows)],
        schema=spec.read_schema(READ_COLUMNS),
    )
    return processing.score_batch(
        batch,
        block=FilterBlockConfig(filters=config.scorers, evaluate_all=True),
        contracts=scorer_contract_ids(config),
        execution=config.execution,
        result_schema=spec.result_schema,
    )


def _with_motion(data: dict[str, Any]) -> ResolvedClipScoresConfig:
    data["scorers"].append({"kind": "motion", "name": "motion"})
    return ResolvedClipScoresConfig.resolve_data(data)


@pytest.fixture
def intra_clip_row(tmp_path: Path, clip_row: dict[str, Any]) -> dict[str, Any]:
    """Make a span whose H.264 clip has only intra frames, so its decoder exports no motion vectors."""
    path = tmp_path / "intra.mp4"
    y, x = np.indices((64, 64))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libopenh264", rate=4)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        stream.codec_context.gop_size = 1
        for index in range(4):
            tiles = (((x + 2 * index) // 8 + y // 8) % 2 * 255).astype(np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.repeat(tiles[..., None], 3, axis=2), "rgb24")))
        container.mux(stream.encode(None))
    return clip_row | {"clip_uri": str(path), "clip_size_bytes": path.stat().st_size}


def _motion_score_batch(status: str, score: float | None) -> pa.RecordBatch:
    result = {"score": score, "status": status, "contract_id": "motion-v1", "error_type": None}
    return pa.RecordBatch.from_pylist([{"clip_id": "clip-ok", "clip_score_motion": result}])


def test_terminal_validation_accepts_not_measurable_with_null_score() -> None:
    """A null score is terminal as not_measurable."""
    validate_terminal_batch(_motion_score_batch("not_measurable", None), contracts={"clip_score_motion": "motion-v1"})


def test_terminal_validation_accepts_a_measured_zero() -> None:
    """A score of exactly 0 is terminal as ok."""
    validate_terminal_batch(_motion_score_batch("ok", 0.0), contracts={"clip_score_motion": "motion-v1"})


@pytest.mark.parametrize(("status", "score"), [("not_measurable", 0.0), ("ok", None)])
def test_terminal_validation_refuses_a_score_that_disagrees_with_status(status: str, score: float | None) -> None:
    """Without an error, an ok status requires a score and not_measurable carries none."""
    with pytest.raises(ValueError, match="Invalid terminal clip_score_motion"):
        validate_terminal_batch(_motion_score_batch(status, score), contracts={"clip_score_motion": "motion-v1"})


def test_a_measured_zero_is_an_ok_score() -> None:
    """A scorer that measured exactly 0, such as motion on a static clip, records ok, not not_measurable."""
    zero = FilterResult(name="motion", kind="motion", passed=None, score=0.0)
    row = processing._score_row(
        {"clip_id": "clip-ok", "fragment_id": 0, "row_offset": 0}, [zero], None, {"clip_score_motion": "motion-v1"}
    )
    assert row["clip_score_motion"] == {"score": 0.0, "status": "ok", "contract_id": "motion-v1", "error_type": None}


def test_unmeasurable_motion_keeps_rgb_scores(config_data: ScoreConfigData, intra_clip_row: dict[str, Any]) -> None:
    """A clip without vectors gives motion a null not_measurable result and leaves the RGB scorer's score."""
    config = _with_motion(config_data("blockiness"))
    table = _score_rows(config, intra_clip_row)
    validate_terminal_batch(table.to_batches()[0], contracts=scorer_contract_ids(config))
    (row,) = table.to_pylist()
    assert row["clip_score_motion"]["status"] == "not_measurable"
    assert row["clip_score_motion"]["score"] is None
    assert row["clip_score_motion"]["error_type"] is None
    assert row["clip_score_blockiness"]["status"] == "ok"
    assert row["clip_score_blockiness"]["score"] > 0


def test_motion_shares_the_decode_and_leaves_rgb_scores_unchanged(
    config_data: ScoreConfigData, clip_row: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exporting vectors for motion neither adds a decode nor changes a blockiness score."""
    alone = _score_rows(ResolvedClipScoresConfig.resolve_data(config_data("blockiness")), clip_row).to_pylist()[0]
    decode_calls = []
    decode = processing.decode_clip

    def observe_decode(path: Path, collector: processing.FilterFrameCollector) -> None:
        decode_calls.append(path)
        decode(path, collector)

    monkeypatch.setattr(processing, "decode_clip", observe_decode)
    (row,) = _score_rows(_with_motion(config_data("blockiness")), clip_row).to_pylist()
    assert len(decode_calls) == 1
    assert row["clip_score_motion"]["status"] == "ok"
    assert row["clip_score_blockiness"]["score"] == alone["clip_score_blockiness"]["score"]


def test_score_batch_records_each_batch_on_the_worker_report(
    score_clip_batch: Callable[..., pa.Table],
    clip_row: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Count the rows of each completed batch, including terminal media failures."""
    unreadable = tmp_path / "unreadable.mp4"
    unreadable.write_bytes(b"not an MP4 container")
    reported_rows: list[int] = []

    @contextmanager
    def record_call(*, rows: int) -> Iterator[None]:
        yield
        reported_rows.append(rows)

    report = SimpleNamespace(
        reader=processing.MediaObjectReader(storage_profile="default", max_attempts=3), record_call=record_call
    )
    monkeypatch.setattr(processing, "_clip_reader_report", lambda *_: report)

    score_clip_batch()
    score_clip_batch(clip_row | {"clip_id": "clip-unreadable", "clip_uri": str(unreadable)})

    assert reported_rows == [1, 2]


def test_invalid_clip_is_a_terminal_media_error(score_clip_batch: Callable[[], pa.Table], encoded_clip: Path) -> None:
    """A real unreadable container produces media errors rather than bogus scores."""
    encoded_clip.write_bytes(b"not an MP4 container")
    (row,) = score_clip_batch().to_pylist()
    for name in ("clip_score_blockiness", "clip_score_blockiness_dense"):
        assert row[name]["status"] == "media_error"
        assert row[name]["error_type"] == "invalid_media"
        assert row[name]["score"] is None


def test_audio_only_clip_does_not_abort_other_scores(
    score_clip_batch: Callable[..., pa.Table], clip_row: dict[str, Any], tmp_path: Path
) -> None:
    """An MP4 without video is terminal for all scorers and does not stop the batch."""
    audio_path = tmp_path / "audio-only.mp4"
    with av.open(str(audio_path), mode="w") as container:
        audio = container.add_stream("aac", rate=48_000)
        audio.layout = "mono"
        silence = av.AudioFrame.from_ndarray(np.zeros((1, 48_000), dtype=np.float32), format="fltp", layout="mono")
        silence.sample_rate = 48_000
        container.mux(audio.encode(silence))
        container.mux(audio.encode(None))

    audio_row = clip_row | {"clip_id": "clip-audio-only", "clip_uri": str(audio_path)}
    failed, scored = score_clip_batch(audio_row).to_pylist()
    for name in ("clip_score_blockiness", "clip_score_blockiness_dense"):
        assert failed[name]["status"] == "media_error"
        assert failed[name]["error_type"] == "invalid_media"
        assert failed[name]["score"] is None
        assert scored[name]["status"] == "ok"
        assert scored[name]["score"] > 0


def test_unexpected_index_error_does_not_create_terminal_scores(
    score_clip_batch: Callable[[], pa.Table], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A valid video with an unexpected indexing error still fails the attempt."""
    error = IndexError("fixture indexing defect")

    def fail_index(*_args: object) -> None:
        raise error

    monkeypatch.setattr(processing, "filter_index", fail_index)
    with pytest.raises(IndexError, match="fixture indexing defect") as exc:
        score_clip_batch()
    assert exc.value is error


def test_unavailable_read_path_does_not_create_terminal_scores(
    score_clip_batch: Callable[[], pa.Table], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Systemic read failures propagate even when the row's URI is valid."""
    message = "fixture storage authorization failure"

    def denied(*_args: object) -> None:
        raise MediaSystemicError(message)

    monkeypatch.setattr(processing.MediaObjectReader, "local_path", denied)
    with pytest.raises(MediaSystemicError, match=message):
        score_clip_batch()


def test_pending_span_refuses_before_ready_rows_are_scored(
    config_data: ScoreConfigData, clip_row: dict[str, Any]
) -> None:
    """A later pending row blocks the run and all scores remain null."""
    config = ResolvedClipScoresConfig.resolve_data(config_data("blockiness"))
    pending = {
        "source_id": "pending-source",
        "source_uri": "/data/pending.mp4",
        "stream_index": 0,
        "span_id": "span-pending",
        "start_ns": 0,
        "end_ns": 1_000_000_000,
    }
    lance.write_dataset(
        pa.Table.from_pylist([clip_row, pending], schema=CLIP_SCHEMA),
        config.input.clips_lance_uri,
        data_storage_version="2.2",
    )
    with pytest.raises(ValueError, match="requires a non-null clip_id; finish video-transcode first"):
        run_config(config)
    rows = lance.dataset(config.input.clips_lance_uri).to_table(columns=["clip_score_blockiness"])
    assert rows["clip_score_blockiness"].null_count == 2


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_publication_and_noop_rerun(config_data: ScoreConfigData, clip_row: dict[str, Any]) -> None:
    """Publish the clip's scores, leave the failed transcode and the source row unscored, and skip all on rerun."""
    config = ResolvedClipScoresConfig.resolve_data(config_data("blockiness", "blockiness_dense"))
    uri = config.input.clips_lance_uri
    lance.write_dataset(
        pa.Table.from_pylist(
            [
                clip_row,
                {
                    "source_id": "source-ok",
                    "source_uri": clip_row["source_uri"],
                    "stream_index": 0,
                    "span_id": "span-error",
                    "start_ns": 1_000_000_000,
                    "end_ns": 2_000_000_000,
                    "transcode_contract_id": "transcode-v1",
                    "transcode_error_type": "no_frames",
                    "transcode_error_message": "fixture span has no frames",
                },
                {
                    "source_id": "source-rejected",
                    "source_uri": "/data/rejected.mp4",
                    "stream_index": 0,
                    "rejection_reason": "fixture-rejection",
                },
            ],
            schema=CLIP_SCHEMA,
        ),
        uri,
        data_storage_version="2.2",
    )
    first = run_config(config)
    published = lance.dataset(uri)
    rows = published.to_table().to_pylist()
    assert first["processed_rows"] == 1
    assert first["errors"] == 0
    assert [row["span_id"] for row in rows] == ["span-ok", "span-error", None]
    for name in ("clip_score_blockiness", "clip_score_blockiness_dense"):
        result = rows[0][name]
        assert set(result) == {"score", "status", "contract_id", "error_type"}
        assert result["status"] == "ok"
        assert result["error_type"] is None
        assert math.isfinite(result["score"])
        assert result["score"] > 0
        assert rows[1][name] is None
        assert rows[2][name] is None
    assert rows[0]["filter_results"] == clip_row["filter_results"]
    assert rows[0]["clip_score_blockiness"]["contract_id"] != rows[0]["clip_score_blockiness_dense"]["contract_id"]

    rerun = run_config(config)
    assert rerun["processed_rows"] == 0
    assert rerun["selected_fragments"] == 0
    assert lance.dataset(uri).version == published.version


@pytest.fixture
def scored_uri(config_data: ScoreConfigData, clip_row: dict[str, Any], ray_local: None) -> str:  # noqa: ARG001
    """Publish one standalone scorer result on an otherwise unscored span."""
    config = ResolvedClipScoresConfig.resolve_data(config_data("blockiness"))
    uri = config.input.clips_lance_uri
    lance.write_dataset(pa.Table.from_pylist([clip_row], schema=CLIP_SCHEMA), uri, data_storage_version="2.2")
    assert run_config(config)["processed_rows"] == 1
    return uri


@pytest.mark.integration
def test_new_scorer_runs_by_itself_without_rewriting_existing_results(
    config_data: ScoreConfigData, scored_uri: str
) -> None:
    """A disjoint field set enriches the same span, while an overlapping set is refused."""
    before = lance.dataset(scored_uri).to_table()["clip_score_blockiness"].to_pylist()
    with pytest.raises(ValueError, match="Output fields are registered as one set"):
        run_config(ResolvedClipScoresConfig.resolve_data(config_data("blockiness", "blockiness_dense")))
    summary = run_config(ResolvedClipScoresConfig.resolve_data(config_data("blockiness_dense", fps=3.0)))
    assert summary["processed_rows"] == 1
    after = lance.dataset(scored_uri).to_table()
    assert after["clip_score_blockiness"].to_pylist() == before
    assert after["clip_score_blockiness_dense"][0].as_py()["status"] == "ok"


@pytest.mark.integration
def test_changed_scorer_refuses_to_reuse_old_name(config_data: ScoreConfigData, scored_uri: str) -> None:
    """Changing sample settings cannot make a published score current or overwrite it."""
    before = lance.dataset(scored_uri)
    with pytest.raises(ValueError, match="stale scorer contract"):
        run_config(ResolvedClipScoresConfig.resolve_data(config_data("blockiness", fps=3.0)))
    assert lance.dataset(scored_uri).version == before.version
