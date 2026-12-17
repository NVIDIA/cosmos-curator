# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Separate CPU decoding survives real Ray transport, and scene plans resume on a fresh cluster."""

from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import attrs
import av
import lance
import numpy as np
import pyarrow as pa
import pytest
import ray
import torch
from ray.data.context import DataContext

from cosmos_curator.next.append.attempts import reconcile_and_select_attempt
from cosmos_curator.next.append.execution import checkpointed_processing
from cosmos_curator.next.filters.config import FilterBlockConfig, FrameFilterConfig
from cosmos_curator.next.filters.contracts import FilterResult
from cosmos_curator.next.filters.gates import SourceGatesConfig
from cosmos_curator.next.filters.stage import FrameFilterStage
from cosmos_curator.next.media import fetch
from cosmos_curator.next.media.ffmpeg import probe_video_path
from cosmos_curator.next.recipes.video_cut import pipeline, transnetv2
from cosmos_curator.next.recipes.video_cut.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_cut.config import (
    ExecutionConfig,
    ResolvedVideoCutConfig,
    TransNetV2Config,
)
from cosmos_curator.next.recipes.video_cut.discovery import discover_items
from tests.cosmos_curator.next.append.fresh_cluster import assert_fresh_cluster_resume, checkpoint_first_item
from tests.cosmos_curator.next.core.helpers import staged_results
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver
from tests.cosmos_curator.next.recipes.video_cut.conftest import RECIPE


class _CPUPlanner(transnetv2.TransNetV2Planner):
    """Exercise the production inference callable with deterministic CPU predictions."""

    def __init__(
        self,
        *,
        split: TransNetV2Config,
        execution: ExecutionConfig,
        block: FilterBlockConfig | None = None,
        keep_source_bytes: bool = False,
    ) -> None:
        def model(inputs: torch.Tensor) -> torch.Tensor:
            return torch.zeros((*inputs.shape[:2], 1))

        with (
            patch.object(transnetv2, "validate_weights"),
            patch("cosmos_curator.models.transnetv2.load_transnetv2_model", return_value=model),
        ):
            super().__init__(split=split, execution=execution, block=block, keep_source_bytes=keep_source_bytes)

    def __call__(self, batch: pa.Table) -> pa.Table:
        resources = ray.get_runtime_context().get_assigned_resources()
        assert resources["CPU"] == 0.25
        assert "curator_io" not in resources
        assert "media_bytes" not in batch.column_names
        with patch.object(transnetv2, "predict_transitions", partial(transnetv2.predict_transitions, device="cpu")):
            return super().__call__(batch)


class _CPUFilterStage(FrameFilterStage):
    """Run the production stage transform with a deterministic CPU plugin."""

    def __init__(self, *, filter_config: FrameFilterConfig, block: FilterBlockConfig, batch_size: int) -> None:
        plugin = Mock()
        plugin.evaluate.return_value = FilterResult(
            name=filter_config.name, kind=filter_config.kind, passed=True, score=1.0
        )
        with patch("cosmos_curator.next.filters.stage.build_filter", return_value=plugin):
            super().__init__(filter_config=filter_config, block=block, batch_size=batch_size)


def _scene_config(config: ResolvedVideoCutConfig, *, uris: list[str] | None = None) -> ResolvedVideoCutConfig:
    """Cut scenes with reservations that fit the small CPU test clusters."""
    raw = config.model_dump(mode="json")
    raw["split"] = {"method": "transnetv2", "decoder": "pyav", "min_duration_s": 0.01}
    if uris is not None:
        raw["input"]["uris"] = uris
    return ResolvedVideoCutConfig.resolve_data(
        raw,
        overrides=[
            "execution.transnetv2.cpus=1",
            "execution.transnetv2.memory_gib=0.25",
            "execution.transnetv2.inference_cpus=0.25",
            "execution.transnetv2.inference_memory_gib=0.25",
        ],
    )


def _without_gpus(config: ResolvedVideoCutConfig, **execution: object) -> ResolvedVideoCutConfig:
    """Drop the GPU reservation, which config validation rejects, so inference runs on CPU-only clusters."""
    transnetv2_execution = config.execution.transnetv2.model_copy(update={"gpus": 0})
    filter_execution = {
        name: settings.model_copy(update={"gpus": 0}) for name, settings in config.execution.source_filters.items()
    }
    updated = config.execution.model_copy(
        update={"transnetv2": transnetv2_execution, "source_filters": filter_execution, **execution}
    )
    return config.model_copy(update={"execution": updated})


@pytest.fixture
def short_video_path(tmp_path: Path) -> Path:
    """Encode a two-frame video, shorter than the shared fixture source."""
    path = tmp_path / "short-source.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(2):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), index * 30, dtype=np.uint8), format="rgb24")
            frame.pts = index
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


@pytest.mark.integration
def test_separate_decode_transport_and_terminal_errors(
    curator_io_cluster: None,
    config: ResolvedVideoCutConfig,
    video_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Downloads hold IO slots and decode tasks their own CPUs; terminal errors keep source recovery boundaries."""
    del curator_io_cluster
    missing = video_path.with_name("missing.mp4")
    invalid = video_path.with_name("invalid.mp4")
    invalid.write_bytes(b"invalid video")
    valid = [video_path.with_name(f"video-{i}.mp4") for i in range(4)]
    for path in valid:
        path.hardlink_to(video_path)
    uris = [str(path) for path in (missing, invalid, *valid)]
    # Only the model and its GPU reservation are replaced; production stage
    # assembly, decode, schemas, and sinks execute.
    config = _without_gpus(_scene_config(config, uris=uris))
    monkeypatch.setattr(transnetv2, "ray_data_gpu_runtime_env", lambda _: {})
    monkeypatch.setattr(transnetv2, "TransNetV2Planner", _CPUPlanner)
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    monkeypatch.setattr(DataContext.get_current(), "enable_progress_bars", False)

    class LocalDownloader(fetch.FetchMediaBytes):
        def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
            resources = ray.get_runtime_context().get_assigned_resources()
            assert resources["CPU"] == 0.25
            assert resources["curator_io"] == 1
            return super().__call__(row)

    decode = transnetv2.decode_sources

    def decode_on_cpu(
        batch: pa.Table,
        *,
        execution: ExecutionConfig,
        gates: SourceGatesConfig | None,
        block: FilterBlockConfig | None,
    ) -> pa.Table:
        resources = ray.get_runtime_context().get_assigned_resources()
        assert resources["CPU"] == 1
        assert resources.get("GPU", 0) == 0
        assert "curator_io" not in resources
        return decode(batch, execution=execution, gates=gates, block=block)

    monkeypatch.setattr(fetch, "FetchMediaBytes", LocalDownloader)
    monkeypatch.setattr(transnetv2, "decode_sources", decode_on_cpu)
    attempt = reconcile_and_select_attempt(resolve_bindings(config), lambda: discover_items(config))
    assert attempt.workspace is not None
    with checkpointed_processing(attempt) as processing:
        pipeline.cut_sources(processing, config)
    assert DataContext.get_current().checkpoint_config is None
    outcomes = staged_results(attempt.workspace.results)
    assert outcomes.schema.equals(resolve_bindings(config).spec.result_fields, check_metadata=True)
    rows = {row["source_uri"]: row for row in outcomes.to_pylist()}
    assert len(rows) == len(uris)
    assert rows[str(missing)]["error_stage"] == "source-read"
    assert rows[str(invalid)]["error_stage"] == "source-probe"
    assert sum(row["error_stage"] is None for row in rows.values()) == 4
    assert all(len(row["spans"]) == (row["error_stage"] is None) for row in rows.values())


@pytest.mark.integration
@pytest.mark.parametrize("keep_source_bytes", [False, True])
def test_object_filter_stage_survives_real_ray_collection(
    curator_io_cluster: None,
    config: ResolvedVideoCutConfig,
    video_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    keep_source_bytes: bool,
) -> None:
    """Prepared frames cross Ray, the shared stage records a result, and fan-in plans the source."""
    del curator_io_cluster
    uri = "s3://test-bucket/object-filter.mp4"
    raw = _scene_config(config, uris=[uri]).model_dump(mode="json")
    raw["source_gates"] = {"max_duration_s": 900.0}
    raw["source_filters"] = {
        "filters": [
            {
                "kind": "object_presence",
                "name": "people",
                "classes": ["person"],
                "sample_fps": 2.0,
                "min_score": 0.5,
                "min_ratio": 0.4,
            }
        ]
    }
    raw["execution"]["source_filters"] = {"people": {"memory_gib": 0.25}}
    filtered = _without_gpus(ResolvedVideoCutConfig.resolve_data(raw))
    payload = video_path.read_bytes()

    class LocalDownloader(fetch.FetchMediaBytes):
        def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
            return row | {"media_bytes": payload, "media_error": None}

    monkeypatch.setattr(fetch, "FetchMediaBytes", LocalDownloader)
    monkeypatch.setattr(transnetv2, "FrameFilterStage", _CPUFilterStage)
    monkeypatch.setattr(transnetv2, "TransNetV2Planner", _CPUPlanner)
    monkeypatch.setattr(transnetv2, "validate_weights", Mock())
    monkeypatch.setattr(transnetv2, "ray_data_gpu_runtime_env", lambda _: {})
    monkeypatch.setattr(transnetv2, "build_filter", Mock(return_value=Mock()))
    source = {"source_id": "source", "source_uri": uri}

    rows = transnetv2.plan(
        ray.data.from_items([source]), filtered, selected_sources=1, keep_source_bytes=keep_source_bytes
    ).take_all()

    assert len(rows) == 1
    assert rows[0]["rejection_reason"] is None
    assert rows[0]["filter_results"][0]["name"] == "people"
    assert rows[0]["filter_results"][0]["passed"] is True
    assert rows[0]["spans"]
    if keep_source_bytes:
        assert rows[0]["source_bytes"] == payload
    else:
        assert "source_bytes" not in rows[0]


def assert_transnetv2_resume(config_json: str, log_dir: str, phase: str) -> None:
    """Run the shared fresh-cluster scenario through the download, decode, and inference stages.

    ``rejected.mp4`` is shorter than the long sources and fails the minimum-duration gate.
    Every admitted source also records its score-only blockiness result.
    """
    config = _without_gpus(ResolvedVideoCutConfig.model_validate_json(config_json))
    logs = Path(log_dir)
    steps = ("download", "decode", "infer")

    def record(step: str, source_ids: list[str]) -> None:
        with (logs / f"{step}.txt").open("a") as log:
            log.writelines(f"{source_id}\n" for source_id in source_ids)

    class RecordingDownloader(fetch.FetchMediaBytes):
        def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
            record("download", [row["source_id"]])
            return super().__call__(row)

    decode = transnetv2.decode_sources

    def recording_decode(
        batch: pa.Table,
        *,
        execution: ExecutionConfig,
        gates: SourceGatesConfig | None,
        block: FilterBlockConfig | None,
    ) -> pa.Table:
        record("decode", batch["source_id"].to_pylist())
        return decode(batch, execution=execution, gates=gates, block=block)

    class RecordingPlanner(_CPUPlanner):
        def __call__(self, batch: pa.Table) -> pa.Table:
            record("infer", batch["source_id"].to_pylist())
            return super().__call__(batch)

    def work_logs() -> dict[str, list[str]]:
        return {
            step: (logs / f"{step}.txt").read_text().splitlines() if (logs / f"{step}.txt").exists() else []
            for step in steps
        }

    fetch.FetchMediaBytes = RecordingDownloader
    transnetv2.decode_sources = recording_decode
    transnetv2.TransNetV2Planner = RecordingPlanner
    transnetv2.validate_weights = lambda: Path("/config/models/unused.pth")
    transnetv2.ray_data_gpu_runtime_env = lambda _: {}
    # The shared retune revalidates, which would restore the GPU reservation.
    recipe = attrs.evolve(
        RECIPE, retune=partial(_without_gpus, rows_per_checkpoint=3, rows_per_fragment=5, media_concurrency=1)
    )
    if phase == "checkpoint":
        checkpoint_first_item(recipe, config, process=pipeline.cut_sources, num_cpus=4)
        return
    summary = assert_fresh_cluster_resume(recipe, config, process=pipeline.cut_sources, work_logs=work_logs, num_cpus=4)
    # Two spanned long sources, one gate-rejected outcome row, and one terminal error row.
    assert (summary["appended_rows"], summary["errors"]) == (4, 1)
    rows = lance.dataset(resolve_bindings(config).uri).to_table().to_pylist()
    if config.source_gates is not None:
        (rejected,) = [row for row in rows if row["source_uri"].endswith("rejected.mp4")]
        assert (rejected["rejection_reason"], rejected["span_id"], rejected["error_stage"]) == (
            "min_duration",
            None,
            None,
        )
        spanned = {row["source_uri"] for row in rows if row["span_id"] is not None}
        assert spanned == {uri for uri in config.input.uris or () if not uri.endswith(("rejected.mp4", "error.mp4"))}
    if config.source_filters is not None:
        assert all(row["filter_results"][0]["name"] == "blockiness" for row in rows if row["span_id"] is not None)


@pytest.mark.integration
def test_fresh_cluster_resumes_scene_checkpoints(
    config: ResolvedVideoCutConfig, video_path: Path, short_video_path: Path, tmp_path: Path
) -> None:
    """Each scene-cutting stage runs once per source across an interrupted run and a fresh cluster.

    A minimum-duration gate rejects ``rejected.mp4``, which publishes a rejected outcome row; the missing
    ``error.mp4`` publishes a terminal error row and the two long sources span.
    """
    uris = []
    for filename in ("long.mp4", "long-2.mp4", "rejected.mp4", "error.mp4"):
        path = tmp_path / filename
        if filename == "rejected.mp4":
            path.write_bytes(short_video_path.read_bytes())
        elif filename != "error.mp4":
            path.hardlink_to(video_path)
        uris.append(str(path))
    min_duration_s = (probe_video_path(video_path).duration_ns + probe_video_path(short_video_path).duration_ns) / 2e9
    scene = _scene_config(config, uris=uris).model_dump(mode="json")
    gated = ResolvedVideoCutConfig.resolve_data(
        scene
        | {
            "source_gates": {"min_duration_s": min_duration_s},
            "source_filters": {"filters": [{"kind": "blockiness", "name": "blockiness", "sample_fps": 25.0}]},
        }
    )
    for phase in ("checkpoint", "resume"):
        run_in_fresh_driver(
            "tests.cosmos_curator.next.recipes.video_cut.test_ray_transnetv2:assert_transnetv2_resume",
            gated.model_dump_json(),
            str(tmp_path),
            phase,
        )
