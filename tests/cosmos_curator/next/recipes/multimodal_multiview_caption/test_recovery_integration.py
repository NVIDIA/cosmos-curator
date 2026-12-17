# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real multi-view preparation and fresh-cluster recovery; Ego fixture data is unused."""

import asyncio
import json
from collections.abc import AsyncIterator
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest
import ray
from ray.llm._internal.batch.stages.base import StatefulStageUDF, wrap_postprocess, wrap_preprocess

from cosmos_curator.core.utils import environment
from cosmos_curator.next.recipes.multimodal_multiview_caption import pipeline
from cosmos_curator.next.recipes.multimodal_multiview_caption import processing as multi_view
from cosmos_curator.next.recipes.multimodal_multiview_caption.adapter import MultiViewAdapter
from cosmos_curator.next.recipes.multimodal_multiview_caption.bindings import resolve_runtime
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import (
    ResolvedMultiviewCaptionConfig,
)
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from tests.cosmos_curator.next.enrichment.fresh_cluster import assert_fresh_cluster_resume
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver, start_local_cluster
from tests.cosmos_curator.next.recipes.multimodal_caption.index_fixtures import write_camera
from tests.cosmos_curator.next.recipes.multimodal_caption.test_conformance import coc_columns
from tests.cosmos_curator.next.recipes.multimodal_caption.test_ego_context import _mcap
from tests.cosmos_curator.next.recipes.multimodal_multiview_caption.conftest import camera, episode, sensor
from tests.cosmos_curator.next.recipes.multimodal_multiview_caption.test_conformance import RECIPE


def write_episodes(config: ResolvedMultiviewCaptionConfig) -> lance.LanceDataset:
    """Provide four multi-view episodes with indexed camera media and unused Ego fixture data."""
    root = Path(config.input.episodes_lance_uri).parent
    root.mkdir(parents=True, exist_ok=True)
    trajectory = _mcap(root, [(0, 0, 0.0), (500000000, 500000000, 2.0)])
    mcap = root / "ego.mcap"
    mcap.write_bytes(trajectory)
    cameras = []
    for index, selected in enumerate(config.context.cameras):
        path = root / f"{selected.camera_key}.mp4"
        media = write_camera(path, value=index * 100)
        cameras.append(
            camera(
                selected.camera_key, "a", location=str(path), size=len(media), media_sha256=sha256(media).hexdigest()
            )
        )
    sensors = [sensor(location=str(mcap), size=len(trajectory), media_sha256=sha256(trajectory).hexdigest())]
    rows = [episode(i, camera_media=cameras, sensor_media=sensors) for i in range(4)]
    for index in (0, 2):
        rows[index]["camera_media"] = cameras[:1]
    table = pa.Table.from_pylist(rows, schema=EPISODE_SCHEMA)
    coc = coc_columns(table.num_rows)
    for field in coc.schema:
        table = table.append_column(field, coc[field.name])
    return lance.write_dataset(table, config.input.episodes_lance_uri, max_rows_per_file=2, data_storage_version="2.2")


def _log(root: str, step: str, episode_id: str) -> None:
    with (Path(root) / (step + ".jsonl")).open("a") as log:
        log.write(json.dumps(episode_id) + "\n")


_PREPARE_VIEWS = multi_view.prepare_batch


def recording_prepare_views(batch: pa.Table, *, root: str, **kwargs: Any) -> pa.Table:  # noqa: ANN401
    """Keep actual ordered preparation and IO placement, replacing only the model token counter."""
    assert ray.get_runtime_context().get_assigned_resources()[environment.CURATOR_IO_RESOURCE_NAME] == 1
    for episode_id in batch["episode_id"].to_pylist():
        _log(root, "downloads", episode_id)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MultiViewAdapter, "count_tokens", lambda *_args: 4)
        return _PREPARE_VIEWS(batch, **kwargs)


class CpuViewsGeneration(StatefulStageUDF):
    """Generate only rows admitted by the pinned stage wrapper."""

    def __init__(self, root: str) -> None:
        """Bind the scenario log and real pinned stage validation."""
        super().__init__("__data", ["messages", "sampling_params"])
        self.root = root

    async def udf(self, rows: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        """Check ordered media and return deterministic generation for admitted rows."""
        for row in rows:
            content = row["messages"][0]["content"]
            videos = [part["video_url"]["url"] for part in content if part["type"] == "video_url"]
            assert len(videos) == len(row["views"])
            assert len(set(videos)) == len(videos)
            assert row["mm_processor_kwargs"] == {"do_sample_frames": False, "do_resize": False}
            _log(self.root, "generation", row["episode_id"])
            yield {
                self.IDX_IN_BATCH_COLUMN: row[self.IDX_IN_BATCH_COLUMN],
                "generated_text": f"A vehicle moves ahead in {row['episode_id']}.",
                "num_input_tokens": 4,
                "num_generated_tokens": 8,
            }


def _generate_views_batch(batch: pa.Table, *, root: str) -> dict[str, Any]:
    for row in batch["__data"].to_pylist():
        _log(root, "terminal", row["episode_id"])

    async def generate() -> dict[str, Any]:
        (output,) = [item async for item in CpuViewsGeneration(root)(batch.to_pydict())]
        return output

    return asyncio.run(generate())


class CpuViewsCaptioner:
    """Replace generation while exercising the actual ordered request and result hooks."""

    def __init__(self, root: str, preprocess: Any, postprocess: Any) -> None:  # noqa: ANN401
        """Bind the real hooks supplied to the shared-transform seam."""
        self.root, self.preprocess, self.postprocess = (root, preprocess, postprocess)

    def __call__(self, dataset: ray.data.Dataset) -> ray.data.Dataset:
        """Record one response per fully prepared joint episode request."""
        return (
            dataset.map(wrap_preprocess(self.preprocess, "__data"))
            .map_batches(_generate_views_batch, batch_format="pyarrow", fn_kwargs={"root": self.root})
            .map(wrap_postprocess(self.postprocess, "__data", include_error_column=False))
        )


def _install_cpu_generation(
    monkeypatch: pytest.MonkeyPatch, root: Path, _config: ResolvedMultiviewCaptionConfig
) -> None:
    monkeypatch.setattr(multi_view, "prepare_batch", partial(recording_prepare_views, root=str(root)))
    monkeypatch.setattr(
        multi_view,
        "build_vllm_transform",
        lambda _config, *, preprocess, postprocess: CpuViewsCaptioner(str(root), preprocess, postprocess),
    )


def assert_resume(config_json: str) -> None:
    """Compare fresh-cluster recovery with a clean run through the actual recipe entry point."""
    config = ResolvedMultiviewCaptionConfig.model_validate_json(config_json)
    runtime = resolve_runtime(config)
    original = write_episodes(config)
    base = original.to_table()
    root = Path(config.input.episodes_lance_uri).parent
    clean_root = root / "clean"
    clean_root.mkdir()
    clean_config = config.model_copy(
        update={
            "input": config.input.model_copy(update={"episodes_lance_uri": str(clean_root / "episodes.lance")}),
            "output": config.output.model_copy(update={"staging_root_uri": str(clean_root / "stage")}),
        }
    )
    clean_original = lance.write_dataset(
        base, clean_config.input.episodes_lance_uri, max_rows_per_file=2, data_storage_version="2.2"
    )

    def work_logs(*, directory: Path = root) -> dict[str, list[str]]:
        return {
            step: [json.loads(line) for line in (directory / (step + ".jsonl")).read_text().splitlines()]
            for step in ("downloads", "terminal")
        }

    with pytest.MonkeyPatch.context() as monkeypatch:
        _install_cpu_generation(monkeypatch, root, config)
        monkeypatch.setattr(pipeline, "validate_model_directory", lambda *_args, **_kwargs: root)
        summary = assert_fresh_cluster_resume(
            RECIPE,
            config,
            process=lambda scope, resolved: pipeline.caption_episodes(scope, config=resolved, runtime=runtime),
            work_logs=work_logs,
            num_cpus=4,
        )
        _install_cpu_generation(monkeypatch, clean_root, clean_config)
        try:
            start_local_cluster(4)
            clean_summary = pipeline.run_config(clean_config)
        finally:
            ray.shutdown()
    latest = lance.dataset(config.input.episodes_lance_uri)
    assert latest.to_table(columns=base.schema.names).equals(base)
    for before, after in zip(original.get_fragments(), latest.get_fragments(), strict=True):
        files = before.metadata.to_json()["files"]
        assert after.metadata.to_json()["files"][: len(files)] == files
    error_count = 2
    assert summary["terminal_counts"] == {"success": 4 - error_count, "truncated": 0, "error": error_count}
    assert summary["episodes_lance_version"] == latest.version
    clean_latest = lance.dataset(clean_config.input.episodes_lance_uri)
    assert clean_latest.version == clean_original.version + 2
    assert clean_summary["selected_rows"] == clean_summary["processed_rows"] == base.num_rows
    assert clean_summary["terminal_counts"] == summary["terminal_counts"]
    assert clean_latest.to_table(columns=base.schema.names).equals(base, check_metadata=True)
    for before, after in zip(clean_original.get_fragments(), clean_latest.get_fragments(), strict=True):
        files = before.metadata.to_json()["files"]
        assert after.metadata.to_json()["files"][: len(files)] == files
    columns = ["episode_id", *runtime.fields.names]
    recovered = latest.to_table(columns=columns).sort_by("episode_id")
    clean = clean_latest.to_table(columns=columns).sort_by("episode_id")
    episode_ids = recovered["episode_id"].to_pylist()
    assert episode_ids == sorted(base["episode_id"].to_pylist())
    assert len(set(episode_ids)) == base.num_rows
    captions = recovered[runtime.caption_field_name].to_pylist()
    assert len({caption for caption in captions if caption is not None}) == base.num_rows - error_count
    assert recovered.equals(clean, check_metadata=True)
    assert all(sorted(values) == episode_ids for values in work_logs(directory=clean_root).values())
    for directory in (root, clean_root):
        generated = [json.loads(line) for line in (directory / "generation.jsonl").read_text().splitlines()]
        assert sorted(generated) == ["episode-1", "episode-3"]


@pytest.mark.integration
def test_checkpoint_resume_on_fresh_cluster(tmp_path: Path) -> None:
    """The multi-view graph recovers durable work and matches clean output on local CPU clusters."""
    context = {"variant": "video_only", "cameras": [{"camera_key": "front_wide"}, {"camera_key": "front_left"}]}
    config = ResolvedMultiviewCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-multiview-caption",
            "input": {"episodes_lance_uri": str(tmp_path / "episodes.lance")},
            "context": context,
            "inference": {"prompt": {"mode": "default"}},
            "execution": {
                "rows_per_checkpoint": 1,
                "lance_read_batch_size": 1,
                "media_batch_size": 1,
                "inference_batch_size": 1,
                "inference_concurrency": 1,
                "max_concurrent_batches": 1,
                "publication_memory_gib": 0.25,
            },
        }
    )
    run_in_fresh_driver(
        "tests.cosmos_curator.next.recipes.multimodal_multiview_caption.test_recovery_integration:assert_resume",
        config.model_dump_json(),
    )
