# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real camera/Ego preparation and fresh-cluster recovery with CPU generation."""

import json
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest
import ray

from cosmos_curator.core.utils import environment
from cosmos_curator.next.recipes.multimodal_caption import pipeline
from cosmos_curator.next.recipes.multimodal_caption.bindings import resolve_runtime
from cosmos_curator.next.recipes.multimodal_caption.config import ResolvedMultimodalCaptionConfig
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.recipes.video_caption import inference
from tests.cosmos_curator.next.enrichment.fresh_cluster import assert_fresh_cluster_resume
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver, start_local_cluster
from tests.cosmos_curator.next.recipes.multimodal_caption.conftest import camera, episode, sensor
from tests.cosmos_curator.next.recipes.multimodal_caption.index_fixtures import write_camera
from tests.cosmos_curator.next.recipes.multimodal_caption.test_conformance import RECIPE, coc_columns
from tests.cosmos_curator.next.recipes.multimodal_caption.test_ego_context import _mcap


def write_episodes(config: ResolvedMultimodalCaptionConfig) -> lance.LanceDataset:
    """Provide four eligible canonical episodes with indexed camera and Ego media."""
    root = Path(config.input.episodes_lance_uri).parent
    root.mkdir(parents=True, exist_ok=True)
    video = root / "camera.mp4"
    payload = write_camera(video)
    trajectory = _mcap(root, [(0, 0, 0.0), (500_000_000, 500_000_000, 2.0)])
    mcap = root / "ego.mcap"
    mcap.write_bytes(trajectory)
    cameras = [
        camera("front_wide", "a", location=str(video), size=len(payload), media_sha256=sha256(payload).hexdigest())
    ]
    sensors = [sensor(location=str(mcap), size=len(trajectory), media_sha256=sha256(trajectory).hexdigest())]
    table = pa.Table.from_pylist(
        [episode(i, camera_media=cameras, sensor_media=sensors) for i in range(4)], schema=EPISODE_SCHEMA
    )
    coc = coc_columns(table.num_rows)
    for field in coc.schema:
        table = table.append_column(field, coc[field.name])
    return lance.write_dataset(
        table,
        config.input.episodes_lance_uri,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )


def _log(root: str, step: str, episode_id: str) -> None:
    with (Path(root) / (step + ".jsonl")).open("a") as log:
        log.write(json.dumps(episode_id) + "\n")


def recording_fetch(batch: pa.Table, *, root: str, **kwargs: Any) -> pa.Table:  # noqa: ANN401
    """Record real media reads after checkpoint filtering and enforce IO scheduling."""
    assert ray.get_runtime_context().get_assigned_resources()[environment.CURATOR_IO_RESOURCE_NAME] == 1
    for episode_id in batch["episode_id"].to_pylist():
        _log(root, "downloads", episode_id)
    return _FETCH(batch, **kwargs)


def _generate(row: dict[str, Any], *, root: str, variant: str) -> dict[str, Any]:
    _log(root, "generation", row["episode_id"])
    assert row["download_error_type"] is None
    assert row["video_data_url"].startswith("data:video/mp4;base64,")
    if variant != "video_only":
        assert row["context_digest"]
        assert row["rendered_prompt"]
    return {
        **row,
        "caption_text": f"A vehicle moves ahead in {row['episode_id']}.",
        "prompt_token_count": 4,
        "generated_token_count": 8,
        "__inference_error__": "",
    }


class CpuCaptioner:
    """Stand in for model generation while preserving the actual prepared inputs."""

    def __init__(self, root: str, variant: str) -> None:
        """Bind durable logs to this isolated scenario."""
        self.root, self.variant = root, variant

    def __call__(self, dataset: ray.data.Dataset) -> ray.data.Dataset:
        """Record one generated response per fetched episode."""
        return dataset.map(partial(_generate, root=self.root, variant=self.variant))


_FETCH = inference.fetch_media_batch


def assert_resume(config_json: str) -> None:
    """Compare fresh-cluster recovery with a clean run through the actual recipe entry point."""
    config = ResolvedMultimodalCaptionConfig.model_validate_json(config_json)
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
    # Reuse identical source descriptors so context and materialization digests are directly comparable.
    clean_original = lance.write_dataset(
        base, clean_config.input.episodes_lance_uri, max_rows_per_file=2, data_storage_version="2.2"
    )

    def work_logs(*, directory: Path = root) -> dict[str, list[str]]:
        return {
            step: [json.loads(line) for line in (directory / (step + ".jsonl")).read_text().splitlines()]
            for step in ("downloads", "generation")
        }

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(inference, "fetch_media_batch", partial(recording_fetch, root=str(root)))
        monkeypatch.setattr(
            inference, "_build_llm_processor", lambda *_args, **_kwargs: CpuCaptioner(str(root), config.context.variant)
        )
        monkeypatch.setattr(pipeline, "validate_model_directory", lambda *_args, **_kwargs: root)
        summary = assert_fresh_cluster_resume(
            RECIPE,
            config,
            process=lambda scope, resolved: pipeline.caption_episodes(scope, config=resolved, runtime=runtime),
            work_logs=work_logs,
            num_cpus=4,
        )
        monkeypatch.setattr(inference, "fetch_media_batch", partial(recording_fetch, root=str(clean_root)))
        monkeypatch.setattr(
            inference,
            "_build_llm_processor",
            lambda *_args, **_kwargs: CpuCaptioner(str(clean_root), config.context.variant),
        )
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
    assert summary["terminal_counts"] == {"success": 4, "truncated": 0, "error": 0}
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
    assert len(set(recovered[runtime.caption_field_name].to_pylist())) == base.num_rows
    assert recovered.equals(clean, check_metadata=True)
    assert all(sorted(values) == episode_ids for values in work_logs(directory=clean_root).values())


@pytest.mark.integration
@pytest.mark.parametrize("variant", ["video_only", "ego_trajectory_absolute_poses_with_relative_motion"])
def test_checkpoint_resume_on_fresh_cluster(tmp_path: Path, variant: str) -> None:
    """Both actual input graphs recover durable work and match clean output on local CPU clusters."""
    context: dict[str, Any] = {"variant": variant, "camera_key": "front_wide"}
    if variant != "video_only":
        context["ego"] = {
            "sensor_key": "ego",
            "topic": "/ego",
            "frame": "world",
            "clock": "test_clock",
            "pose_convention": "rfu_body_local_enu_v1",
        }
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-caption",
            "input": {"episodes_lance_uri": str(tmp_path / "episodes.lance")},
            "context": context,
            "inference": {"prompt": {"mode": "default"}},
            "execution": {
                "rows_per_checkpoint": 1,
                "lance_read_batch_size": 1,
                "media_batch_size": 1,
                "inference_batch_size": 1,
                "inference_concurrency": 1,
                "publication_memory_gib": 0.25,
            },
        }
    )
    run_in_fresh_driver(
        "tests.cosmos_curator.next.recipes.multimodal_caption.test_recovery_integration:assert_resume",
        config.model_dump_json(),
    )
