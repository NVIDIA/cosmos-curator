# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the checkpointed annotation plan on Ray, substituting only the vLLM transform."""

from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import lance
import pyarrow as pa
import pytest

from cosmos_curator.core.utils import environment
from cosmos_curator.next.enrichment.execution import ProcessingScope
from cosmos_curator.next.inference.vllm import VllmProcessorConfig
from cosmos_curator.next.recipes.video_task_annotate import inference
from cosmos_curator.next.recipes.video_task_annotate.config import ResolvedVideoTaskAnnotateConfig
from cosmos_curator.next.recipes.video_task_annotate.contracts import resolve_contract
from cosmos_curator.next.recipes.video_task_annotate.request import INFERENCE_ERROR_COLUMN
from tests.cosmos_curator.next.enrichment.fresh_cluster import assert_fresh_cluster_resume
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver
from tests.cosmos_curator.next.recipes.video_task_annotate.conftest import RECIPE, write_clips

pytestmark = pytest.mark.integration

_STAGED_SCHEMA = pa.schema(
    [
        ("clip_id", pa.string()),
        ("fragment_id", pa.int64()),
        ("row_offset", pa.int64()),
        ("error_type", pa.string()),
        ("error_message", pa.string()),
        (INFERENCE_ERROR_COLUMN, pa.string()),
        ("generated_text", pa.string()),
        ("num_input_tokens", pa.int64()),
        ("num_generated_tokens", pa.int64()),
    ]
)


def _build_transform(
    config: VllmProcessorConfig,
    *,
    preprocess: Callable[[dict[str, Any]], dict[str, Any]],
    postprocess: Callable[[dict[str, Any]], dict[str, Any]],
) -> Callable[[Any], Any]:
    events = Path(config.model) / "events"

    def generate(batch: pa.Table) -> pa.Table:
        rows = []
        for row in batch.to_pylist():
            clip_id = row["clip_id"]
            (events / uuid4().hex).write_text(clip_id)
            # Merge into the same dict Ray supplies. Only an empty marker runs generation and postprocess.
            row.update(preprocess(row))
            staged = row
            if row[INFERENCE_ERROR_COLUMN] == "":
                assert row["messages"][0]["content"][0]["video_url"]["url"].startswith("data:video/mp4;base64,")
                staged = postprocess(
                    row
                    | {
                        "generated_text": "[]" if clip_id == "clip-2" else '{"defect": "no"}',
                        "num_input_tokens": 12,
                        "num_generated_tokens": 4,
                    }
                )
            # Arrow projection would otherwise silently drop an extra key or fill a missing key.
            assert staged.keys() == set(_STAGED_SCHEMA.names)
            rows.append(staged)
        return pa.Table.from_pylist(rows, schema=_STAGED_SCHEMA)

    return lambda rows: rows.map_batches(generate, batch_format="pyarrow", batch_size=config.batch_size)


def assert_resume(config_json: str) -> None:
    """Resume the actual plan and verify its success, download failure, and parse failure rows."""
    config = ResolvedVideoTaskAnnotateConfig.model_validate_json(config_json)
    write_clips(config)
    root = Path(config.input.media_root)
    (root / "clips" / "clip-0.mp4").write_bytes(b"x")
    contract = resolve_contract(config)

    def process(scope: ProcessingScope, resolved: ResolvedVideoTaskAnnotateConfig) -> None:
        inference.annotate_clips(scope, config=resolved, contract=contract)

    with pytest.MonkeyPatch.context() as monkeypatch:
        # Point the model registry's workspace at fixture files; keep real model validation.
        monkeypatch.setattr(environment, "CONTAINER_PATHS_MODEL_WEIGHT_CACHE_DIR", root / "models")
        model_dir = contract.model.runtime_model_dir
        events = model_dir / "events"
        events.mkdir(parents=True)
        (model_dir / "config.json").write_text("{}")
        (model_dir / "model.safetensors").touch()
        monkeypatch.setattr(inference, "build_vllm_transform", _build_transform)

        summary = assert_fresh_cluster_resume(
            RECIPE,
            config,
            process=process,
            work_logs=lambda: {"requests": [path.read_text() for path in events.iterdir()]},
            num_cpus=6,
        )

    published = lance.dataset(config.input.clips_lance_uri)
    assert summary["clips_lance_version"] == published.version
    assert summary["errors"] == 2
    rows = published.to_table(columns=["clip_id", "defect_answers", "task_annotation_metadata"]).to_pylist()
    assert len({row["clip_id"] for row in rows}) == len(rows)
    assert {
        row["clip_id"]: (
            row["task_annotation_metadata"]["status"],
            row["task_annotation_metadata"]["error_type"],
            row["defect_answers"],
        )
        for row in rows
    } == {
        "clip-0": ("error", "MediaIntegrityError", None),
        "clip-1": ("success", None, {"defect": False}),
        "clip-2": ("error", "ResponseParseError", None),
        "clip-3": ("success", None, {"defect": False}),
    }


def test_checkpoint_resume_on_fresh_cluster(config: ResolvedVideoTaskAnnotateConfig) -> None:
    """Resume fixed clip tasks after checkpointing and publish both terminal error classes."""
    run_in_fresh_driver(
        "tests.cosmos_curator.next.recipes.video_task_annotate.test_ray_pipeline:assert_resume",
        config.model_dump_json(),
    )
