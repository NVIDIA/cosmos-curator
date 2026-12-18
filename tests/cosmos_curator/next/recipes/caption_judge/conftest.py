# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures and append conformance bindings for Curator Next ``caption-judge``."""

from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.caption_judge import pipeline
from cosmos_curator.next.recipes.caption_judge.bindings import resolve_bindings
from cosmos_curator.next.recipes.caption_judge.config import ResolvedCaptionJudgeConfig
from cosmos_curator.next.recipes.caption_judge.contracts import (
    RESULT_SCHEMA,
    JudgmentOutcome,
    baseline_prompt_label_for_clip,
    build_judgment_row,
    build_pre_classified_row,
    judge_contract_digest,
)
from cosmos_curator.next.recipes.caption_judge.discovery import discover_items
from tests.cosmos_curator.next.append.conformance import RecipeUnderTest

CAPTION_META_TYPE = pa.struct(
    [
        pa.field("status", pa.string()),
        pa.field("model_id", pa.string()),
        pa.field("response_model_id", pa.string()),
        pa.field("error_type", pa.string()),
        pa.field("error_message", pa.large_string()),
    ]
)

CLIP_TABLE_SCHEMA = pa.schema(
    [
        pa.field("clip_id", pa.string()),
        pa.field("clip_uri", pa.large_string()),
        pa.field("clip_size_bytes", pa.int64()),
        pa.field("caption_baseline_v1", pa.large_string()),
        pa.field("caption_baseline_v1_metadata", CAPTION_META_TYPE),
        pa.field("caption_candidate_v1", pa.large_string()),
        pa.field("caption_candidate_v1_metadata", CAPTION_META_TYPE),
    ]
)


def make_caption_meta(
    *,
    status: str = "success",
    model_id: str = "example/model",
    response_model_id: str | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    """Build one caption metadata struct dict matching Curator Next video-caption."""
    return {
        "status": status,
        "model_id": model_id,
        "response_model_id": response_model_id,
        "error_type": error_type,
        "error_message": error_message,
    }


def write_sample_clip_table(root: Path) -> Path:
    """Write a local clip Lance table with two judge candidates, one unchanged clip, and one terminal error."""
    media_dir = root / "clips"
    media_dir.mkdir(parents=True, exist_ok=True)
    clip_paths: dict[str, tuple[str, int]] = {}
    for index in range(4):
        clip_id = f"clip-{index:02d}"
        payload = f"fake-mp4-bytes-{clip_id}".encode("ascii")
        path = media_dir / f"{clip_id}.mp4"
        path.write_bytes(payload)
        clip_paths[clip_id] = (str(path), len(payload))

    rows = [
        {
            "clip_id": "clip-00",
            "clip_uri": clip_paths["clip-00"][0],
            "clip_size_bytes": clip_paths["clip-00"][1],
            "caption_baseline_v1": "A red car drives down a quiet road.",
            "caption_baseline_v1_metadata": make_caption_meta(model_id="Qwen/Qwen3.8-27B-FP8"),
            "caption_candidate_v1": "A red sedan drives quickly down a sunlit suburban street.",
            "caption_candidate_v1_metadata": make_caption_meta(model_id="example/candidate-vlm"),
        },
        {
            "clip_id": "clip-01",
            "clip_uri": clip_paths["clip-01"][0],
            "clip_size_bytes": clip_paths["clip-01"][1],
            "caption_baseline_v1": "Two cyclists cross an intersection in light rain.",
            "caption_baseline_v1_metadata": make_caption_meta(model_id="Qwen/Qwen3.8-27B-FP8"),
            "caption_candidate_v1": "A pedestrian walks across a dry sidewalk.",
            "caption_candidate_v1_metadata": make_caption_meta(model_id="example/candidate-vlm"),
        },
        {
            "clip_id": "clip-02",
            "clip_uri": clip_paths["clip-02"][0],
            "clip_size_bytes": clip_paths["clip-02"][1],
            "caption_baseline_v1": "A robotic arm places a blue cup on a table.",
            "caption_baseline_v1_metadata": make_caption_meta(model_id="Qwen/Qwen3.8-27B-FP8"),
            "caption_candidate_v1": "A robotic arm places a blue cup on a table.",
            "caption_candidate_v1_metadata": make_caption_meta(model_id="example/candidate-vlm"),
        },
        {
            "clip_id": "clip-03",
            "clip_uri": clip_paths["clip-03"][0],
            "clip_size_bytes": clip_paths["clip-03"][1],
            "caption_baseline_v1": "A person opens a wooden door.",
            "caption_baseline_v1_metadata": make_caption_meta(model_id="Qwen/Qwen3.8-27B-FP8"),
            "caption_candidate_v1": None,
            "caption_candidate_v1_metadata": make_caption_meta(
                status="error",
                model_id="example/candidate-vlm",
                error_type="ContentFilterError",
                error_message="Blocked by safety filter",
            ),
        },
    ]
    table_path = root / "clips.lance"
    lance.write_dataset(pa.Table.from_pylist(rows, schema=CLIP_TABLE_SCHEMA), str(table_path))
    return table_path


def make_config(tmp_path: Path, *, clips_uri: Path) -> ResolvedCaptionJudgeConfig:
    """Resolve a small local caption-judge config suitable for unit and conformance tests."""
    return ResolvedCaptionJudgeConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "caption-judge",
            "input": {
                "baseline": {
                    "clips_lance_uri": str(clips_uri),
                    "caption_field": "caption_baseline_v1",
                },
                "candidate": {
                    "caption_field": "caption_candidate_v1",
                },
            },
            "judge": {
                "model": "example/judge-vlm",
            },
            "output": {
                "output_root": str(tmp_path / "judge_out"),
            },
            "execution": {
                "rows_per_checkpoint": 1,
                "rows_per_fragment": 2,
                "judge_concurrency": 1,
                "judge_batch_size": 2,
                "max_concurrent_requests": 2,
            },
        }
    )


def _retune(config: ResolvedCaptionJudgeConfig) -> ResolvedCaptionJudgeConfig:
    return ResolvedCaptionJudgeConfig.resolve_data(
        config.model_dump(mode="json"),
        overrides=[
            "execution.judge_batch_size=1",
            "execution.rows_per_checkpoint=2",
            "execution.max_concurrent_requests=1",
        ],
    )


def _recontract(config: ResolvedCaptionJudgeConfig) -> ResolvedCaptionJudgeConfig:
    return ResolvedCaptionJudgeConfig.resolve_data(
        config.model_dump(mode="json"),
        overrides=["judge.sampling.reasoning_effort=high"],
    )


def discover_all(config: ResolvedCaptionJudgeConfig) -> pa.Table:
    """Load all discovered clips in the same ID order used for a new append selection."""
    discovered = discover_items(config)
    return discovered.load(sorted(discovered.ids["clip_id"].to_pylist()))


RECIPE = RecipeUnderTest(
    pipeline=pipeline,
    resolve_bindings=resolve_bindings,
    discover=discover_all,
    retune=_retune,
    recontract=_recontract,
)


@pytest.fixture
def config(tmp_path: Path) -> ResolvedCaptionJudgeConfig:
    """Return a resolved config over a four-clip local Lance table."""
    clips_uri = write_sample_clip_table(tmp_path / "input")
    return make_config(tmp_path, clips_uri=clips_uri)


@pytest.fixture
def results(config: ResolvedCaptionJudgeConfig) -> pa.Table:
    """Build complete canonical judgment results covering judged, unchanged, and terminal error items."""
    digest = judge_contract_digest(config)
    items = discover_all(config).to_pylist()
    rows: list[dict[str, Any]] = []
    for item in items:
        if item["pre_judge_status"] != "judge_candidate":
            rows.append(build_pre_classified_row(item, config=config, digest=digest))
            continue
        clip_id = str(item["clip_id"])
        label = baseline_prompt_label_for_clip(clip_id, presentation_order=config.judge.presentation_order)
        winner = "candidate" if clip_id == "clip-00" else "baseline"
        rows.append(
            build_judgment_row(
                item,
                config=config,
                digest=digest,
                baseline_prompt_label=label,
                outcome=JudgmentOutcome(
                    status="judged",
                    winner=winner,
                    confidence=0.9,
                    reason=f"{winner} caption matches the clip better.",
                    baseline_errors=[] if winner == "baseline" else ["misses lighting detail"],
                    candidate_errors=[] if winner == "candidate" else ["hallucinates dry sidewalk"],
                    response_model_id="example/judge-vlm",
                    finish_reason="stop",
                    prompt_token_count=120,
                    generated_token_count=64,
                ),
            )
        )
    return pa.Table.from_pylist(rows, schema=RESULT_SCHEMA)


@pytest.fixture
def recipe() -> RecipeUnderTest:
    """Return the shared append conformance harness definition for caption-judge."""
    return RECIPE
