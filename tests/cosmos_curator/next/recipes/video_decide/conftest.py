# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small captioned clip tables and typed decision results, without a Ray runtime."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment import inputs
from cosmos_curator.next.enrichment.execution import selection_datasource
from cosmos_curator.next.recipes.video_caption.contracts import (
    build_terminal_result_row,
    caption_contract_digest,
    resolve_model_spec,
)
from cosmos_curator.next.recipes.video_cut.contracts import make_source_id, make_span_id
from cosmos_curator.next.recipes.video_decide import pipeline
from cosmos_curator.next.recipes.video_decide.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_decide.config import ResolvedVideoDecideConfig
from cosmos_curator.next.recipes.video_decide.contracts import DecisionContract, resolve_contract, terminal_row
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA, make_clip_id
from tests.cosmos_curator.next.enrichment.conformance import RecipeUnderTest
from tests.cosmos_curator.next.enrichment.helpers import attempt_all

QUESTIONS: dict[str, Any] = {
    "night": {"type": "noul", "instructions": "Is the scene at night or in darkness?"},
    "weather": {
        "type": "choice",
        "instructions": "What is the weather in the scene?",
        "criteria": {"clear": "Clear or sunny", "rain": "Rain", "cannot_tell": "Not stated"},
    },
    "motion": {"type": "score", "instructions": "How much motion?", "criteria": ["none", "low", "high"]},
}
# Four clips over two fragments. A null caption is a terminal caption error.
CAPTIONS: tuple[str | None, ...] = (
    "A car drives at night in the rain.",
    "A person cooks in a sunny kitchen.",
    None,
    "A robot arm stacks blocks on a table.",
)


@pytest.fixture
def config(tmp_path: Path) -> ResolvedVideoDecideConfig:
    """Use a local table and compact recovery groups."""
    return ResolvedVideoDecideConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-decide",
            "input": {"media_root": str(tmp_path / "media")},
            "decisions": {"name": "scene_v1", "questions": QUESTIONS},
            "execution": {
                "rows_per_checkpoint": 1,
                "lance_read_batch_size": 2,
                "inference_batch_size": 2,
                "publication_memory_gib": 0.25,
            },
        }
    )


@pytest.fixture
def contract(config: ResolvedVideoDecideConfig) -> DecisionContract:
    """Resolve the same contract the recipe uses."""
    return resolve_contract(config)


def captioned_clip_rows(config: ResolvedVideoDecideConfig, captions: Sequence[str | None]) -> list[dict[str, Any]]:
    """Return clip rows with terminal video-caption results; a null caption is a caption error."""
    spec = resolve_model_spec(config.input.caption_variant)
    digest = caption_contract_digest(spec)
    source_uri = str(Path(config.input.media_root) / "source.mp4")
    source_id = make_source_id(source_uri)
    rows = []
    for index, caption in enumerate(captions):
        start = index * 1_000_000_000
        span_id = make_span_id(source_id, start, start + 1_000_000_000)
        clip_id = make_clip_id(span_id, "transcode-contract")
        caption_value = build_terminal_result_row(
            {"fragment_id": 0, "row_offset": index, "clip_id": clip_id},
            spec=spec,
            digest=digest,
            caption=caption,
            status="success" if caption is not None else "error",
            prompt_token_count=None,
            generated_token_count=None,
            error_type=None if caption is not None else "ItemMediaError",
            error_message=None if caption is not None else "MP4: truncated",
        )
        rows.append(
            {
                "source_id": source_id,
                "source_uri": source_uri,
                "source_size_bytes": 100,
                "source_duration_ns": len(captions) * 1_000_000_000,
                "source_width": 64,
                "source_height": 48,
                "source_frame_rate": 8.0,
                "source_frame_count": len(captions) * 8,
                "source_video_codec": "h264",
                "stream_index": 0,
                "span_id": span_id,
                "start_ns": start,
                "end_ns": start + 1_000_000_000,
                "transcode_contract_id": "transcode-contract",
                "clip_id": clip_id,
                "clip_uri": f"{config.input.media_root}/clips/{clip_id}.mp4",
                "clip_size_bytes": 3,
                "clip_duration_ns": 1_000_000_000,
                "clip_width": 64,
                "clip_height": 48,
                "clip_frame_rate": 8.0,
                "clip_frame_count": 8,
                "clip_video_codec": "h264",
                spec.caption_field_name: caption_value[spec.caption_field_name],
                spec.metadata_field_name: caption_value[spec.metadata_field_name],
            }
        )
    return rows


def write_captioned_clips(
    config: ResolvedVideoDecideConfig, captions: Sequence[str | None] = CAPTIONS
) -> lance.LanceDataset:
    """Write captioned clip rows, two per fragment."""
    spec = resolve_model_spec(config.input.caption_variant)
    return lance.write_dataset(
        pa.Table.from_pylist(captioned_clip_rows(config, captions), schema=pa.schema([*CLIP_SCHEMA, *spec.fields])),
        config.input.clips_lance_uri,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )


def answers_for(caption: str) -> dict[str, Any]:
    """Return deterministic canonical answers that depend on the caption's words."""
    rain = 0.75 if "rain" in caption else 0.125
    clear = 0.75 if "sunny" in caption else 0.125
    weather = {"clear": clear, "rain": rain, "cannot_tell": 1.0 - clear - rain}
    return {
        "night": 0.875 if "night" in caption else 0.125,
        "weather": {"choice": max(weather, key=weather.__getitem__), "probabilities": weather},
        "motion": {"score": 1.0, "probabilities": [0.25, 0.5, 0.25]},
    }


def decided_row(row: dict[str, Any], contract: DecisionContract) -> dict[str, Any]:
    """Return the terminal row the recipe builds for one read clip row."""
    caption = row[contract.caption.caption_field_name]
    if caption is None:
        return terminal_row(
            row,
            contract=contract,
            answers=None,
            input_tokens=None,
            error_type="CaptionUnavailable",
            error_message="caption failed",
        )
    return terminal_row(
        row, contract=contract, answers=answers_for(caption), input_tokens=12, error_type=None, error_message=None
    )


@pytest.fixture
def enrichment_input(config: ResolvedVideoDecideConfig) -> inputs.EnrichmentInput:
    """Validate input and register decision columns exactly as a new invocation does."""
    write_captioned_clips(config)
    return inputs.open_enrichment_input(resolve_bindings(config))


@pytest.fixture
def dataset(enrichment_input: inputs.EnrichmentInput) -> lance.LanceDataset:
    """Expose the pinned handle for tests of the lower-level Lance primitives."""
    return enrichment_input.dataset


@pytest.fixture
def work_rows(enrichment_input: inputs.EnrichmentInput, contract: DecisionContract) -> list[dict[str, Any]]:
    """Read the pending selection with the real datasource, without starting Ray."""
    columns = [contract.caption.caption_field_name, contract.caption.metadata_field_name]
    datasource = selection_datasource(attempt_all(enrichment_input), columns=columns)
    return [row for task in datasource.get_read_tasks(2) for batch in task() for row in batch.to_pylist()]


@pytest.fixture
def results(
    enrichment_input: inputs.EnrichmentInput, work_rows: list[dict[str, Any]], contract: DecisionContract
) -> pa.Table:
    """Supply valid canonical output, including one clip whose caption failed."""
    return pa.Table.from_pylist(
        [decided_row(row, contract) for row in work_rows], schema=enrichment_input.bindings.spec.result_schema
    )


def _retune(config: ResolvedVideoDecideConfig) -> ResolvedVideoDecideConfig:
    execution = config.execution.model_copy(update={"inference_batch_size": 3, "rows_per_checkpoint": 7})
    return config.model_copy(update={"execution": execution})


def _recontract(config: ResolvedVideoDecideConfig) -> ResolvedVideoDecideConfig:
    reworded = ResolvedVideoDecideConfig.resolve_data(
        {
            **config.model_dump(mode="json"),
            "decisions": {
                "name": config.decisions.name,
                "questions": QUESTIONS | {"night": {"type": "noul", "instructions": "Is it dark?"}},
            },
        }
    )
    return config.model_copy(update={"decisions": reworded.decisions})


# How the shared conformance suite and fresh-cluster scenario drive this recipe.
RECIPE = RecipeUnderTest(pipeline=pipeline, resolve_bindings=resolve_bindings, retune=_retune, recontract=_recontract)


@pytest.fixture
def recipe() -> RecipeUnderTest:
    """Drive the decision pipeline with its question set's bindings; shared publication records provenance."""
    return RECIPE
