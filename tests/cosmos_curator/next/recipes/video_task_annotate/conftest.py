# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical local clip tables and staged annotation results for recovery checks.

Build canonical clip rows for annotation tests.
"""

from pathlib import Path

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment import inputs
from cosmos_curator.next.enrichment.execution import selection_datasource
from cosmos_curator.next.recipes.video_task_annotate import pipeline
from cosmos_curator.next.recipes.video_task_annotate.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_task_annotate.config import ResolvedVideoTaskAnnotateConfig
from cosmos_curator.next.recipes.video_task_annotate.contracts import resolve_contract
from cosmos_curator.next.recipes.video_task_annotate.request import build_request, read_generation, terminal_batch
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA
from tests.cosmos_curator.next.enrichment.conformance import RecipeUnderTest
from tests.cosmos_curator.next.enrichment.helpers import attempt_all


def clip_row(index: int) -> dict[str, object]:
    """Return one successful video-transcode row."""
    return {
        "span_id": f"span-{index}",
        "stream_index": 0,
        "transcode_contract_id": "transcode-contract",
        "source_id": f"source-{index}",
        "source_uri": f"s3://input/source-{index}.mp4",
        "source_size_bytes": 1_000 + index,
        "source_duration_ns": 10_000_000_000,
        "source_width": 1_920,
        "source_height": 1_080,
        "source_frame_rate": 30.0,
        "source_frame_count": 300,
        "source_video_codec": "h264",
        "start_ns": 0,
        "end_ns": 10_000_000_000,
        "clip_id": f"clip-{index}",
        "clip_uri": f"s3://output/clips/clip-{index}.mp4",
        "clip_size_bytes": 500 + index,
        "clip_duration_ns": 10_000_000_000,
        "clip_width": 1_920,
        "clip_height": 1_080,
        "clip_frame_rate": 30.0,
        "clip_frame_count": 300,
        "clip_video_codec": "h264",
    }


@pytest.fixture
def config(tmp_path: Path) -> ResolvedVideoTaskAnnotateConfig:
    """Use local storage and small tasks for the shared recovery scenarios."""
    return ResolvedVideoTaskAnnotateConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-task-annotate",
            "input": {"media_root": str(tmp_path / "media")},
            "questions": [{"id": "defect", "answer_key": "defect", "text": "Is the clip defective?"}],
            "execution": {
                "rows_per_checkpoint": 2,
                "rows_per_media_task": 2,
                "lance_read_batch_size": 1,
                "inference_batch_size": 2,
                "media_attempts": 1,
                "publication_memory_gib": 0.25,
            },
        }
    )


def write_clips(config: ResolvedVideoTaskAnnotateConfig) -> lance.LanceDataset:
    """Write four transcode clips across two fragments with local media."""
    directory = Path(config.input.media_root) / "clips"
    directory.mkdir(parents=True)
    rows = []
    for index in range(4):
        path = directory / f"clip-{index}.mp4"
        payload = b"clip"
        path.write_bytes(payload)
        rows.append(clip_row(index) | {"clip_uri": str(path), "clip_size_bytes": len(payload)})
    return lance.write_dataset(
        pa.Table.from_pylist(rows, schema=CLIP_SCHEMA),
        config.input.clips_lance_uri,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )


@pytest.fixture
def enrichment_input(config: ResolvedVideoTaskAnnotateConfig) -> inputs.EnrichmentInput:
    """Validate the clip input and register the annotation fields."""
    write_clips(config)
    return inputs.open_enrichment_input(resolve_bindings(config))


@pytest.fixture
def dataset(enrichment_input: inputs.EnrichmentInput) -> lance.LanceDataset:
    """Expose the registered table for conformance checks."""
    return enrichment_input.dataset


@pytest.fixture
def results(
    enrichment_input: inputs.EnrichmentInput,
    config: ResolvedVideoTaskAnnotateConfig,
    capfd: pytest.CaptureFixture[str],
) -> pa.Table:
    """Build results in the writer's schema using the actual annotation hooks, including one download failure."""
    contract = resolve_contract(config)
    datasource = selection_datasource(attempt_all(enrichment_input), columns=[])
    rows = [row for task in datasource.get_read_tasks(2) for batch in task() for row in batch.to_pylist()]
    # The disjoint-writer scenario rebuilds the first fragment, so its failure sits there beside a success.
    first_fragment = enrichment_input.dataset.get_fragments()[0].fragment_id
    failed = next(row for row in rows if row["fragment_id"] == first_fragment)
    staged = [
        read_generation(
            build_request(row | {"media_bytes": b"clip", "media_error": None}, contract=contract)
            | {
                "generated_text": '{"tasks": "placing_parts", "defect": "no"}',
                "num_input_tokens": 8,
                "num_generated_tokens": 3,
            }
        )
        for row in rows
        if row is not failed
    ]
    # A download failure bypasses the engine and its postprocess, so its staged row goes straight to terminal_batch.
    failure = failed | {
        "media_bytes": None,
        "media_error": {"type": "MediaObjectError", "message": "missing", "code": None},
    }
    staged.append(build_request(failure, contract=contract))
    # Unread capfd output goes back to stderr at teardown; reading it keeps the download warning out of pytest -s.
    capfd.readouterr()
    return terminal_batch(
        pa.Table.from_pylist(staged),
        contract=contract,
        result_schema=enrichment_input.bindings.spec.result_schema,
    )


def _retune(config: ResolvedVideoTaskAnnotateConfig) -> ResolvedVideoTaskAnnotateConfig:
    return config.model_copy(update={"execution": config.execution.model_copy(update={"inference_batch_size": 3})})


def _recontract(config: ResolvedVideoTaskAnnotateConfig) -> ResolvedVideoTaskAnnotateConfig:
    return config.model_copy(update={"generation": config.generation.model_copy(update={"max_output_tokens": 128})})


RECIPE = RecipeUnderTest(pipeline=pipeline, resolve_bindings=resolve_bindings, retune=_retune, recontract=_recontract)


@pytest.fixture
def recipe() -> RecipeUnderTest:
    """Supply annotation's bindings and run entry point to the shared suite."""
    return RECIPE
