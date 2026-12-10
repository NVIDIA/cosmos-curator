# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small canonical span tables and deterministic transcode results."""

from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment.inputs import EnrichmentInput, open_enrichment_input
from cosmos_curator.next.media.fetch import FetchMediaBytes
from cosmos_curator.next.recipes.video_cut.contracts import SPAN_SCHEMA, make_source_id, make_span_id
from cosmos_curator.next.recipes.video_transcode import pipeline
from cosmos_curator.next.recipes.video_transcode.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_transcode.config import ResolvedVideoTranscodeConfig
from cosmos_curator.next.recipes.video_transcode.contracts import (
    TranscodeErrorType,
    make_clip_id,
    make_transcode_error_result,
)
from tests.cosmos_curator.next.enrichment.conformance import RecipeUnderTest


@pytest.fixture
def config(tmp_path: Path) -> ResolvedVideoTranscodeConfig:
    """Use local media and one-span durability for recovery tests."""
    return ResolvedVideoTranscodeConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-transcode",
            "input": {"media_root": str(tmp_path / "media")},
            "execution": {
                "transcode_cpus": 1.0,
                "transcode_memory_gib": 0.5,
                "publication_memory_gib": 0.25,
                "source_partitions": 2,
                "rows_per_checkpoint": 1,
                "ffmpeg_batch_size": 2,
                "transcode_attempts": 1,
                "probe_attempts": 1,
                "storage_attempts": 1,
            },
        }
    )


@pytest.fixture
def source_path(tmp_path: Path) -> Path:
    """Provide immutable bytes; media unit tests replace FFmpeg at its boundary."""
    path = tmp_path / "media" / "source.mp4"
    path.parent.mkdir()
    path.write_bytes(b"source-video")
    return path


@pytest.fixture
def fetch_source(config: ResolvedVideoTranscodeConfig) -> FetchMediaBytes:
    """Use the recipe's fetch operator directly in processing tests."""
    return FetchMediaBytes(pipeline.source_media_fetch(config.execution))


@pytest.fixture
def span_rows(source_path: Path) -> list[dict[str, Any]]:
    """Put four spans of the same source across two physical fragments."""
    source_id = make_source_id(str(source_path))
    return [
        {
            "source_id": source_id,
            "source_uri": str(source_path),
            "stream_index": 0,
            "source_size_bytes": source_path.stat().st_size,
            "source_duration_ns": 4_000_000_000,
            "source_width": 64,
            "source_height": 64,
            "source_frame_rate": 10.0,
            "source_frame_count": 40,
            "source_video_codec": "h264",
            "span_id": make_span_id(source_id, index * 1_000_000_000, (index + 1) * 1_000_000_000),
            "start_ns": index * 1_000_000_000,
            "end_ns": (index + 1) * 1_000_000_000,
        }
        for index in range(4)
    ]


@pytest.fixture
def enrichment_input(config: ResolvedVideoTranscodeConfig, span_rows: list[dict[str, Any]]) -> EnrichmentInput:
    """Create canonical span fragments; transcode does not require cut receipts."""
    schema = SPAN_SCHEMA
    lance.write_dataset(
        pa.Table.from_pylist(span_rows, schema=schema),
        config.input.spans_lance_uri,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )
    return open_enrichment_input(resolve_bindings(config))


@pytest.fixture
def dataset(enrichment_input: EnrichmentInput) -> lance.LanceDataset:
    """Expose the pinned handle for tests of the lower-level Lance primitives."""
    return enrichment_input.dataset


@pytest.fixture
def result_schema(config: ResolvedVideoTranscodeConfig) -> pa.Schema:
    """Use the canonical clip result schema that the processing scope supplies."""
    return resolve_bindings(config).spec.result_schema


@pytest.fixture
def results(config: ResolvedVideoTranscodeConfig, dataset: lance.LanceDataset, result_schema: pa.Schema) -> pa.Table:
    """Build completed results with exact original span addresses."""
    rows = []
    for fragment in dataset.get_fragments():
        for offset, span_id in enumerate(fragment.to_table(columns=["span_id"])["span_id"].to_pylist()):
            clip_id = make_clip_id(span_id, config.transcode.contract_id)
            rows.append(
                {
                    "fragment_id": fragment.fragment_id,
                    "row_offset": offset,
                    "span_id": span_id,
                    "transcode_contract_id": config.transcode.contract_id,
                    "clip_id": clip_id,
                    "clip_uri": f"{config.input.media_root}/clips/{clip_id}.mp4",
                    "clip_size_bytes": 50,
                    "clip_duration_ns": 1_000_000_000,
                    "clip_width": 64,
                    "clip_height": 64,
                    "clip_frame_rate": 10.0,
                    "clip_frame_count": 10,
                    "clip_video_codec": "h264",
                }
            )
    return pa.Table.from_pylist(rows, schema=result_schema)


@pytest.fixture
def terminal_result(results: pa.Table) -> pa.Table:
    """Build one canonical no-frames terminal row with no clip metadata."""
    row = results.slice(0, 1).to_pylist()[0]
    terminal = make_transcode_error_result(
        row,
        contract_id=row["transcode_contract_id"],
        error_type=TranscodeErrorType.NO_FRAMES,
        error_message="Span contains no frame start",
    )
    return pa.Table.from_pylist([terminal], schema=results.schema)


def _retune(config: ResolvedVideoTranscodeConfig) -> ResolvedVideoTranscodeConfig:
    execution = config.execution.model_copy(
        update={"rows_per_checkpoint": 2, "transcode_memory_gib": 0.75, "media_concurrency": 1}
    )
    return config.model_copy(update={"execution": execution})


def _recontract(config: ResolvedVideoTranscodeConfig) -> ResolvedVideoTranscodeConfig:
    return config.model_copy(update={"transcode": config.transcode.model_copy(update={"video_bitrate": "8M"})})


# How the shared conformance suite and fresh-cluster scenario drive this recipe.
RECIPE = RecipeUnderTest(pipeline=pipeline, resolve_bindings=resolve_bindings, retune=_retune, recontract=_recontract)


@pytest.fixture
def recipe() -> RecipeUnderTest:
    """Drive the transcode pipeline with its own bindings and provenance."""
    return RECIPE
