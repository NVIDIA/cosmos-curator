# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Video-cut's append contract: its bindings, terminal source outcomes, and span expansion.

Shared publication and recovery behavior is covered by ``test_conformance.py``.
"""

from typing import Any

import pyarrow as pa
import pytest

from cosmos_curator.next.append.contracts import canonical_results
from cosmos_curator.next.filters.contracts import FILTER_RESULTS_FIELD, FilterRejection, FilterResult
from cosmos_curator.next.media.ffmpeg import VideoMetadata
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.video_cut.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_cut.config import ResolvedVideoCutConfig
from cosmos_curator.next.recipes.video_cut.contracts import (
    SOURCE_SCHEMA,
    SPAN_SCHEMA,
    expand_sources,
    make_source_id,
    media_fields,
    rejected_result,
    source_result,
    validate_source_results,
)
from cosmos_curator.next.recipes.video_cut.fixed_stride import planned_source
from tests.cosmos_curator.next.recipes.video_cut.conftest import plan_outcome


@pytest.fixture
def gate_rejection(config: ResolvedVideoCutConfig) -> dict[str, Any]:
    """Build one cheap-gate rejection that stops before packet indexing."""
    source = plan_outcome("s3://test-bucket/long.mp4", config)
    return rejected_result(source, reason="min_duration")


def test_source_and_span_schemas_end_with_nullable_gate_and_filter_fields() -> None:
    """Persist the rejection reason and filter results as nullable trailing fields."""
    expected = [
        pa.field("rejection_reason", pa.string()),
        FILTER_RESULTS_FIELD,
    ]

    assert list(SOURCE_SCHEMA)[-3:] == [SOURCE_SCHEMA.field("error_message"), *expected]
    assert list(SPAN_SCHEMA)[-3:] == [SPAN_SCHEMA.field("error_message"), *expected]
    assert all(field.nullable for field in expected)


def test_source_result_contains_only_staged_fields() -> None:
    """A successful empty plan writes exactly the staged result fields."""
    metadata = VideoMetadata(
        duration_ns=1,
        width=64,
        height=48,
        frame_rate=30.0,
        frame_count=30,
        video_codec="h264",
    )
    source = {
        "source_id": make_source_id("s3://test-bucket/unindexed.mp4"),
        "source_uri": "s3://test-bucket/unindexed.mp4",
    } | media_fields(metadata, 50)

    assert source_result(source, ()).keys() == set(SOURCE_SCHEMA.names)


def test_span_row_carries_source_filter_results() -> None:
    """Carry a source's filter results onto its planned span."""
    source = {
        "source_id": make_source_id("s3://test-bucket/measured.mp4"),
        "source_uri": "s3://test-bucket/measured.mp4",
    } | media_fields(
        VideoMetadata(1, 64, 48, 30.0, 30, "h264"),
        50,
    )
    filter_results = FilterResult.to_column(
        (
            FilterResult(
                name="blockiness",
                kind="blockiness",
                passed=True,
                score=0.125,
            ),
        )
    )
    outcome = source_result(source | {"filter_results": filter_results}, (Span(0, 1),))

    (span_row,) = next(expand_sources(pa.Table.from_pylist([outcome], schema=SOURCE_SCHEMA))).to_pylist()

    assert span_row["filter_results"] == filter_results
    assert span_row["rejection_reason"] is None


def test_gate_rejected_result_validates(gate_rejection: dict[str, Any]) -> None:
    """A gate rejection is a probed, error-free terminal outcome without spans."""
    validate_source_results(pa.RecordBatch.from_pylist([gate_rejection], schema=SOURCE_SCHEMA))

    assert gate_rejection["spans"] == []
    assert gate_rejection["rejection_reason"] == "min_duration"
    assert gate_rejection["error_stage"] is None
    assert gate_rejection["source_duration_ns"] is not None


def test_rejection_cannot_carry_spans(gate_rejection: dict[str, Any], config: ResolvedVideoCutConfig) -> None:
    """A rejected source cannot also publish planned spans."""
    row = gate_rejection | {"spans": plan_outcome("s3://test-bucket/long.mp4", config)["spans"]}

    with pytest.raises(ValueError, match="probed outcome without spans or error"):
        validate_source_results(pa.RecordBatch.from_pylist([row], schema=SOURCE_SCHEMA))


def test_rejection_cannot_carry_an_error(gate_rejection: dict[str, Any]) -> None:
    """A rejected source cannot also publish a terminal error."""
    row = gate_rejection | {"error_stage": "source-read", "error_message": "missing"}

    with pytest.raises(ValueError, match="probed outcome without spans or error"):
        validate_source_results(pa.RecordBatch.from_pylist([row], schema=SOURCE_SCHEMA))


def test_rejection_requires_a_successful_probe(gate_rejection: dict[str, Any]) -> None:
    """A rejected source keeps the probed duration that made its gates decidable."""
    row = gate_rejection | {"source_duration_ns": None}

    with pytest.raises(ValueError, match="probed outcome without spans or error"):
        validate_source_results(pa.RecordBatch.from_pylist([row], schema=SOURCE_SCHEMA))


def test_rejection_reason_must_name_a_gate_or_filter(gate_rejection: dict[str, Any]) -> None:
    """Refuse unrecognized persisted reason strings."""
    row = gate_rejection | {"rejection_reason": "unknown"}

    with pytest.raises(ValueError, match="must name a gate or a filter"):
        validate_source_results(pa.RecordBatch.from_pylist([row], schema=SOURCE_SCHEMA))


def test_filter_rejection_requires_a_matching_failed_result(gate_rejection: dict[str, Any]) -> None:
    """A filter reason must name a false decision in the same row."""
    row = gate_rejection | {
        "rejection_reason": "filter:blockiness",
        "filter_results": FilterResult.to_column(
            (
                FilterResult(
                    name="blockiness",
                    kind="blockiness",
                    passed=True,
                    score=0.75,
                ),
            )
        ),
    }

    with pytest.raises(ValueError, match="names no failed filter result"):
        validate_source_results(pa.RecordBatch.from_pylist([row], schema=SOURCE_SCHEMA))


def test_failed_filter_rejected_result_validates(gate_rejection: dict[str, Any]) -> None:
    """Accept a filter reason backed by the row's own false decision."""
    rejection = FilterRejection("blockiness")
    row = gate_rejection | {
        "rejection_reason": str(rejection),
        "filter_results": FilterResult.to_column(
            (
                FilterResult(
                    name=rejection.name,
                    kind="blockiness",
                    passed=False,
                    score=0.25,
                ),
            )
        ),
    }

    validate_source_results(pa.RecordBatch.from_pylist([row], schema=SOURCE_SCHEMA))


def test_expansion_keeps_one_rejected_outcome_with_null_span_fields(
    gate_rejection: dict[str, Any],
) -> None:
    """Keep a rejection's measurements while withholding span identity."""
    sources = pa.Table.from_pylist([gate_rejection], schema=SOURCE_SCHEMA)

    (row,) = next(expand_sources(sources)).to_pylist()

    assert row["source_duration_ns"] == gate_rejection["source_duration_ns"]
    assert row["rejection_reason"] == "min_duration"
    assert row["error_stage"] is None
    assert (row["span_id"], row["start_ns"], row["end_ns"]) == (None, None, None)


def test_bindings_bind_spans_to_the_cutting_contract(config: ResolvedVideoCutConfig) -> None:
    """The cutting contract is the result contract, and source plans stage in their canonical schema."""
    spec = resolve_bindings(config).spec
    assert (spec.owner, spec.id_column) == ("video-cut", "source_id")
    assert spec.result_contract == config.cutting_contract
    assert spec.result_fields.equals(SOURCE_SCHEMA, check_metadata=True)
    assert spec.output_fields.equals(SPAN_SCHEMA)
    assert spec.error_column == "error_stage"


def test_gated_spans_are_bound_to_their_gates(config: ResolvedVideoCutConfig) -> None:
    """A gated table is bound to the gated cutting contract, so another gate value has another digest."""
    raw = config.model_dump(mode="json") | {"split": {"method": "transnetv2"}, "source_gates": {"min_duration_s": 2.0}}
    gated = ResolvedVideoCutConfig.resolve_data(raw)
    spec = resolve_bindings(gated).spec
    assert spec.result_contract == gated.cutting_contract
    assert spec.result_contract["source_gates"] == {"behavior_version": 2, "min_duration_ns": 2_000_000_000}
    changed = resolve_bindings(
        ResolvedVideoCutConfig.resolve_data(raw, overrides=["source_gates.min_duration_s=3.0"])
    ).spec
    assert changed.contract_digest != spec.contract_digest


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"stream_index": 1}, "first video stream"),
        ({"source_duration_ns": None}, "probed plans or described terminal errors"),
        ({"error_message": "bad"}, "probed plans or described terminal errors"),
        ({"error_stage": "source-probe"}, "probed plans or described terminal errors"),
        ({"error_stage": "source-probe", "error_message": "bad"}, "probed plans or described terminal errors"),
    ],
    ids=["stream", "unprobed-success", "message-without-stage", "stage-without-message", "error-with-spans"],
)
def test_only_terminal_outcomes_under_the_contract_publish(
    config: ResolvedVideoCutConfig, change: dict[str, Any], message: str
) -> None:
    """Checkpointed source plans must plan the first video stream and be terminal."""
    row = plan_outcome("s3://test-bucket/long.mp4", config) | change
    batch = pa.RecordBatch.from_pylist([row], schema=SOURCE_SCHEMA)
    with pytest.raises(ValueError, match=message):
        validate_source_results(batch)


def test_expansion_keeps_spans_with_their_sources_across_chunks(config: ResolvedVideoCutConfig) -> None:
    """Empty plans, errors, and chunk boundaries never shift a span to another source."""
    rows = [
        planned_source(
            {
                "source_id": make_source_id(f"s3://test-bucket/{index}.mp4"),
                "source_uri": f"s3://test-bucket/{index}.mp4",
            }
            | media_fields(VideoMetadata(duration, 64 + index, 48, 30.0, None, "h264"), 50),
            config.split,
        )
        for index, duration in enumerate([100, 5_000_000_000, 100, 3_000_000_000])
    ]
    rows[2] |= {"error_stage": "source-probe", "error_message": "bad media"}
    spec = resolve_bindings(config).spec
    outcomes = canonical_results(pa.Table.from_pylist(rows, schema=spec.result_fields), spec)
    expanded = list(expand_sources(outcomes, max_rows=2))
    assert [batch.num_rows for batch in expanded] == [2, 2, 2, 1]
    assert expanded[0]["error_stage"].to_pylist() == [None, "source-probe"]
    assert expanded[0]["span_id"].null_count == 2
    assert expanded[0]["error_message"].to_pylist() == [None, "bad media"]
    expected = [
        {field.name: span[field.name] if field.name in span else row.get(field.name) for field in SPAN_SCHEMA}
        for row in rows
        if row["error_stage"] is None
        for span in row["spans"]
    ]
    assert pa.concat_tables(expanded[1:]).equals(pa.Table.from_pylist(expected, schema=SPAN_SCHEMA))
