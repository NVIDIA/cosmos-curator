# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persisted contracts shared by source metadata gates and frame filters."""

import pyarrow as pa

from cosmos_curator.next.filters.contracts import (
    FILTER_RESULT_TYPE,
    FILTER_RESULTS_FIELD,
    FilterRejection,
    FilterResult,
    GateReason,
)


def test_filter_results_schema_keeps_only_the_source_level_summary() -> None:
    """Keep transient per-frame measurements out of the persisted contract."""
    assert [field.name for field in FILTER_RESULT_TYPE] == ["name", "kind", "passed", "score"]


def test_filter_results_round_trip_through_the_persisted_column() -> None:
    """Preserve source scores and decision nulls."""
    results = (
        FilterResult(
            name="blockiness",
            kind="blockiness",
            passed=True,
            score=0.125,
        ),
        FilterResult(
            name="motion",
            kind="motion",
            passed=None,
            score=None,
        ),
    )

    column = pa.array([FilterResult.to_column(results)], type=FILTER_RESULTS_FIELD.type)

    assert FilterResult.from_column(column[0].as_py()) == results


def test_filter_rejection_round_trips_its_persisted_reason() -> None:
    """Pin the queryable filter-rejection format against literals."""
    rejection = FilterRejection("human_presence")

    assert str(rejection) == "filter:human_presence"
    assert FilterRejection.parse("filter:human_presence") == rejection
    assert FilterRejection.parse("min_duration") is None
    assert repr(rejection) == "FilterRejection(name='human_presence')"


def test_gate_reasons_keep_their_persisted_names_and_evaluation_order() -> None:
    """Pin the public reason literals and first-failure evaluation order."""
    assert [str(reason) for reason in GateReason] == [
        "min_duration",
        "max_duration",
        "frame_rate",
        "min_resolution",
        "min_bit_rate",
    ]
