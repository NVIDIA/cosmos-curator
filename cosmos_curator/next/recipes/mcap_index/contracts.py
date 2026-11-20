# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One canonical outcome per immutable MCAP source."""

from collections.abc import Iterator, Mapping
from typing import Any

import pyarrow as pa

from cosmos_curator.next.utils.identity import canonical_digest

INPUT_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("source_uri", pa.string(), nullable=False),
    ]
)
AXIS_SUMMARY = pa.struct(
    [
        pa.field("field", pa.string(), nullable=False),
        pa.field("clock", pa.string(), nullable=False),
        pa.field("min_ns", pa.int64()),
        pa.field("max_ns", pa.int64()),
    ]
)
CHANNEL_SUMMARY = pa.struct(
    [
        pa.field("channel_id", pa.uint16(), nullable=False),
        pa.field("topic", pa.string(), nullable=False),
        pa.field("schema_name", pa.string(), nullable=False),
        pa.field("message_count", pa.int64(), nullable=False),
        pa.field("time_axes", pa.list_(AXIS_SUMMARY), nullable=False),
    ]
)
RESULT_SCHEMA = pa.schema(
    [
        *INPUT_SCHEMA,
        pa.field("source_size_bytes", pa.int64()),
        pa.field("source_revision", pa.string()),
        pa.field("index_uri", pa.string()),
        pa.field("contract_id", pa.string(), nullable=False),
        pa.field("channels", pa.list_(CHANNEL_SUMMARY), nullable=False),
        pa.field("error_stage", pa.string()),
        pa.field("error_message", pa.string()),
    ]
)


def make_source_id(uri: str) -> str:
    """Identify immutable input by normalized URI."""
    return canonical_digest(uri)


def error_result(item: Mapping[str, Any], *, contract_id: str, stage: str, error: str) -> dict[str, Any]:
    """Retain a failed file's identity and bounded diagnostic as its complete outcome."""
    return {
        **item,
        "source_size_bytes": None,
        "source_revision": None,
        "index_uri": None,
        "contract_id": contract_id,
        "channels": [],
        "error_stage": stage,
        "error_message": error[:8192],
    }


def validate_results(table: pa.Table, *, contract_id: str) -> None:
    """Require a complete artifact reference or explicit terminal error for every file."""
    for row in table.to_pylist():
        if row["source_id"] != make_source_id(row["source_uri"]) or row["contract_id"] != contract_id:
            msg = "MCAP result identity or extraction contract does not match"
            raise ValueError(msg)
        if row["error_stage"] is not None:
            valid = (
                bool(row["error_stage"] and row["error_message"]) and row["index_uri"] is None and row["channels"] == []
            )
        else:
            valid = (
                row["error_message"] is None
                and bool(row["index_uri"])
                and row["source_size_bytes"] is not None
                and row["source_size_bytes"] > 0
                and bool(row["channels"])
            )
        if not valid:
            msg = "MCAP result must contain an artifact with channel summaries or a terminal error"
            raise ValueError(msg)
        _validate_channels(row["channels"])


def _validate_channels(channels: list[dict[str, Any]]) -> None:
    ids = [channel["channel_id"] for channel in channels]
    if ids != sorted(set(ids)):
        msg = "MCAP channel summaries must have unique, increasing IDs"
        raise ValueError(msg)
    for channel in channels:
        count = channel["message_count"]
        if count < 0 or not channel["time_axes"]:
            msg = "MCAP channel summary requires nonnegative message count and declared timelines"
            raise ValueError(msg)
        fields = []
        for axis in channel["time_axes"]:
            fields.append(axis["field"])
            low, high = axis["min_ns"], axis["max_ns"]
            valid_bounds = (
                (low is None and high is None) if count == 0 else (low is not None and high is not None and low <= high)
            )
            if not axis["field"] or not axis["clock"] or not valid_bounds:
                msg = "MCAP timeline summary requires a clock and bounds consistent with its message count"
                raise ValueError(msg)
        if fields != sorted(set(fields)):
            msg = "MCAP timeline summary fields must be unique and increasing"
            raise ValueError(msg)


def expand_results(table: pa.Table) -> Iterator[pa.Table]:
    """Publish every file outcome unchanged."""
    yield table
