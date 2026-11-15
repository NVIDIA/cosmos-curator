# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Complete session outcomes and metadata-only catalog expansion."""

import json
from collections.abc import Iterator
from typing import Any

import lance
import pyarrow as pa

from cosmos_curator.core.utils.storage.storage_utils import get_lance_storage_options
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.discovery import CANDIDATE_SESSION_SCHEMA
from cosmos_curator.next.recipes.multimodal_split.identities import (
    make_episode_id,
    make_source_id,
    make_split_contract_digest,
)
from cosmos_curator.next.recipes.multimodal_split.publication import ASSEMBLY_RESULT_SCHEMA
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.next.utils.lance_fragment_recovery import sql_string_literal

_CONTEXT_FIELDS = [
    pa.field("source_id", pa.string(), nullable=False),
    pa.field("source_session_id", pa.large_string(), nullable=False),
    pa.field("source_session_location", pa.large_string(), nullable=False),
    pa.field("split_contract_digest", pa.string(), nullable=False),
]
_IDS = pa.large_list(pa.field("item", pa.string(), nullable=False))
ERROR_SCHEMA = pa.schema(
    [
        pa.field("error_id", pa.string(), nullable=False),
        *_CONTEXT_FIELDS,
        pa.field("episode_id", pa.string()),
        pa.field("clip_id", pa.string()),
        pa.field("sensor_key", pa.string()),
        pa.field("start_ns", pa.int64()),
        pa.field("exclusive_end_ns", pa.int64()),
        pa.field("stage", pa.string(), nullable=False),
        pa.field("category", pa.string(), nullable=False),
        pa.field("message", pa.large_string(), nullable=False),
    ]
)
CATALOG_BATCH_SIZE = 8_000
_COUNTERS = ("camera_clips_written", "camera_clip_bytes", "sensor_clips_written", "sensor_clip_bytes")
SESSION_RESULT_SCHEMA = pa.schema(
    [
        *_CONTEXT_FIELDS,
        pa.field("expected_episode_ids", _IDS, nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("outcome_digest", pa.string(), nullable=False),
        pa.field(
            "episodes", pa.large_list(pa.field("item", pa.struct(EPISODE_SCHEMA), nullable=False)), nullable=False
        ),
        pa.field("errors", pa.large_list(pa.field("item", pa.struct(ERROR_SCHEMA), nullable=False)), nullable=False),
        pa.field("episode_count", pa.int64(), nullable=False),
        pa.field("error_count", pa.int64(), nullable=False),
        pa.field("error_stage", pa.string()),
        *[pa.field(key, pa.int64(), nullable=False) for key in _COUNTERS],
    ]
)
SESSION_CONTROL_SCHEMA = pa.schema(
    [
        *_CONTEXT_FIELDS,
        pa.field("expected_episode_ids", _IDS, nullable=False),
        pa.field("failures_json", pa.large_string(), nullable=False),
    ]
)
SELECTION_SCHEMA = pa.schema([pa.field("source_id", pa.string(), nullable=False), *CANDIDATE_SESSION_SCHEMA])


def _validate_rows(batch: pa.RecordBatch) -> None:
    if any(batch.column(i).null_count for i, field in enumerate(batch.schema) if not field.nullable):
        msg = "Canonical outcome contains null required fields"
        raise ValueError(msg)


def _context(item: dict[str, Any], config: ResolvedMultimodalSplitConfig) -> dict[str, Any]:
    return {
        "source_id": make_source_id(item["session_uri"]),
        "source_session_id": item["source_session_id"],
        "source_session_location": item["session_uri"],
        "split_contract_digest": make_split_contract_digest(config),
    }


def _error_record(error: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    if error.get("terminal_policy") != "fail_clip":
        msg = "Unclassified failure cannot become a terminal data error"
        raise ValueError(msg)
    span = None if error["start_ns"] is None else Span(start_ns=error["start_ns"], end_ns=error["exclusive_end_ns"])
    row = {
        **context,
        "episode_id": None if span is None else make_episode_id(context["source_id"], span),
        "clip_id": error.get("clip_id"),
        "sensor_key": error.get("sensor_key"),
        "start_ns": error["start_ns"],
        "exclusive_end_ns": error["exclusive_end_ns"],
        "stage": error["stage"],
        "category": error["category"],
        "message": error["message"],
    }
    return {"error_id": canonical_digest(row), **row}


def session_control(
    item: dict[str, Any],
    plans: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    *,
    config: ResolvedMultimodalSplitConfig,
) -> dict[str, Any]:
    """Describe every planned interval, including refused spans and empty sessions."""
    context = _context(item, config)
    errors = [_error_record(error, context) for error in failures]
    ids = [plan["episode_id"] for plan in plans] + [
        error["episode_id"] for error in errors if error["episode_id"] is not None
    ]
    if len(set(ids)) != len(ids):
        msg = "Session planning emitted duplicate episode identities"
        raise ValueError(msg)
    return {**context, "expected_episode_ids": sorted(ids), "failures_json": json.dumps(failures)}


def control_outcome(control: dict[str, Any]) -> pa.Table:
    """Pass session expectations through splitting as metadata."""
    return pa.Table.from_pylist(
        [{"assembly_status": "session", **control, **dict.fromkeys(_COUNTERS, 0)}], schema=ASSEMBLY_RESULT_SCHEMA
    )


def _session_record(
    context: dict[str, Any], expected: list[str], episodes: list[dict[str, Any]], errors: list[dict[str, Any]]
) -> dict[str, Any]:
    if context["source_id"] != make_source_id(context["source_session_location"]):
        msg = "Session source identity is incompatible with its location"
        raise ValueError(msg)
    for row in [*episodes, *errors]:
        if any(row[key] != context[key] for key in context):
            msg = "Session contains incompatible outcomes"
            raise ValueError(msg)
    successes = [row["episode_id"] for row in episodes]
    failures = {row["episode_id"] for row in errors if row["episode_id"] is not None}
    error_ids = [row["error_id"] for row in errors]
    if len(set(successes)) != len(successes) or len(set(error_ids)) != len(error_ids):
        msg = "Session contains duplicate canonical outcomes"
        raise ValueError(msg)
    if len(set(expected)) != len(expected) or set(successes) & failures or set(successes) | failures != set(expected):
        msg = "Session episode coverage does not match its planning expectation"
        raise ValueError(msg)
    status = "complete" if expected else ("planning_error" if errors else "empty")
    if expected and any(row["episode_id"] is None for row in errors):
        msg = "Session planning errors cannot accompany planned episodes"
        raise ValueError(msg)
    return {
        **context,
        "expected_episode_ids": sorted(expected),
        "status": status,
        "outcome_digest": canonical_digest(
            {
                "episodes": sorted(episodes, key=lambda row: row["episode_id"]),
                "errors": sorted(errors, key=lambda row: row["error_id"]),
            }
        ),
    }


def assemble_session(batch: pa.Table) -> pa.Table:
    """Require one session expectation and exact terminal coverage before checkpointing."""
    rows = batch.to_pylist()
    controls = [row for row in rows if row["assembly_status"] == "session"]
    if len(controls) != 1:
        msg = "Session requires exactly one planning expectation; missing or duplicate control"
        raise ValueError(msg)
    control = controls[0]
    context = {field.name: control[field.name] for field in _CONTEXT_FIELDS}
    episodes = []
    errors = [_error_record(error, context) for error in json.loads(control["failures_json"])]
    observed = []
    for row in rows:
        if row["assembly_status"] == "session":
            continue
        if any(row[key] != context[key] for key in context):
            msg = "Session contains incompatible episode outcomes"
            raise ValueError(msg)
        observed.append(row["episode_id"])
        if row["assembly_status"] == "complete":
            episodes.append({field.name: row[field.name] for field in EPISODE_SCHEMA})
        elif row["assembly_status"] == "dropped" and json.loads(row["failures_json"] or "[]"):
            errors.extend(_error_record(error, context) for error in json.loads(row["failures_json"]))
        else:
            msg = "Session contains an unclassified episode outcome"
            raise ValueError(msg)
    if len(set(observed)) != len(observed):
        msg = "Session contains duplicate episode outcomes"
        raise ValueError(msg)
    episodes.sort(key=lambda row: row["episode_id"])
    errors.sort(key=lambda row: row["error_id"])
    record = _session_record(context, control["expected_episode_ids"], episodes, errors)
    result = pa.Table.from_pylist(
        [
            {
                **record,
                "episodes": episodes,
                "errors": errors,
                "episode_count": len(episodes),
                "error_count": len(errors),
                "error_stage": errors[0]["stage"] if errors else None,
                **{key: sum(row[key] for row in rows) for key in _COUNTERS},
            }
        ],
        schema=SESSION_RESULT_SCHEMA,
    )
    return validate_session_results(result)


def validate_session_results(table: pa.Table) -> pa.Table:
    """Validate staged session results independently of the driver or cluster that produced them."""
    if not table.schema.equals(SESSION_RESULT_SCHEMA, check_metadata=True):
        msg = "Session checkpoint schema is incompatible"
        raise ValueError(msg)
    for batch in table.to_batches():
        _validate_rows(batch)
    if len(set(table["source_id"].to_pylist())) != table.num_rows:
        msg = "Session checkpoint contains duplicate source identities"
        raise ValueError(msg)
    for row in table.to_pylist():
        context = {field.name: row[field.name] for field in _CONTEXT_FIELDS}
        for name, schema in (("episodes", EPISODE_SCHEMA), ("errors", ERROR_SCHEMA)):
            nested = pa.Table.from_pylist(row[name], schema=schema)
            for batch in nested.to_batches():
                _validate_rows(batch)
        canonical = _session_record(context, row["expected_episode_ids"], row["episodes"], row["errors"])
        canonical.update(
            episode_count=len(row["episodes"]),
            error_count=len(row["errors"]),
            error_stage=row["errors"][0]["stage"] if row["errors"] else None,
        )
        if any(row[key] != value for key, value in canonical.items()):
            msg = "Session checkpoint has incompatible completion metadata"
            raise ValueError(msg)
    return table


def validate_results(batch: pa.RecordBatch, *, split_contract_digest: str, table: str) -> None:
    """Reject incompatible parents and catalog selections without child rows."""
    validate_session_results(pa.Table.from_batches([batch]))
    for row in batch.to_pylist():
        if row["split_contract_digest"] != split_contract_digest:
            msg = "Session result is incompatible with the publication split contract"
            raise ValueError(msg)
        if table != "session_results" and not row[table]:
            msg = f"Selected session has no {table} to publish"
            raise ValueError(msg)


def expand_results(results: pa.Table, *, table: str) -> Iterator[pa.Table]:
    """Publish complete parents or their child records in bounded metadata batches."""
    if table == "session_results":
        yield results
        return
    schema = {"episodes": EPISODE_SCHEMA, "errors": ERROR_SCHEMA}[table]
    rows = []
    for parent in results.to_pylist():
        for row in parent[table]:
            rows.append(row)
            if len(rows) == CATALOG_BATCH_SIZE:
                yield pa.Table.from_pylist(rows, schema=schema)
                rows = []
    if rows:
        yield pa.Table.from_pylist(rows, schema=schema)


def read_session_results(items: pa.Table, *, uri: str, version: int, storage_profile: str) -> pa.Table:
    """Read selected immutable parents from one canonical snapshot; never read media."""
    dataset = lance.dataset(
        uri, version=version, storage_options=get_lance_storage_options(uri, profile_name=storage_profile)
    )
    ids = items["source_id"].to_pylist()
    results = dataset.to_table(
        columns=SESSION_RESULT_SCHEMA.names,
        filter="source_id IN (" + ",".join(sql_string_literal(value) for value in ids) + ")",
    )
    if results.num_rows != len(ids) or set(results["source_id"].to_pylist()) != set(ids):
        msg = "Canonical session results do not exactly cover catalog selection"
        raise ValueError(msg)
    return validate_session_results(results.cast(SESSION_RESULT_SCHEMA))


def table_uri(config: ResolvedMultimodalSplitConfig, name: str) -> str:
    """Return a canonical table's fixed location beneath the output root."""
    return config.output.episodes_lance_uri.removesuffix("episodes.lance") + f"{name}.lance"
