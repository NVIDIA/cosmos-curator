# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discover clip pairs from one or two Lance clip tables and classify them before invoking the judge."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import batched
from typing import Any

import lance
import pyarrow as pa

from cosmos_curator.core.utils.storage.storage_utils import get_lance_storage_options
from cosmos_curator.next.append.contracts import DeferredItems
from cosmos_curator.next.enrichment.contracts import OWNER_METADATA
from cosmos_curator.next.recipes.caption_judge.config import CaptionSideConfig, ResolvedCaptionJudgeConfig
from cosmos_curator.next.recipes.caption_judge.contracts import INPUT_SCHEMA, PreJudgeStatus
from cosmos_curator.next.recipes.video_transcode.contracts import (
    CLIP_SCHEMA,
    validate_clip_readiness,
    validate_clip_table,
)

_BATCH_SIZE = 2048
_CLIP_ID_COLUMN = "clip_id"
_CLIP_URI_COLUMN = "clip_uri"
_CLIP_SIZE_COLUMN = "clip_size_bytes"


@dataclass(frozen=True)
class _SideRecord:
    clip_uri: str | None
    clip_size_bytes: int | None
    caption: str | None
    caption_status: str | None
    caption_model_id: str | None
    caption_error_type: str | None
    caption_error_message: str | None


@dataclass(frozen=True)
class _ClipTable:
    """A pinned Lance version and its logical row positions. A duplicate ID has no unambiguous position."""

    dataset: lance.LanceDataset
    positions: dict[str, int | None]

    def is_duplicate(self, clip_id: str) -> bool:
        return clip_id in self.positions and self.positions[clip_id] is None

    def read(self, clip_ids: Sequence[str], columns: set[str]) -> dict[str, dict[str, Any]]:
        selected = {clip_id: pos for clip_id in clip_ids if (pos := self.positions.get(clip_id)) is not None}
        if not selected:
            return {}
        rows = self.dataset.take(list(selected.values()), columns=sorted(columns))
        records = {row[_CLIP_ID_COLUMN]: row for row in rows.to_pylist()}
        if records.keys() != selected.keys():
            msg = f"Lance row positions no longer match the selected clip IDs in {self.dataset.uri}"
            raise ValueError(msg)
        return records


@dataclass(frozen=True)
class _Side:
    table: _ClipTable
    caption: str
    metadata: str | None
    columns: set[str]

    def record(self, row: dict[str, Any] | None) -> _SideRecord | None:
        if row is None:
            return None
        meta = row[self.metadata] if self.metadata is not None else None
        status, model_id, error_type, error_message = _extract_caption_metadata(meta)
        return _SideRecord(
            clip_uri=row.get(_CLIP_URI_COLUMN),
            clip_size_bytes=row.get(_CLIP_SIZE_COLUMN),
            caption=row[self.caption],
            caption_status=status,
            caption_model_id=model_id,
            caption_error_type=error_type,
            caption_error_message=error_message,
        )


def discover_items(config: ResolvedCaptionJudgeConfig) -> DeferredItems:
    """Index clip IDs on pinned inputs and defer caption reads until append selects pending clips."""
    profile = config.execution.storage_profile
    baseline, candidate = config.input.baseline, config.input.candidate
    left = _open_clip_table(baseline.clips_lance_uri, storage_profile=profile)
    right = (
        left
        if baseline.clips_lance_uri == candidate.clips_lance_uri
        else _open_clip_table(candidate.clips_lance_uri, storage_profile=profile)
    )
    if left is not right:
        # A pending span on one side would permanently mark the other side's clip as unmatched.
        for table in (left, right):
            schema = table.dataset.schema
            owner = (schema.field(_CLIP_ID_COLUMN).metadata or {}).get(OWNER_METADATA)
            if owner == b"video-transcode" and set(CLIP_SCHEMA.names).issubset(schema.names):
                validate_clip_table(table.dataset, uri=table.dataset.uri)
                validate_clip_readiness(table.dataset, check_unique_ids=False)
    baseline_side = _bind_side(left, baseline, side_label="baseline", require_media_columns=False)
    candidate_side = _bind_side(right, candidate, side_label="candidate", require_media_columns=True)
    ids = left.positions.keys() if left is right else left.positions.keys() | right.positions.keys()
    return DeferredItems(
        ids=pa.table({"clip_id": list(ids)}, schema=pa.schema([INPUT_SCHEMA.field("clip_id")])),
        load=partial(_load_selected, baseline=baseline_side, candidate=candidate_side),
    )


def _open_clip_table(uri: str, *, storage_profile: str) -> _ClipTable:
    dataset = lance.dataset(uri, storage_options=get_lance_storage_options(uri, profile_name=storage_profile))
    schema = dataset.schema
    if _CLIP_ID_COLUMN not in schema.names:
        msg = f"Clip table {uri} is missing required column {_CLIP_ID_COLUMN!r}"
        raise ValueError(msg)
    clip_id_type = schema.field(_CLIP_ID_COLUMN).type
    if not (pa.types.is_string(clip_id_type) or pa.types.is_large_string(clip_id_type)):
        msg = f"Column {_CLIP_ID_COLUMN!r} must be a string column, got {clip_id_type}"
        raise TypeError(msg)

    positions: dict[str, int | None] = {}
    # take() indexes logical rows, so count even the null IDs that don't enter the comparison.
    offset = 0
    scanner = dataset.scanner(columns=[_CLIP_ID_COLUMN], batch_size=_BATCH_SIZE, scan_in_order=True)
    for batch in scanner.to_batches():
        for index, clip_id in enumerate(batch[_CLIP_ID_COLUMN].to_pylist(), start=offset):
            if clip_id is None:
                continue
            if clip_id == "":
                msg = f"Clip table {uri} has an empty clip_id at row index {index}"
                raise ValueError(msg)
            positions[clip_id] = None if clip_id in positions else index
        offset += batch.num_rows
    return _ClipTable(dataset, positions)


def _load_selected(clip_ids: Sequence[str], *, baseline: _Side, candidate: _Side) -> pa.Table:
    """Fetch each selected pair once, keeping Python caption data confined to one batch."""
    batches = []
    for ids in batched(clip_ids, _BATCH_SIZE, strict=False):
        if baseline.table is candidate.table:
            left = right = baseline.table.read(ids, baseline.columns | candidate.columns)
        else:
            left = baseline.table.read(ids, baseline.columns)
            right = candidate.table.read(ids, candidate.columns)
        rows = [
            _classify_pair(
                clip_id,
                baseline=baseline.record(left.get(clip_id)),
                candidate=candidate.record(right.get(clip_id)),
                baseline_duplicate=baseline.table.is_duplicate(clip_id),
                candidate_duplicate=candidate.table.is_duplicate(clip_id),
            )
            for clip_id in ids
        ]
        batches.append(pa.RecordBatch.from_pylist(rows, schema=INPUT_SCHEMA))
    return pa.Table.from_batches(batches, schema=INPUT_SCHEMA)


def _resolve_metadata_column(schema: pa.Schema, side: CaptionSideConfig, *, side_label: str) -> str | None:
    if side.metadata_field is not None:
        if side.metadata_field not in schema.names:
            msg = f"{side_label} clip table {side.clips_lance_uri} is missing metadata_field {side.metadata_field!r}"
            raise ValueError(msg)
        field = schema.field(side.metadata_field)
        if not pa.types.is_struct(field.type):
            msg = f"{side_label} metadata_field {side.metadata_field!r} must be a struct column, got {field.type}"
            raise TypeError(msg)
        return side.metadata_field
    default_name = f"{side.caption_field}_metadata"
    if default_name in schema.names and pa.types.is_struct(schema.field(default_name).type):
        return default_name
    return None


def _bind_side(
    table: _ClipTable,
    side: CaptionSideConfig,
    *,
    side_label: str,
    require_media_columns: bool,
) -> _Side:
    schema = table.dataset.schema
    if side.caption_field not in schema.names:
        msg = f"{side_label} clip table {side.clips_lance_uri} is missing caption_field {side.caption_field!r}"
        raise ValueError(msg)
    caption_type = schema.field(side.caption_field).type
    if not (pa.types.is_string(caption_type) or pa.types.is_large_string(caption_type)):
        msg = f"{side_label} caption_field {side.caption_field!r} must be a string column, got {caption_type}"
        raise TypeError(msg)
    has_clip_uri = _CLIP_URI_COLUMN in schema.names
    if require_media_columns and not has_clip_uri:
        msg = f"{side_label} clip table {side.clips_lance_uri} is missing required column {_CLIP_URI_COLUMN!r}"
        raise ValueError(msg)
    if has_clip_uri:
        uri_type = schema.field(_CLIP_URI_COLUMN).type
        if not (pa.types.is_string(uri_type) or pa.types.is_large_string(uri_type)):
            msg = f"{side_label} column {_CLIP_URI_COLUMN!r} must be a string column, got {uri_type}"
            raise TypeError(msg)
    has_clip_size = _CLIP_SIZE_COLUMN in schema.names
    if has_clip_size and not pa.types.is_integer(schema.field(_CLIP_SIZE_COLUMN).type):
        msg = f"{side_label} column {_CLIP_SIZE_COLUMN!r} must be an integer column"
        raise TypeError(msg)
    metadata_col = _resolve_metadata_column(schema, side, side_label=side_label)
    columns = {_CLIP_ID_COLUMN, side.caption_field}
    columns.update({_CLIP_URI_COLUMN, _CLIP_SIZE_COLUMN}.intersection(schema.names))
    if metadata_col is not None:
        columns.add(metadata_col)

    if (schema.field(side.caption_field).metadata or {}).get(OWNER_METADATA) == b"video-caption":
        _require_terminal_captions(table.dataset, side.caption_field, metadata_col, side_label=side_label)
    return _Side(table, side.caption_field, metadata_col, columns)


def _require_terminal_captions(
    dataset: lance.LanceDataset, caption: str, metadata: str | None, *, side_label: str
) -> None:
    # video-caption registers nullable fields before publication. Appending a missing-caption error would
    # permanently exclude those clips even once their upstream enrichment finishes.
    if metadata != f"{caption}_metadata":
        msg = f"{side_label} video-caption field {caption!r} requires its companion metadata column"
        raise ValueError(msg)
    quoted = metadata.replace("`", "``")
    pending = dataset.count_rows(filter=f"clip_id IS NOT NULL AND `{quoted}` IS NULL")
    if pending:
        msg = f"{pending} {side_label} clip(s) have no terminal {caption} caption. Finish video-caption first"
        raise ValueError(msg)


def _extract_caption_metadata(
    meta: object,
) -> tuple[str | None, str | None, str | None, str | None]:
    if not isinstance(meta, Mapping):
        return None, None, None, None
    status = _non_empty_str(meta.get("status"))
    # Prefer server-reported response_model_id when available, falling back to model_id.
    model_id = _non_empty_str(meta.get("response_model_id")) or _non_empty_str(meta.get("model_id"))
    error_type = _non_empty_str(meta.get("error_type"))
    error_message = _non_empty_str(meta.get("error_message"))
    return status, model_id, error_type, error_message


def _classify_pair(  # noqa: PLR0911 -- linear decision table over disjoint pre-judge states
    clip_id: str,
    *,
    baseline: _SideRecord | None,
    candidate: _SideRecord | None,
    baseline_duplicate: bool,
    candidate_duplicate: bool,
) -> dict[str, Any]:
    if baseline_duplicate or candidate_duplicate:
        sides = [name for name, dup in (("baseline", baseline_duplicate), ("candidate", candidate_duplicate)) if dup]
        return _make_item(
            clip_id,
            baseline=baseline,
            candidate=candidate,
            status="not_comparable",
            error_type="DuplicateClipIdError",
            reason=f"Duplicate clip_id in {' and '.join(sides)} clip table",
        )
    if baseline is None or candidate is None:
        missing = "baseline" if baseline is None else "candidate"
        return _make_item(
            clip_id,
            baseline=baseline,
            candidate=candidate,
            status="not_comparable",
            error_type="MissingClipError",
            reason=f"Clip is absent from {missing} clip table",
        )
    if _has_terminal_error(baseline) or _has_terminal_error(candidate):
        details: list[str] = []
        if _has_terminal_error(baseline):
            details.append(_format_side_error("baseline", baseline))
        if _has_terminal_error(candidate):
            details.append(_format_side_error("candidate", candidate))
        return _make_item(
            clip_id,
            baseline=baseline,
            candidate=candidate,
            status="terminal_error",
            error_type="InputCaptionError",
            reason="; ".join(details),
        )
    if _is_blank_caption(baseline.caption) or _is_blank_caption(candidate.caption):
        missing_sides = [
            name for name, rec in (("baseline", baseline), ("candidate", candidate)) if _is_blank_caption(rec.caption)
        ]
        return _make_item(
            clip_id,
            baseline=baseline,
            candidate=candidate,
            status="not_comparable",
            error_type="MissingCaptionError",
            reason=f"Missing or blank caption on {' and '.join(missing_sides)} side",
        )
    assert baseline.caption is not None
    assert candidate.caption is not None
    if baseline.caption == candidate.caption:
        return _make_item(
            clip_id,
            baseline=baseline,
            candidate=candidate,
            status="unchanged",
            error_type=None,
            reason=None,
        )
    if not candidate.clip_uri or not candidate.clip_uri.strip():
        return _make_item(
            clip_id,
            baseline=baseline,
            candidate=candidate,
            status="not_comparable",
            error_type="MissingClipUriError",
            reason="Candidate clip row is missing clip_uri",
        )
    if candidate.clip_size_bytes is not None and candidate.clip_size_bytes < 1:
        return _make_item(
            clip_id,
            baseline=baseline,
            candidate=candidate,
            status="not_comparable",
            error_type="InvalidClipSizeError",
            reason=f"Candidate clip row has non-positive clip_size_bytes={candidate.clip_size_bytes}",
        )
    return _make_item(
        clip_id,
        baseline=baseline,
        candidate=candidate,
        status="judge_candidate",
        error_type=None,
        reason=None,
    )


def _make_item(  # noqa: PLR0913 -- maps directly to INPUT_SCHEMA fields
    clip_id: str,
    *,
    baseline: _SideRecord | None,
    candidate: _SideRecord | None,
    status: PreJudgeStatus,
    error_type: str | None,
    reason: str | None,
) -> dict[str, Any]:
    clip_uri = candidate.clip_uri if candidate is not None else (baseline.clip_uri if baseline is not None else None)
    clip_size = (
        candidate.clip_size_bytes
        if candidate is not None
        else (baseline.clip_size_bytes if baseline is not None else None)
    )
    return {
        "clip_id": clip_id,
        "pre_judge_status": status,
        "pre_judge_error_type": error_type,
        "pre_judge_reason": reason,
        "clip_uri": clip_uri,
        "clip_size_bytes": clip_size,
        "baseline_caption": baseline.caption if baseline is not None else None,
        "candidate_caption": candidate.caption if candidate is not None else None,
        "baseline_caption_status": baseline.caption_status if baseline is not None else None,
        "candidate_caption_status": candidate.caption_status if candidate is not None else None,
        "baseline_caption_model_id": baseline.caption_model_id if baseline is not None else None,
        "candidate_caption_model_id": candidate.caption_model_id if candidate is not None else None,
    }


def _has_terminal_error(record: _SideRecord) -> bool:
    return record.caption_status == "error" or record.caption_error_type is not None


def _format_side_error(side_label: str, record: _SideRecord) -> str:
    err_type = record.caption_error_type or "CaptionError"
    if record.caption_error_message:
        return f"{side_label} caption error ({err_type}): {record.caption_error_message}"
    return f"{side_label} caption error ({err_type})"


def _is_blank_caption(caption: str | None) -> bool:
    return caption is None or not caption.strip()


def _non_empty_str(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None
