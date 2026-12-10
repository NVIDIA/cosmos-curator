# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Span-addressed result rows and the canonical transcoded clip schema."""

import enum
import math
from typing import Any, Final

import lance
import pyarrow as pa

from cosmos_curator.next.core.lance_datasource import ROW_ADDRESS_FIELDS
from cosmos_curator.next.enrichment.contracts import owned_fields
from cosmos_curator.next.recipes.video_cut.contracts import SPAN_FIELDS, SPAN_SCHEMA
from cosmos_curator.next.utils.identity import canonical_digest


# The builder annotation and the validator's membership test both use this enum, so add a new terminal type here only.
class TranscodeErrorType(enum.StrEnum):
    """Name a terminal transcode error."""

    # The staged source has a permanent media failure, so none of its spans can be encoded.
    INVALID_SOURCE = "invalid_source"
    # The span's half-open interval contains no display-frame start.
    NO_FRAMES = "no_frames"
    # Integer retiming mode: a positive source frame rate rounds to zero or outside its displayed frames' rate range.
    UNSUPPORTED_FRAME_RATE = "unsupported_frame_rate"


# Enrichment fields remain nullable at the schema level, as required by
# video-cut's producer validation. A terminal result has exactly one of two
# forms: a contract ID and complete clip values with null error fields, or a
# contract ID, a supported TranscodeErrorType, and a nonempty message with null clip values.
_CLIP_VALUE_FIELDS: Final = (
    pa.field("clip_id", pa.string(), nullable=False),
    pa.field("clip_uri", pa.large_string(), nullable=False),
    pa.field("clip_size_bytes", pa.int64(), nullable=False),
    pa.field("clip_duration_ns", pa.int64(), nullable=False),
    pa.field("clip_width", pa.int32(), nullable=False),
    pa.field("clip_height", pa.int32(), nullable=False),
    pa.field("clip_frame_rate", pa.float64(), nullable=False),
    pa.field("clip_frame_count", pa.int64()),
    pa.field("clip_video_codec", pa.string(), nullable=False),
)
_CLIP_VALUE_NAMES: Final = tuple(field.name for field in _CLIP_VALUE_FIELDS)
CLIP_FIELDS = owned_fields(
    pa.schema(
        [
            pa.field("transcode_contract_id", pa.string(), nullable=False),
            *_CLIP_VALUE_FIELDS,
            # The transcode_ prefix keeps these outputs disjoint from video-cut's
            # input error_stage and error_message fields, as enrichment requires.
            pa.field("transcode_error_type", pa.string()),
            pa.field("transcode_error_message", pa.string()),
        ]
    ),
    owner="video-transcode",
    field_set="clip",
)
CLIP_SCHEMA = pa.schema([*SPAN_SCHEMA, *CLIP_FIELDS])


def make_transcode_error_result(
    row: dict[str, Any],
    *,
    contract_id: str,
    error_type: TranscodeErrorType,
    error_message: str,
) -> dict[str, Any]:
    """Build a terminal error from the row's span ID and address, with all clip values null."""
    return {
        "fragment_id": row["fragment_id"],
        "row_offset": row["row_offset"],
        "span_id": row["span_id"],
        "transcode_contract_id": contract_id,
        **dict.fromkeys(_CLIP_VALUE_NAMES),
        "transcode_error_type": error_type,
        "transcode_error_message": error_message,
    }


# Span columns processing reads besides span_id and row addresses.
READ_COLUMNS: Final = (
    "source_id",
    "source_uri",
    "source_size_bytes",
    "source_frame_rate",
    "stream_index",
    "start_ns",
    "end_ns",
)
SPAN_WORK_SCHEMA = pa.schema([*SPAN_FIELDS, *ROW_ADDRESS_FIELDS])
SOURCE_WORK_SCHEMA = pa.schema(
    [
        SPAN_SCHEMA.field("source_id"),
        SPAN_SCHEMA.field("source_uri"),
        SPAN_SCHEMA.field("source_size_bytes"),
        SPAN_SCHEMA.field("source_frame_rate"),
        pa.field("spans", pa.large_list(pa.struct(SPAN_WORK_SCHEMA)), nullable=False),
    ]
)


def make_clip_id(span_id: str, contract_id: str) -> str:
    """Identify one encoded rendition independently of batching and placement."""
    return canonical_digest({"span_id": span_id, "transcode_contract_id": contract_id})


def validate_clip_table(dataset: lance.LanceDataset, *, uri: str) -> None:
    """Require the canonical clip schema; consumers validate readiness from current values."""
    for field in CLIP_SCHEMA:
        if field.name not in dataset.schema.names or not dataset.schema.field(field.name).equals(
            field, check_metadata=True
        ):
            msg = f"Lance table {uri} does not have the video-transcode schema: {field.name}"
            raise ValueError(msg)


def validate_clip_readiness(dataset: lance.LanceDataset, *, check_unique_ids: bool = True) -> None:
    """Require usable clips or valid terminal transcode errors for every real span in one aggregate query.

    A span without an error type needs a unique non-null clip ID, a non-null
    URI, and a positive byte size. A span with an error type needs a null clip
    ID and a nonempty error message. ``_validate_result`` enforces the full
    result shape on the write path.

    Source outcomes with null span IDs need no clips; an empty table is ready.
    Pending spans and malformed terminal error rows fail. The caller validates
    the schema first. Disable the distinct-ID aggregate only when the caller
    already checks uniqueness, as shared enrichment does.
    """
    id_expr = "CASE WHEN transcode_error_type IS NULL THEN clip_id END"
    id_count = f"COUNT(DISTINCT {id_expr})" if check_unique_ids else f"COUNT({id_expr})"
    # A non-null error type is enough to classify the row, even if the producer added a new type.
    query = (
        "SELECT COUNT(CASE WHEN transcode_error_type IS NULL THEN 1 END) AS n, "  # noqa: S608 -- fixed SQL expressions
        f"{id_count} AS ids, "
        "COUNT(CASE WHEN transcode_error_type IS NULL THEN clip_uri END) AS uris, "
        "COUNT(CASE WHEN transcode_error_type IS NULL THEN clip_size_bytes END) AS sizes, "
        "MIN(CASE WHEN transcode_error_type IS NULL THEN clip_size_bytes END) AS smallest, "
        "COUNT(CASE WHEN transcode_error_type IS NOT NULL AND "
        "(clip_id IS NOT NULL OR transcode_error_message IS NULL OR transcode_error_message = '') "
        "THEN 1 END) AS invalid_errors "
        "FROM dataset WHERE span_id IS NOT NULL"
    )
    stats = next(iter(dataset.sql(query).build().to_batch_records())).to_pylist()[0]
    if stats["invalid_errors"]:
        msg = "Terminal transcode error rows require a null clip_id and a nonempty transcode_error_message"
        raise ValueError(msg)
    if stats["ids"] != stats["n"]:
        requirement = "non-null and globally unique" if check_unique_ids else "non-null"
        msg = (
            f"Every span without a terminal transcode error requires a {requirement} clip_id; "
            "finish video-transcode first"
        )
        raise ValueError(msg)
    if any(stats[name] != stats["n"] for name in ("uris", "sizes")) or (stats["n"] and stats["smallest"] <= 0):
        msg = "Clips require non-null URIs and positive byte sizes"
        raise ValueError(msg)


def _validate_result(row: dict[str, Any], *, contract_id: str, media_root: str) -> None:
    clip_id = make_clip_id(row["span_id"], contract_id)
    terminal_error = (
        row["transcode_contract_id"] == contract_id
        and row["transcode_error_type"] in TranscodeErrorType
        and bool(row["transcode_error_message"])
        and all(row[name] is None for name in _CLIP_VALUE_NAMES)
    )
    success = (
        row["transcode_contract_id"] == contract_id
        and row["transcode_error_type"] is None
        and row["transcode_error_message"] is None
        and row["clip_id"] == clip_id
        and row["clip_uri"] == f"{media_root}/clips/{clip_id}.mp4"
        and all(
            row[name] is not None and row[name] > 0
            for name in ("clip_size_bytes", "clip_duration_ns", "clip_width", "clip_height", "clip_frame_rate")
        )
        and math.isfinite(row["clip_frame_rate"])
        and row["clip_video_codec"] == "h264"
        and (row["clip_frame_count"] is None or row["clip_frame_count"] >= 0)
    )
    if terminal_error or success:
        return
    msg = f"Invalid completed transcode result for {row['span_id']} (expected a clip or supported terminal error)"
    raise ValueError(msg)


def validate_terminal_batch(batch: pa.RecordBatch, *, contract_id: str, media_root: str) -> None:
    """Validate terminal transcode results in the publisher's bounded batches."""
    for row in batch.to_pylist():
        _validate_result(row, contract_id=contract_id, media_root=media_root)
