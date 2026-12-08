# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source outcomes and canonical spans, with independent source/span identities.

Each discovered source stages one terminal outcome holding its complete span plan,
so a checkpointed source never has partial spans. Both cutting methods build an
outcome from a probed source with ``source_result`` or finish it with
``rejected_result`` or ``error_result``. A non-null ``rejection_reason`` marks a
probed rejection; a non-null ``error_stage`` marks a terminal error.
``expand_sources`` produces flat span rows and one placeholder row for each
empty, rejected, or error outcome. Every source remains present in the canonical
table.

Span coordinates are half-open and relative to the first displayed video frame,
not container zero. A late-start source can therefore look like this:

    container time  0 ......... first frame .... last frame end .... probed duration
                    |-- no video --|===== displayed frames =====|-- overhang --|
    span time                          0 ........... source end
    spans                              [start, end) ... [tail start, source end)

A consumer establishes that origin once per source and retains each frame whose
start lies in ``[start_ns, end_ns)``. Where the extent comes from decoded or
packet timing (TransNetV2, and fixed stride when ``source_frame_count`` is
null), a last frame starting at or after the probed duration makes the source a
terminal error, and a span that reaches the source tail ends at the last frame's
exclusive end. Fixed stride when ``source_frame_count`` is present ends it at
the probed duration, which is not compared with the packets.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from cosmos_curator.next.filters.contracts import FILTER_RESULTS_FIELD, FilterRejection, GateReason
from cosmos_curator.next.media.ffmpeg import VideoMetadata
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.utils.identity import canonical_digest

# Bounds the span rows built at once from one block of source outcomes.
EXPANSION_ROWS = 100_000
# Bounds one terminal error's message as it is staged and reported.
_ERROR_MESSAGE_CHARS = 8192

INPUT_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("source_uri", pa.string(), nullable=False),
        # The size discovery listed, when it lists one; TransNetV2 starts the largest
        # sources first. Results carry the probed size instead.
        pa.field("listed_size_bytes", pa.int64()),
    ]
)
SOURCE_IDENTITY_FIELDS = [INPUT_SCHEMA.field("source_id"), INPUT_SCHEMA.field("source_uri")]
_SOURCE_FIELDS = [*SOURCE_IDENTITY_FIELDS, pa.field("stream_index", pa.int32(), nullable=False)]
MEDIA_FIELDS = [
    pa.field("source_size_bytes", pa.int64()),
    # FFprobe's first non-negative video-stream duration, or its format duration
    # when the stream has none. When source_frame_count is null, it may count
    # from container zero or extend one frame beyond the packets. Only fixed
    # stride with a non-null source_frame_count uses it directly as the frame
    # extent; other final frame ends come from packet or decoded timing, with
    # this duration as a cap.
    pa.field("source_duration_ns", pa.int64()),
    pa.field("source_width", pa.int32()),
    pa.field("source_height", pa.int32()),
    # FFprobe's first positive avg_frame_rate, falling back to r_frame_rate.
    # Fractional rates survive as floats; a variable-rate stream has no single
    # frame period.
    pa.field("source_frame_rate", pa.float64()),
    # FFprobe's declared video frame count, or null when the container states
    # none or its count falls more than one frame below duration * frame_rate
    # (such as a hybrid fragmented MP4 whose moov counts only its first fragment).
    pa.field("source_frame_count", pa.int64()),
    pa.field("source_video_codec", pa.string()),
]
SPAN_FIELDS = [
    pa.field("span_id", pa.string(), nullable=False),
    pa.field("start_ns", pa.int64(), nullable=False),
    pa.field("end_ns", pa.int64(), nullable=False),
]
MEASUREMENT_FIELDS = [
    pa.field("rejection_reason", pa.string()),
    FILTER_RESULTS_FIELD,
]
SOURCE_SCHEMA = pa.schema(
    [
        *_SOURCE_FIELDS,
        *MEDIA_FIELDS,
        pa.field("spans", pa.list_(pa.struct(SPAN_FIELDS)), nullable=False),
        pa.field("error_stage", pa.string()),
        pa.field("error_message", pa.string()),
        *MEASUREMENT_FIELDS,
    ]
)
SPAN_SCHEMA = pa.schema(
    [
        *_SOURCE_FIELDS,
        *MEDIA_FIELDS,
        *(field.with_nullable(nullable=True) for field in SPAN_FIELDS),
        SOURCE_SCHEMA.field("error_stage"),
        SOURCE_SCHEMA.field("error_message"),
        *MEASUREMENT_FIELDS,
    ]
)


def make_source_id(uri: str) -> str:
    """Identify immutable content by normalized URI."""
    return canonical_digest(uri)


def make_span_id(source_id: str, start_ns: int, end_ns: int) -> str:
    """Identify an interval in the first video stream, regardless of cutter settings."""
    return canonical_digest({"source_id": source_id, "stream_index": 0, "start_ns": start_ns, "end_ns": end_ns})


def media_fields(metadata: VideoMetadata, size_bytes: int) -> dict[str, Any]:
    """Describe the probed media fields its outcome and spans carry."""
    return {
        "source_size_bytes": size_bytes,
        "source_duration_ns": metadata.duration_ns,
        "source_width": metadata.width,
        "source_height": metadata.height,
        "source_frame_rate": metadata.frame_rate,
        "source_frame_count": metadata.frame_count,
        "source_video_codec": metadata.video_codec,
    }


def error_details(error_stage: str, error_message: str) -> dict[str, str]:
    """Bound one terminal error's description as it is staged and reported."""
    return {"error_stage": error_stage, "error_message": error_message[:_ERROR_MESSAGE_CHARS]}


def source_result(source: Mapping[str, Any], spans: Sequence[Span]) -> dict[str, Any]:
    """Build a probed source's complete, successful plan, possibly without spans.

    ``source`` carries the work item, probe fields, and any filter results.
    """
    return {
        "source_id": source["source_id"],
        "source_uri": source["source_uri"],
        "stream_index": 0,
        **{field.name: source[field.name] for field in MEDIA_FIELDS},
        "spans": [
            {
                "span_id": make_span_id(source["source_id"], span.start_ns, span.end_ns),
                "start_ns": span.start_ns,
                "end_ns": span.end_ns,
            }
            for span in spans
        ],
        "error_stage": None,
        "error_message": None,
        "rejection_reason": None,
        "filter_results": source.get("filter_results"),
    }


def rejected_result(source: Mapping[str, Any], *, reason: str) -> dict[str, Any]:
    """Finish a probed source as rejected, retaining measurements without spans or an error."""
    return source_result(source, ()) | {"rejection_reason": reason}


def error_result(source: Mapping[str, Any], *, error_stage: str, error_message: str) -> dict[str, Any]:
    """Finish a source with a terminal error and no spans, for either cutting method."""
    return {
        "source_id": source["source_id"],
        "source_uri": source["source_uri"],
        "stream_index": 0,
        "spans": [],
        **error_details(error_stage, error_message),
    }


def _validate_rejections(
    batch: pa.RecordBatch,
    *,
    planned: pa.Array,
    has_error: pa.Array,
    probed: pa.Array,
) -> None:
    """Accept only probed, error-free rejections without spans, for a known reason."""
    reason = batch.column("rejection_reason")
    rejected = pc.is_valid(reason)
    invalid_outcome = pc.and_(rejected, pc.or_(pc.or_(planned, has_error), pc.invert(probed)))
    if pc.any(invalid_outcome).as_py():
        msg = "A rejection must be a probed outcome without spans or error"
        raise ValueError(msg)

    is_filter = pc.fill_null(pc.starts_with(reason, FilterRejection.PREFIX), fill_value=False)
    gate_values = pa.array([str(gate) for gate in GateReason])
    is_gate = pc.fill_null(pc.is_in(reason, value_set=gate_values), fill_value=False)
    known = pc.or_(is_gate, is_filter)
    if not pc.all(pc.or_(pc.invert(rejected), known)).as_py():
        msg = "A rejection must name a gate or a filter"
        raise ValueError(msg)

    # Filter rejections are a minority of rows; each must name a failed entry
    # in its own persisted filter results.
    filtered = batch.filter(is_filter)
    for row_reason, entries in zip(
        filtered.column("rejection_reason").to_pylist(),
        filtered.column("filter_results").to_pylist(),
        strict=True,
    ):
        rejection = FilterRejection.parse(row_reason)
        if rejection is None or not any(
            entry["name"] == rejection.name and entry["passed"] is False for entry in entries or ()
        ):
            msg = f"Rejection {row_reason!r} names no failed filter result"
            raise ValueError(msg)


def validate_source_results(batch: pa.RecordBatch) -> None:
    """Accept only terminal outcomes for the first video stream.

    A successful plan, possibly empty, carries its probed duration and no error;
    a rejection carries its probe measurements and reason but no spans or error;
    a terminal error names its stage and message and plans no spans. Operational
    failures never reach a result.
    """
    if not batch.num_rows:
        return
    if not pc.all(pc.equal(batch.column("stream_index"), 0)).as_py():
        msg = "Source results must plan the first video stream"
        raise ValueError(msg)
    has_error = pc.is_valid(batch.column("error_stage"))
    described = pc.equal(has_error, pc.is_valid(batch.column("error_message")))
    planned = pc.greater(pc.list_value_length(batch.column("spans")), 0)
    probed = pc.is_valid(batch.column("source_duration_ns"))
    _validate_rejections(batch, planned=planned, has_error=has_error, probed=probed)
    terminal = pc.if_else(has_error, pc.invert(planned), probed)
    if not pc.all(pc.and_(described, terminal)).as_py():
        msg = "Source results must be probed plans or described terminal errors without spans"
        raise ValueError(msg)


def expand_sources(sources: pa.Table, *, max_rows: int = EXPANSION_ROWS) -> Iterator[pa.Table]:
    """Keep flat spans and one durable outcome for each source without spans.

    A null span ID identifies an empty, rejected, or error outcome;
    ``rejection_reason`` and ``error_stage`` distinguish the latter two. Every
    source remains discoverable in current Lance rows after history and
    checkpoints are pruned.
    """
    outcomes = sources.filter(pc.equal(pc.list_value_length(sources["spans"]), 0))
    span_names = {field.name for field in SPAN_FIELDS}
    for offset in range(0, outcomes.num_rows, max_rows):
        chunk = outcomes.slice(offset, max_rows)
        yield pa.Table.from_arrays(
            [
                pa.nulls(chunk.num_rows, type=field.type) if field.name in span_names else chunk[field.name]
                for field in SPAN_SCHEMA
            ],
            schema=SPAN_SCHEMA,
        )
    spans = pc.list_flatten(sources["spans"])
    parents = pc.list_parent_indices(sources["spans"])
    for offset in range(0, len(spans), max_rows):
        items = spans.slice(offset, max_rows)
        indices = parents.slice(offset, max_rows)
        yield pa.Table.from_arrays(
            [
                pc.struct_field(items, field.name)
                if field.name in span_names
                else pc.take(sources[field.name], indices)
                for field in SPAN_SCHEMA
            ],
            schema=SPAN_SCHEMA,
        )
