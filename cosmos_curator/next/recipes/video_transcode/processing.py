# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-grouped downloads, bounded FFmpeg output, and independent uploads."""

import tempfile
import time
from collections.abc import Buffer, Iterator
from fractions import Fraction
from functools import partial
from itertools import batched
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.compute as pc
from botocore.exceptions import BotoCoreError
from loguru import logger

from cosmos_curator.core.utils.misc.retry_utils import do_with_retries
from cosmos_curator.next.core.lance_datasource import optional_row_address
from cosmos_curator.next.media.failures import InvalidMediaError, ProbeError, UnsupportedMediaError
from cosmos_curator.next.media.ffmpeg import (
    TranscodeError,
    VideoMetadata,
    assert_video_encoder_available,
    probe_video_path,
    transcode_spans_to_paths,
)
from cosmos_curator.next.media.spans import Span, SpanTimeline
from cosmos_curator.next.media.video_timeline import IndexedSpanTimeline, probe_video
from cosmos_curator.next.recipes.video_cut.contracts import make_source_id, make_span_id
from cosmos_curator.next.recipes.video_transcode.config import (
    ExecutionConfig,
    ResolvedVideoTranscodeConfig,
    SourceTranscodeSettings,
    UnsupportedFrameRateError,
)
from cosmos_curator.next.recipes.video_transcode.contracts import (
    SOURCE_WORK_SCHEMA,
    SPAN_WORK_SCHEMA,
    TranscodeErrorType,
    make_clip_id,
    make_transcode_error_result,
)
from cosmos_curator.next.utils.storage import upload_bytes


def group_source_spans(batch: pa.Table) -> pa.Table:
    """Package one source's remaining spans into a download row.

    Grouping follows Ray's span checkpoint filter, so completed spans do not
    trigger downloads. Each group becomes one row, consumed by a separate
    download call within a Ray task.
    """
    if not batch.num_rows:
        return pa.Table.from_batches([], schema=SOURCE_WORK_SCHEMA)
    source_ids = pc.unique(batch["source_id"]).to_pylist()
    source_uris = pc.unique(batch["source_uri"]).to_pylist()
    sizes = pc.unique(batch["source_size_bytes"]).to_pylist()
    frame_rates = pc.unique(batch["source_frame_rate"]).to_pylist()
    if len(source_ids) != 1 or len(source_uris) != 1 or len(sizes) != 1 or len(frame_rates) != 1:
        msg = "A source group must have consistent source identity, URI, size, and frame rate"
        raise ValueError(msg)
    source_id = str(source_ids[0])
    source_uri = str(source_uris[0])
    if source_id != make_source_id(source_uri):
        msg = "Source identity does not match its immutable URI"
        raise ValueError(msg)
    ordered = batch.take(pc.sort_indices(batch, sort_keys=[("start_ns", "ascending")]))
    for row in ordered.to_pylist():
        if (
            row["stream_index"] != 0
            or row["start_ns"] < 0
            or row["end_ns"] <= row["start_ns"]
            or row["span_id"] != make_span_id(source_id, row["start_ns"], row["end_ns"])
        ):
            msg = "Span does not match its source, stream, or interval identity"
            raise ValueError(msg)
    return pa.Table.from_pylist(
        [
            {
                "source_id": source_id,
                "source_uri": source_uri,
                "source_size_bytes": sizes[0],
                "source_frame_rate": frame_rates[0],
                "spans": ordered.select(SPAN_WORK_SCHEMA.names).to_pylist(),
            }
        ],
        schema=SOURCE_WORK_SCHEMA,
    )


def _pop_source_bytes(source: dict[str, Any]) -> Buffer:
    """Pop and return the staged source bytes from ``media_bytes`` or ``source_bytes``."""
    # Release both Python references once staged; Ray still owns the input block.
    media_bytes = source.pop("media_bytes", None)
    source_bytes = source.pop("source_bytes", None)
    payload = media_bytes if media_bytes is not None else source_bytes
    if payload is None:
        msg = f"Source {source['source_id']!r} is missing media_bytes or source_bytes"
        raise ValueError(msg)
    return cast("Buffer", payload)


def transcode_source(source: dict[str, Any], *, config: ResolvedVideoTranscodeConfig) -> Iterator[dict[str, Any]]:
    """Stream one terminal result per span without fetching remote media.

    Ray supplies one source row. The generator holds its source file and
    at most one FFmpeg batch of clip files, yielding one payload at a time.
    Each span yields either a successful clip or a terminal transcode error.
    Transient and unclassified failures fail the attempt.
    """
    # Fail on the worker's FFmpeg build before any source can be classified as terminal.
    assert_video_encoder_available(config.transcode.video_encoder)
    execution = config.execution
    if not source["spans"]:
        source.pop("media_bytes", None)
        source.pop("source_bytes", None)
        return
    payload = _pop_source_bytes(source)
    with tempfile.TemporaryDirectory(prefix="curator_video_transcode_") as directory:
        root = Path(directory)
        source_path = root / "source.mp4"
        source_path.write_bytes(payload)
        del payload
        # Must find video-cut's zero, the first decoded frame; both recipes stamp frames with
        # round_pts_to_ns, so a span offset names the same frame on each side.
        timeline_probe_started = time.perf_counter()
        try:
            probed = probe_video(source_path)
        except InvalidMediaError as e:
            # The complete source bytes are staged, so a media refusal would recur on every retry:
            # each span ends as invalid_source. Other failures stop the attempt without completing spans.
            yield from _refused_source_spans(source, config.transcode.contract_id, TranscodeErrorType.INVALID_SOURCE, e)
            return
        timeline_probe_ms = (time.perf_counter() - timeline_probe_started) * 1_000
        timeline = probed.timeline
        # Video-cut does not publish a source bitrate. The packet index already built for
        # keyframe times measures the staged bytes FFmpeg will read, so target bitrate
        # resolution uses its rate and canonical codec.
        source_frame_rate = source["source_frame_rate"]
        try:
            settings = config.transcode.resolve_for_source(
                source_frame_rate=source_frame_rate,
                source_video_codec=probed.video_codec,
                source_video_bit_rate=probed.video_bit_rate,
            )
            _validate_integer_frame_rate(settings.frame_rate, source_frame_rate, timeline)
        except UnsupportedFrameRateError as e:
            yield from _refused_source_spans(
                source, config.transcode.contract_id, TranscodeErrorType.UNSUPPORTED_FRAME_RATE, e
            )
            return
        logger.info(
            "video_transcode source {} has timeline_start_ns={} video_codec={} video_bit_rate={} frame_rate={} "
            "display_packet_count={} timeline_probe_ms={:.1f} video_target_bitrate={} video_target_basis={}",
            source["source_id"],
            timeline.start_ns,
            probed.video_codec,
            probed.video_bit_rate,
            settings.frame_rate,
            len(timeline.display_pts_stream),
            timeline_probe_ms,
            settings.video_bitrate,
            settings.video_bitrate_basis,
        )
        encodable_spans, no_frame_results = _split_encodable_spans(
            source["source_id"],
            source["spans"],
            timeline=timeline,
            contract_id=config.transcode.contract_id,
        )
        yield from no_frame_results
        for group in batched(encodable_spans, execution.ffmpeg_batch_size, strict=False):
            outputs = tuple(
                (Span(start_ns=row["start_ns"], end_ns=row["end_ns"]), root / f"{row['span_id']}.mp4") for row in group
            )
            try:
                _encode(source_path, outputs, settings, timeline=timeline, config=config)
            except TranscodeError:
                if len(outputs) == 1:
                    raise
                # Retry each output of a failed multi-output invocation. Encoded spans can be
                # checkpointed only with their uploaded clips; no_frames rows bypass this path
                # and checkpoint as terminal results.
                for output in outputs:
                    _encode(
                        source_path,
                        (output,),
                        settings,
                        timeline=timeline,
                        config=config,
                    )
            for row, (_, path) in zip(group, outputs, strict=True):
                metadata = _probe_encoded_clip(path, row, execution)
                try:
                    yield _read_clip_result(path, row, metadata, config)
                finally:
                    path.unlink(missing_ok=True)


def _split_encodable_spans(
    source_id: str,
    spans: list[dict[str, Any]],
    *,
    timeline: IndexedSpanTimeline,
    contract_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate encodable spans from spans whose interval contains no display-frame start."""
    encodable: list[dict[str, Any]] = []
    empty_results: list[dict[str, Any]] = []
    for row in spans:
        span = Span(start_ns=row["start_ns"], end_ns=row["end_ns"])
        if timeline.holds_frame(span):
            encodable.append(row)
            continue
        # The staged-source index can identify empty spans before FFmpeg writes a streamless clip.
        # Publish a terminal row so the span completes; changes to this decision require a behavior_version bump.
        # See docs/curator/design/curator-next-video-transcode.md#failure-policy-and-validation.
        # Source URIs may carry credentials, so both durable and operator diagnostics use only
        # source and span identities plus bounds.
        logger.warning(
            "video_transcode source {} span {} [{}, {}) ns contains no frame start",
            source_id,
            row["span_id"],
            row["start_ns"],
            row["end_ns"],
        )
        message = (
            f"Span [{row['start_ns']}, {row['end_ns']}) ns relative to the first decoded frame contains no frame start"
        )
        empty_results.append(
            {
                **make_transcode_error_result(
                    row,
                    contract_id=contract_id,
                    error_type=TranscodeErrorType.NO_FRAMES,
                    error_message=message,
                ),
                "clip_bytes": None,
            }
        )
    return encodable, empty_results


def _validate_integer_frame_rate(
    frame_rate: int | None, source_frame_rate: float | None, timeline: IndexedSpanTimeline
) -> None:
    """Refuse an integer output rate outside the displayed frames' rate band.

    Integer retiming puts every kept frame on a 1/R grid, so R must match the
    frames' own rate. For N starts spanning E seconds, accept R from N/(E + L) - 1/2 to N/E + 1/2, where L is
    the last start-to-start interval plus one tick; see
    docs/curator/design/curator-next-video-transcode.md#span-timeline-seek-and-trim.
    """
    pts = timeline.display_pts_stream
    if frame_rate is None or len(pts) <= 1:
        return
    # The recorded rate can describe only the first MP4 fragment. Start times omit the final frame's duration,
    # so bound it by the preceding interval plus one tick: rounding to ticks can lengthen the final sample.
    # Using the longest interval could admit a long final hold after a long pause.
    # The index's measured final duration (VideoIndex.last_display_sample_duration_ticks) is not used either:
    # a long final hold would widen the band to admit a much lower rate.
    extent = (pts[-1] - pts[0]) * timeline.time_base
    last_frame_bound = (pts[-1] - pts[-2] + 1) * timeline.time_base
    half_fps = Fraction(1, 2)
    low = len(pts) / (extent + last_frame_bound) - half_fps
    high = len(pts) / extent + half_fps
    if not low <= frame_rate <= high:
        msg = (
            f"Source rate {source_frame_rate} fps rounds to {frame_rate}, outside "
            f"the {float(low):.3f}-{float(high):.3f} fps band that its {len(pts)} displayed frames imply"
        )
        raise UnsupportedFrameRateError(msg)


def _probe_encoded_clip(path: Path, row: dict[str, Any], execution: ExecutionConfig) -> VideoMetadata:
    try:
        return do_with_retries(
            partial(probe_video_path, path, timeout_s=execution.probe_timeout_s),
            exceptions_to_retry=(ProbeError,),
            max_attempts=execution.probe_attempts,
            name="clip-probe",
        )
    except UnsupportedMediaError as e:
        # The packet index says this span holds a display frame: a streamless
        # clip is an index/decoder disagreement, not a terminal empty span.
        msg = f"Encoded clip for span {row['span_id']} [{row['start_ns']}, {row['end_ns']}) ns is unsupported: {e}"
        raise UnsupportedMediaError(msg) from e


def _read_clip_result(
    path: Path, row: dict[str, Any], metadata: VideoMetadata, config: ResolvedVideoTranscodeConfig
) -> dict[str, Any]:
    clip_id = make_clip_id(row["span_id"], config.transcode.contract_id)
    payload = path.read_bytes()
    if not payload:
        msg = f"Transcode produced an empty clip for {row['span_id']}"
        raise ValueError(msg)
    return {
        **optional_row_address(row),
        "span_id": row["span_id"],
        "transcode_contract_id": config.transcode.contract_id,
        "clip_id": clip_id,
        "clip_uri": f"{config.input.media_root}/clips/{clip_id}.mp4",
        "clip_size_bytes": len(payload),
        "clip_duration_ns": metadata.duration_ns,
        "clip_width": metadata.width,
        "clip_height": metadata.height,
        "clip_frame_rate": metadata.frame_rate,
        "clip_frame_count": metadata.frame_count,
        "clip_video_codec": metadata.video_codec,
        "transcode_error_type": None,
        "transcode_error_message": None,
        "clip_bytes": payload,
    }


def _refused_source_spans(
    source: dict[str, Any], contract_id: str, error_type: TranscodeErrorType, error: Exception
) -> Iterator[dict[str, Any]]:
    source_id = source["source_id"]
    reason = type(error).__name__
    logger.warning(
        "video_transcode source {} refused for {} spans by {}: {}", source_id, len(source["spans"]), reason, error
    )
    message = f"Source {source_id} was refused by {reason}: {error}"
    for row in source["spans"]:
        yield {
            **make_transcode_error_result(
                row,
                contract_id=contract_id,
                error_type=error_type,
                error_message=message,
            ),
            "clip_bytes": None,
        }


def _encode(
    source: Path,
    outputs: tuple[tuple[Span, Path], ...],
    settings: SourceTranscodeSettings,
    *,
    timeline: SpanTimeline,
    config: ResolvedVideoTranscodeConfig,
) -> None:
    do_with_retries(
        lambda: transcode_spans_to_paths(
            source,
            outputs,
            settings,
            timeline=timeline,
            encoder_threads=config.execution.encoder_threads,
            timeout_s=config.execution.transcode_timeout_s,
        ),
        exceptions_to_retry=(TranscodeError,),
        max_attempts=config.execution.transcode_attempts,
        name="transcode",
    )


def upload_clips(batch: pa.Table, *, config: ResolvedVideoTranscodeConfig, result_schema: pa.Schema) -> pa.Table:
    """Upload clips and pass non-clip or terminal transcode-error rows through as ``result_schema``.

    ``result_schema`` chooses whether ``clip_bytes``, physical row addresses, and
    any passthrough columns are retained (zero-copy for binary payloads).
    """
    for index in range(batch.num_rows):
        if batch["transcode_error_type"][index].as_py() is not None or batch["clip_id"][index].as_py() is None:
            # Non-clip outcomes and terminal transcode errors have no clip media, so they skip storage upload.
            continue
        payload = batch["clip_bytes"][index].as_py()
        if not payload or len(payload) != batch["clip_size_bytes"][index].as_py():
            msg = f"Clip payload does not match its metadata for {batch['span_id'][index].as_py()}"
            raise ValueError(msg)
        do_with_retries(
            partial(
                upload_bytes,
                payload,
                batch["clip_uri"][index].as_py(),
                storage_profile=config.execution.storage_profile,
            ),
            exceptions_to_retry=(BotoCoreError, OSError),
            max_attempts=config.execution.storage_attempts,
            name="clip-upload",
        )
    return batch.select(result_schema.names).cast(result_schema)
