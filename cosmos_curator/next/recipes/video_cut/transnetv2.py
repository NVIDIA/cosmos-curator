# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TransNetV2 cutting: admitted downloads, source-local decoding, inference, and scene planning.

Download actors, each holding a ``curator_io`` slot, transfer encoded bytes to
CPU decode tasks. Small RGB frames, timestamps, and probed media fields then
flow through Ray to model actors that emit the common source-result schema. The
PyAV task evaluates source gates, then prepares frame-filter samples at native
resolution inside that same decode pass. NVDEC does not index.
With the NVDEC backend, decoding and inference share a GPU actor and filters are
unavailable. The model actor checks terminal state and filter decisions before
reading the shared Arrow frame payload, which can still be present for a late
filter rejection.
All persistent progress belongs to the shared source checkpoints and append
publication.

The PyAV path processes each source in this order:

    probe -> metadata gates -> [packet_index.filter_index if a bit-rate gate or filter is set] -> [bit-rate gate]
          -> decode + sample filters -> normalize timestamps -> finish samples
          -> CPU filter decision -> GPU filter stages -> combined filter decision
          -> inference -> scene_spans(last_frame_end_ns)

The filter steps are skipped when no filter block is configured.
"""

import math
from collections import deque
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final, assert_never, cast

import av
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import ray
from av.video.reformatter import VideoReformatter

from cosmos_curator.core.utils.pixi_runtime_envs import ray_data_gpu_runtime_env
from cosmos_curator.models.registry import resolve_registered_model
from cosmos_curator.models.transnetv2 import predict_transitions
from cosmos_curator.next.core.fanout_checkpoints import FANOUT_RESUME_COLUMN, FANOUT_RESUME_FIELD
from cosmos_curator.next.core.ray_autoscaling import actor_pool_ceiling
from cosmos_curator.next.filters.collector import FilterFrameCollector
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.contracts import FilterResult
from cosmos_curator.next.filters.decision import FilterOutcome, decide
from cosmos_curator.next.filters.frames import GPU_FRAMES_TYPE, frames_column
from cosmos_curator.next.filters.gates import SourceGatesConfig, bit_rate_rejection, metadata_rejection
from cosmos_curator.next.filters.plugins import build_filter
from cosmos_curator.next.filters.stage import SOURCE_BYTES_COLUMN, FrameFilterStage
from cosmos_curator.next.media.decoded_frames import DECODED_FRAMES_TYPE, DecodedFrames
from cosmos_curator.next.media.failures import InvalidMediaError, MediaError
from cosmos_curator.next.media.fetch import MediaFetch
from cosmos_curator.next.media.ffmpeg import probe_video_path
from cosmos_curator.next.media.packet_index import filter_index
from cosmos_curator.next.media.spans import (
    Span,
    fixed_stride_spans,
    last_frame_end_ns,
    round_pts_to_ns,
    seconds_to_nanoseconds,
)
from cosmos_curator.next.recipes.video_cut.config import (
    ExecutionConfig,
    FrameFilterStageExecutionConfig,
    ResolvedVideoCutConfig,
    TransNetV2Config,
)
from cosmos_curator.next.recipes.video_cut.contracts import (
    MEASUREMENT_FIELDS,
    MEDIA_FIELDS,
    SOURCE_IDENTITY_FIELDS,
    SOURCE_SCHEMA,
    error_details,
    error_result,
    media_fields,
    rejected_result,
    source_result,
)
from cosmos_curator.next.utils.arrow_utils import iter_binary_views, null_selected_rows

_HEIGHT = 27
_WIDTH = 48
# Each selected source is its own tiny read task ahead of the download pool. A
# bound keeps them from claiming every free CPU at startup, ahead of decoding.
READ_CONCURRENCY = 64
# One decoder thread keeps its task's reserved CPU busy; three-thread tasks kept
# about 2.5 of their 3 CPUs busy. A long source adds a thread per this many
# expected frames, beyond its task's CPU reservation, so it finishes sooner.
_FRAMES_PER_DECODE_THREAD = 20_000
_MAX_DECODE_THREADS = 8
# Decoded full-resolution frames that may wait for the resize thread.
_RESIZE_QUEUE_FRAMES = 32

# Transient metadata between CPU tasks and GPU actors. Frame payloads are
# appended separately so RGB pixels never pass through the Python row builder.
_DECODED_SOURCE_METADATA_SCHEMA = pa.schema(
    [
        *SOURCE_IDENTITY_FIELDS,
        *MEDIA_FIELDS,
        *MEASUREMENT_FIELDS,
        SOURCE_SCHEMA.field("error_stage"),
        SOURCE_SCHEMA.field("error_message"),
    ]
)
SOURCE_BYTES_FIELD: Final = pa.field(SOURCE_BYTES_COLUMN, pa.large_binary())


def _append_optional_fanout_resume(table: pa.Table, source_batch: pa.Table) -> pa.Table:
    """Carry ``fanout_resume`` through untouched when present on ``source_batch``."""
    if FANOUT_RESUME_COLUMN not in source_batch.schema.names:
        return table
    resume = source_batch[FANOUT_RESUME_COLUMN]
    if not resume.type.equals(FANOUT_RESUME_FIELD.type):
        resume = resume.cast(FANOUT_RESUME_FIELD.type)
    return table.append_column(FANOUT_RESUME_FIELD, resume)


def validate_weights() -> Path:
    """Require the registered runtime checkpoint; staging owns its revision and integrity."""
    path = resolve_registered_model("transnetv2").runtime_model_dir / "transnetv2-pytorch-weights.pth"
    if not path.is_file():
        msg = f"TransNetV2 checkpoint file is not staged at {path}"
        raise FileNotFoundError(msg)
    return path


def normalize_frame_timestamps(timestamps_ns: list[int]) -> npt.NDArray[np.int64]:
    """Validate decoded timestamps and normalize them to the first frame.

    A span consumer also zeroes the source at its first decoded frame. Keeping
    that origin here prevents a container start gap from shifting every scene
    away from the frames the consumer will select.
    """
    if not timestamps_ns:
        msg = "Source contains no decodable video frames"
        raise InvalidMediaError(msg)
    times = np.asarray(timestamps_ns, dtype=np.int64)
    times -= times[0]
    if np.any(np.diff(times) <= 0):
        msg = "Decoded video timestamps must be strictly increasing"
        raise InvalidMediaError(msg)
    return times


def decoder_threads(cpus: int, media: Mapping[str, Any]) -> int:
    """Return a probed source's decoder threads: its CPU reservation, or more for a long source."""
    duration_ns, frame_rate = media["source_duration_ns"], media["source_frame_rate"]
    if not duration_ns or not frame_rate:
        return cpus
    expected_frames = float(duration_ns) / 1_000_000_000 * float(frame_rate)
    return max(cpus, min(_MAX_DECODE_THREADS, math.ceil(expected_frames / _FRAMES_PER_DECODE_THREAD)))


def _configure_video_stream(
    stream: av.video.stream.VideoStream, *, threads: int, collector: FilterFrameCollector | None
) -> None:
    """Set decoder threading and enable the side data the collector's plugins declare."""
    stream.thread_type = "AUTO"
    stream.codec_context.thread_count = threads
    if collector is not None:
        collector.configure_decoder(stream.codec_context)


def decode_source_frames(
    path: Path,
    *,
    threads: int,
    collector: FilterFrameCollector | None,
) -> DecodedFrames:
    """Decode once for TransNetV2 frames and native-resolution filter samples.

    With several decoder threads, a helper thread resizes frames in order so this
    thread keeps the decoder fed; PyAV releases the GIL while scaling.

    Args:
        path: Local source file.
        threads: Decoder threads.
        collector: Planned filter sampling, or ``None`` to decode for TransNetV2 only. It configures the decoder
            before the first frame; each frame whose raw stream PTS it wants is offered as decoded during this
            pass, and its ``finish`` runs after the last frame.

    Returns:
        48x27 RGB frames with timestamps in nanoseconds relative to the first decoded frame.

    Raises:
        InvalidMediaError: If the source has no video stream or invalid data, a frame lacks a timestamp, no frame
            decodes, timestamps are not strictly increasing, or the collector refuses the decoded frames.

    """
    frames: list[npt.NDArray[np.uint8]] = []
    timestamps: list[int] = []
    # Reuse scaling state and avoid automatic threading for tiny output frames.
    reformatter = VideoReformatter()

    def resize(frame: av.VideoFrame) -> npt.NDArray[np.uint8]:
        rgb = reformatter.reformat(frame, width=_WIDTH, height=_HEIGHT, format="rgb24", threads=1)
        return cast("npt.NDArray[np.uint8]", rgb.to_ndarray())

    try:
        with av.open(str(path)) as container, ThreadPoolExecutor(max_workers=1) as resizer:
            if not container.streams.video:
                msg = "Source has no video stream"
                raise InvalidMediaError(msg)
            stream = container.streams.video[0]
            _configure_video_stream(stream, threads=threads, collector=collector)
            pending: deque[Future[npt.NDArray[np.uint8]]] = deque()
            for frame in container.decode(stream):
                frame_time_base = frame.time_base
                if frame.pts is None or not frame_time_base:
                    msg = "Decoded video frame has no presentation timestamp"
                    raise InvalidMediaError(msg)
                # Filters match raw stream PTS from the sensor index. TransNetV2
                # retains normalized nanoseconds, so the two timelines never mix.
                if collector is not None and collector.wants(frame.pts):
                    collector.offer(frame.pts, frame)
                time_base = Fraction(frame_time_base.numerator, frame_time_base.denominator)
                timestamps.append(round_pts_to_ns(frame.pts, time_base))
                if threads == 1:
                    frames.append(resize(frame))
                    continue
                pending.append(resizer.submit(resize, frame))
                if len(pending) > _RESIZE_QUEUE_FRAMES:
                    frames.append(pending.popleft().result())
            frames.extend(future.result() for future in pending)
    except av.error.InvalidDataError as exc:
        msg = "Source contains invalid video data"
        raise InvalidMediaError(msg) from exc
    times = normalize_frame_timestamps(timestamps)
    if collector is not None:
        collector.finish()
    return DecodedFrames(np.stack(frames), times)


def _downloaded_sources(batch: pa.Table) -> Iterator[dict[str, Any]]:
    """Pair each source's metadata with a view of its encoded bytes for either decoder."""
    rows = batch.select(["source_id", "source_uri", "media_error"]).to_pylist()
    for row, payload in zip(rows, iter_binary_views(batch["media_bytes"]), strict=True):
        if payload is None and row["media_error"] is None:
            msg = f"Source {row['source_id']!r} is missing media_bytes without media_error"
            raise ValueError(msg)
        row["media_bytes"] = payload
        yield row


def _decode_source(
    row: dict[str, Any],
    execution: ExecutionConfig,
    *,
    gates: SourceGatesConfig | None,
    block: FilterBlockConfig | None = None,
    nvdec: bool = False,
) -> tuple[dict[str, Any], DecodedFrames | None]:
    """Return one source's metadata and in-process frames, or None for a terminal source.

    The source is probed, checked against cheap metadata gates, and indexed once
    only when the bit-rate gate or a filter block needs the index. Any bit-rate
    check runs before the single decode pass. With a filter block, a
    collector planned from the same packet index and the probed duration takes
    its sample frames from that same PyAV pass, so filters add no decode: CPU
    filters decide here, and GPU filter frames ride on the row to their actor
    stages. Configuration admits gates and filters only on this PyAV path.

    An upstream download error passes through, and a ``MediaError`` from the probe
    or decoder is recorded at its stage; any other failure propagates. A source a
    gate or CPU filter rejects keeps its measurements and reason but no frames,
    so the model actor finishes it without inference.
    """
    result = {
        "source_id": row["source_id"],
        "source_uri": row["source_uri"],
        "error_stage": None,
        "error_message": None,
        "rejection_reason": None,
        "filter_results": None,
        "gpu_frames": {},
    }
    if row["media_error"] is not None:
        return result | error_details("source-read", row["media_error"]["message"]), None
    error_stage = "source-probe"
    collector = None
    try:
        with TemporaryDirectory(prefix="curator_transnetv2_") as directory:
            path = Path(directory) / "source.mp4"
            path.write_bytes(row.pop("media_bytes"))
            metadata = probe_video_path(path, timeout_s=execution.probe_timeout_s)
            media = media_fields(metadata, path.stat().st_size)
            # Probe-metadata gates first: duration, frame rate, and resolution come
            # from the probe, so a source they reject is never indexed. The bit-rate
            # gate needs the packet index (see filters.gates.bit_rate_rejection), a
            # demux pass without decoding. Only a one-frame index has no measurable
            # rate and passes that gate; an unindexable source is a source-decode
            # error before the gate. The same index serves the filter block; its
            # collector refuses an index longer than the probed duration at
            # construction because only its buffers are sized from that duration.
            # Index only for the bit-rate gate or filter collector. Without either
            # reader, the index's strict refusals do not apply; the decoder alone
            # decides whether the source is usable. The index reads the local file
            # staged above, so it adds no remote read or pixel decode.
            if gates is not None and (reason := metadata_rejection(metadata, gates)) is not None:
                return result | media | {"rejection_reason": str(reason)}, None
            error_stage = "source-decode"
            if block is not None or (gates is not None and gates.min_bit_rate_bps is not None):
                index, video_bit_rate = filter_index(path)
                if gates is not None and (reason := bit_rate_rejection(video_bit_rate, gates)) is not None:
                    return result | media | {"rejection_reason": str(reason)}, None
                if block is not None:
                    duration_ns = cast("int", media["source_duration_ns"])
                    collector = FilterFrameCollector(
                        [build_filter(config) for config in block.filters], index, duration_ns
                    )
            if nvdec:
                from cosmos_curator.next.recipes.video_cut.transnetv2_nvdec import decode_frames_nvdec  # noqa: PLC0415

                decoded = decode_frames_nvdec(path)
            else:
                threads = decoder_threads(execution.transnetv2.cpus, media)
                decoded = decode_source_frames(
                    path,
                    threads=threads,
                    collector=collector,
                )
    except MediaError as exc:
        return result | error_details(error_stage, str(exc)), None
    decoded_row = result | media
    if collector is not None:
        assert block is not None
        results = collector.cpu_results(block)
        decoded_row["filter_results"] = FilterResult.to_column(results)
        decision = decide(results, block)
        # A rejection here cannot skip GPU filters under evaluate_all: decide()
        # stays undetermined until every configured filter has a result.
        if decision.outcome is FilterOutcome.REJECT:
            assert decision.rejection is not None
            return decoded_row | {"rejection_reason": str(decision.rejection)}, None
        decoded_row["gpu_frames"] = collector.gpu_frames(results, block)
    # Only sources that survive the CPU decision carry frames to the caller.
    return decoded_row, decoded


def decode_sources(
    batch: pa.Table,
    *,
    execution: ExecutionConfig,
    gates: SourceGatesConfig | None,
    block: FilterBlockConfig | None,
    keep_source_bytes: bool = False,
) -> pa.Table:
    """Run CPU decode, replacing or optionally carrying raw source bytes zero-copy in Arrow."""
    rejection_block = (
        block.model_copy(update={"evaluate_all": False}) if block is not None and block.evaluate_all else block
    )
    rows = []
    gpu_frames = []
    packed_frames: list[pa.Array] = []
    null_source_bytes: list[bool] = []
    for source in _downloaded_sources(batch):
        row, decoded = _decode_source(source, execution, gates=gates, block=block)
        gpu_frames.append(row.pop("gpu_frames"))
        rows.append(row)
        packed_frames.append(decoded.to_arrow() if decoded is not None else pa.nulls(1, DECODED_FRAMES_TYPE))
        if keep_source_bytes:
            rejected = decoded is None
            if not rejected and rejection_block is not None and row["filter_results"]:
                rejected = (
                    decide(FilterResult.from_column(row["filter_results"]), rejection_block).outcome
                    is FilterOutcome.REJECT
                )
            null_source_bytes.append(rejected)
    table = pa.Table.from_pylist(rows, schema=_DECODED_SOURCE_METADATA_SCHEMA).append_column(
        pa.field("decoded_frames", DECODED_FRAMES_TYPE),
        pa.chunked_array(packed_frames, type=DECODED_FRAMES_TYPE),
    )
    for config in block.gpu_filters() if block is not None else ():
        packed = [
            frames.to_arrow()
            if (frames := source_frames.get(config.name)) is not None
            else pa.nulls(1, GPU_FRAMES_TYPE)
            for source_frames in gpu_frames
        ]
        table = table.append_column(
            pa.field(frames_column(config.name), GPU_FRAMES_TYPE),
            pa.chunked_array(packed, type=GPU_FRAMES_TYPE),
        )
    table = _append_optional_fanout_resume(table, batch)
    if keep_source_bytes:
        table = table.append_column(
            SOURCE_BYTES_FIELD,
            null_selected_rows(batch["media_bytes"].cast(SOURCE_BYTES_FIELD.type), null_source_bytes),
        )
    return table


def scene_spans(
    transitions: npt.NDArray[np.bool_],
    timestamps_ns: npt.NDArray[np.int64],
    *,
    duration_ns: int,
    source_frame_rate: float,
    split: TransNetV2Config,
) -> tuple[Span, ...]:
    """Exclude transition runs, tile long scenes, and discard scenes/tails below the minimum."""
    if (
        not len(timestamps_ns)
        or len(transitions) != len(timestamps_ns)
        or timestamps_ns[0] != 0
        or np.any(np.diff(timestamps_ns) <= 0)
        or timestamps_ns[-1] >= duration_ns
    ):
        msg = "Decoded frame timestamps do not fit the source video timeline"
        raise InvalidMediaError(msg)
    # False sentinels close the first and final non-transition runs, including
    # an entirely transition-free source. An all-transition source has no spans.
    scenes = np.concatenate(([False], ~transitions, [False]))
    starts = np.flatnonzero(~scenes[:-1] & scenes[1:])
    ends = np.flatnonzero(scenes[:-1] & ~scenes[1:])
    maximum = seconds_to_nanoseconds(split.max_duration_s)
    minimum = seconds_to_nanoseconds(split.min_duration_s)
    # A probed duration may count from container zero or extend one frame past
    # the packets, so it is only an upper cap. last_frame_end_ns derives the
    # final scene end from the last decoded frame and applies that cap. Within
    # scene planning, source_frame_rate supplies only that helper's single-frame
    # fallback; decoded timestamps define variable-rate scenes.
    final_end_ns = last_frame_end_ns(
        timestamps_ns,
        duration_ns=duration_ns,
        source_frame_rate=source_frame_rate,
    )
    spans: list[Span] = []
    for start, end in zip(starts, ends, strict=True):
        start_ns = int(timestamps_ns[start])
        end_ns = final_end_ns if end == len(timestamps_ns) else int(timestamps_ns[end])
        spans.extend(
            Span(start_ns + span.start_ns, start_ns + span.end_ns)
            for span in fixed_stride_spans(
                end_ns - start_ns, duration_ns=maximum, stride_ns=maximum, min_duration_ns=minimum
            )
        )
    return tuple(spans)


def _read_frame_row(chunk: pa.Array, offset: int) -> DecodedFrames | None:
    """Read one chunk-local row without materializing its pixel bytes."""
    return next(DecodedFrames.from_arrow(pa.chunked_array([chunk.slice(offset, 1)])))


class TransNetV2Planner:
    """Keep one model resident; NVDEC also decodes sources on the actor's GPU."""

    def __init__(
        self,
        *,
        split: TransNetV2Config,
        execution: ExecutionConfig,
        block: FilterBlockConfig | None = None,
        keep_source_bytes: bool = False,
    ) -> None:
        """Validate staged weights and initialize each new GPU actor independently."""
        from cosmos_curator.models.transnetv2 import load_transnetv2_model  # noqa: PLC0415

        self._split = split
        self._execution = execution
        self._block = block
        self._keep_source_bytes = keep_source_bytes
        self._model = load_transnetv2_model(validate_weights())

    def __call__(self, batch: pa.Table) -> pa.Table:
        """Return one typed terminal result per source, optionally keeping non-empty plans' ``source_bytes``."""
        if self._split.decoder == "nvdec":
            results = [self._plan(row) for row in _downloaded_sources(batch)]
            source_bytes_column = batch["media_bytes"] if self._keep_source_bytes else None
        else:
            source_bytes_column = None
            if self._keep_source_bytes:
                if SOURCE_BYTES_COLUMN not in batch.schema.names:
                    msg = f"TransNetV2Planner with keep_source_bytes=True requires column {SOURCE_BYTES_COLUMN!r}"
                    raise ValueError(msg)
                source_bytes_column = batch[SOURCE_BYTES_COLUMN]
            # Project out pixels and raw payloads before conversion. Walk chunk coordinates once so
            # the planner can read accepted rows without rescanning preceding chunks.
            drop = ["decoded_frames"]
            if SOURCE_BYTES_COLUMN in batch.schema.names:
                drop.append(SOURCE_BYTES_COLUMN)
            if FANOUT_RESUME_COLUMN in batch.schema.names:
                drop.append(FANOUT_RESUME_COLUMN)
            rows = batch.drop_columns(drop).to_pylist()
            frame_rows = ((chunk, offset) for chunk in batch["decoded_frames"].chunks for offset in range(len(chunk)))
            results = [self._plan(row, frame_row=frame_row) for row, frame_row in zip(rows, frame_rows, strict=True)]
        table = pa.Table.from_pylist(results, schema=SOURCE_SCHEMA)
        table = _append_optional_fanout_resume(table, batch)
        if source_bytes_column is not None:
            # Errors, gate/filter rejections, and empty plans all have no spans.
            null_mask = [not result["spans"] for result in results]
            table = table.append_column(
                SOURCE_BYTES_FIELD,
                null_selected_rows(source_bytes_column.cast(SOURCE_BYTES_FIELD.type), null_mask),
            )
        return table

    def _plan(
        self,
        row: dict[str, Any],
        *,
        frame_row: tuple[pa.Array, int] | None = None,
    ) -> dict[str, Any]:
        decoded = None
        if self._split.decoder == "nvdec":
            # Config validation refuses source gates and frame filters with NVDEC.
            row, decoded = _decode_source(row, self._execution, gates=None, nvdec=True)
        if row["error_stage"] is not None:
            return error_result(row, error_stage=row["error_stage"], error_message=row["error_message"])
        if row["rejection_reason"] is not None:
            return rejected_result(row, reason=row["rejection_reason"])
        if self._block is not None:
            decision = decide(FilterResult.from_column(row["filter_results"]), self._block)
            match decision.outcome:
                case FilterOutcome.ACCEPT:
                    pass
                case FilterOutcome.REJECT:
                    assert decision.rejection is not None
                    return rejected_result(row, reason=str(decision.rejection))
                case FilterOutcome.UNDETERMINED:
                    msg = "Every frame filter stage has run, yet the filter outcome is undetermined"
                    raise RuntimeError(msg)
                case _:
                    assert_never(decision.outcome)
        decoded = _read_frame_row(*frame_row) if frame_row is not None else decoded
        if decoded is None:
            msg = "A source accepted for TransNetV2 inference must have decoded frames"
            raise RuntimeError(msg)
        try:
            transitions = predict_transitions(
                self._model,
                decoded.frames,
                threshold=self._split.threshold,
                window_batch_size=self._execution.transnetv2.window_batch_size,
            )
            spans = scene_spans(
                transitions,
                decoded.pts_ns,
                duration_ns=row["source_duration_ns"],
                source_frame_rate=row["source_frame_rate"],
                split=self._split,
            )
        except MediaError as exc:
            return error_result(row, error_stage="source-decode", error_message=str(exc)) | {
                "filter_results": row["filter_results"]
            }
        return source_result(row, spans)


def source_media_fetch(execution: ExecutionConfig) -> MediaFetch:
    """Keep unusable sources as outcomes and allow an interrupted run to raise its read limit."""
    return MediaFetch(
        uri_column="source_uri",
        max_bytes=execution.source_max_bytes,
        on_object_error="record",
        storage_profile=execution.storage_profile,
        max_attempts=execution.media_attempts,
        concurrency=execution.media_concurrency,
    )


def plan(
    sources: ray.data.Dataset,
    config: ResolvedVideoCutConfig,
    *,
    selected_sources: int,
    keep_source_bytes: bool = False,
) -> ray.data.Dataset:
    """Download, filter, decode, and plan each selected source with bounded model pools."""
    split = config.split
    assert isinstance(split, TransNetV2Config)
    validate_weights()
    if config.source_filters is not None:
        for filter_config in config.source_filters.filters:
            build_filter(filter_config).preflight()
    # Ray Data reserves an even slice of half the cluster for every operator, including the
    # checkpoint writer's repartition and write steps, which never use more than a CPU. Decoding
    # needs nearly every CPU, so operators share one pool beyond the resources of a single task.
    sources.context.op_resource_reservation_ratio = 0.0
    downloaded = source_media_fetch(config.execution).apply(sources)
    execution = config.execution.transnetv2
    decoded = downloaded
    block = config.source_filters
    inference_memory_gib = execution.inference_memory_gib
    if split.decoder == "pyav":
        decode_memory = int(execution.memory_gib * 1024**3)
        if block is not None and block.gpu_filters():
            # ResolvedVideoCutConfig._decode_features_fit_the_split guarantees both values.
            assert config.source_gates is not None
            assert config.source_gates.max_duration_ns is not None
            decode_memory += block.max_gpu_prepared_bytes(config.source_gates.max_duration_ns)
        decode_fn_kwargs: dict[str, Any] = {
            "execution": config.execution,
            "gates": config.source_gates,
            "block": block,
        }
        if keep_source_bytes:
            decode_fn_kwargs["keep_source_bytes"] = True
        decoded = downloaded.map_batches(
            cast("Any", decode_sources),
            fn_kwargs=decode_fn_kwargs,
            batch_size=1,
            batch_format="pyarrow",
            num_cpus=execution.cpus,
            num_gpus=0,
            memory=decode_memory,
            max_retries=3,
        )
    else:
        # NVDEC and inference share a GPU actor; account for both host-memory needs.
        inference_memory_gib += execution.memory_gib
    # One actor stage per GPU plugin isolates its process, retries, resources,
    # and Ray operator. The model-copy and object-store-hop costs, plus the
    # alternatives, are documented in the filters design's "Stage topology".
    for filter_config in block.gpu_filters() if block is not None else ():
        stage_execution = config.execution.source_filters.get(
            filter_config.name,
            FrameFilterStageExecutionConfig(),
        )
        decoded = decoded.map_batches(
            FrameFilterStage,
            fn_constructor_kwargs={
                "filter_config": filter_config,
                "block": block,
                "batch_size": stage_execution.batch_size,
            },
            batch_size=1,
            batch_format="pyarrow",
            compute=ray.data.ActorPoolStrategy(
                min_size=1,
                max_size=actor_pool_ceiling(
                    stage_execution.concurrency,
                    rows=selected_sources,
                    batch_size=1,
                ),
                # Admit one queued source so Ray can prefetch its prepared frames
                # while the actor evaluates the current source.
                max_tasks_in_flight_per_actor=2,
            ),
            num_cpus=stage_execution.cpus,
            num_gpus=stage_execution.gpus,
            # Prepared frames remain zero-copy object-store views and are
            # charged to decode, so this reservation is actor base memory.
            memory=int(stage_execution.memory_gib * 1024**3),
            # The second admitted task overlaps input fetching, not model calls.
            max_concurrency=1,
            runtime_env=ray_data_gpu_runtime_env("default"),
        )
    planner_kwargs: dict[str, Any] = {"split": split, "execution": config.execution, "block": block}
    if keep_source_bytes:
        planner_kwargs["keep_source_bytes"] = True
    return decoded.map_batches(
        TransNetV2Planner,
        fn_constructor_kwargs=planner_kwargs,
        batch_size=1,
        batch_format="pyarrow",
        # Admit a second source so Ray can prefetch its frames while the first is inferred.
        # configure_download_actor_autoscaling keeps scale-up to one actor per decision for the whole plan.
        compute=ray.data.ActorPoolStrategy(
            min_size=1,
            max_size=actor_pool_ceiling(
                execution.inference_concurrency,
                rows=selected_sources,
                batch_size=1,
            ),
            max_tasks_in_flight_per_actor=2,
        ),
        num_cpus=execution.inference_cpus,
        num_gpus=execution.gpus,
        memory=int(inference_memory_gib * 1024**3),
        # The second admitted task overlaps input fetching, not model calls.
        max_concurrency=1,
        runtime_env=ray_data_gpu_runtime_env("default"),
    )
