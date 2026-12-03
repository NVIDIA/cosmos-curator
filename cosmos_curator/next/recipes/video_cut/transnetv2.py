# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TransNetV2 cutting: admitted downloads, source-local decoding, inference, and scene planning.

Download actors, each holding a ``curator_io`` slot, transfer encoded bytes to
CPU decode tasks. Small RGB frames, timestamps, and probed media fields then
flow through Ray to model actors that emit the common source-result schema.
With the NVDEC backend, decoding and inference share a GPU actor instead. All
persistent progress belongs to the shared source checkpoints and append
publication.
"""

import math
from collections import deque
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import av
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import ray
from av.video.reformatter import VideoReformatter

from cosmos_curator.core.utils.pixi_runtime_envs import ray_data_gpu_runtime_env
from cosmos_curator.models.registry import resolve_registered_model
from cosmos_curator.models.transnetv2 import predict_transitions
from cosmos_curator.next.core.ray_autoscaling import actor_pool_ceiling
from cosmos_curator.next.media.failures import InvalidMediaError, MediaError
from cosmos_curator.next.media.fetch import MediaFetch
from cosmos_curator.next.media.ffmpeg import probe_video_path
from cosmos_curator.next.media.spans import Span, fixed_stride_spans, seconds_to_nanoseconds
from cosmos_curator.next.recipes.video_cut.config import ExecutionConfig, ResolvedVideoCutConfig, TransNetV2Config
from cosmos_curator.next.recipes.video_cut.contracts import (
    MEDIA_FIELDS,
    SOURCE_IDENTITY_FIELDS,
    SOURCE_SCHEMA,
    error_details,
    error_result,
    media_fields,
    source_result,
)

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

# Transient, Arrow-native transport between CPU tasks and GPU actors. Packed RGB
# bytes avoid nested Python pixel lists and support different source frame counts.
_DECODED_SOURCE_SCHEMA = pa.schema(
    [
        *SOURCE_IDENTITY_FIELDS,
        *MEDIA_FIELDS,
        pa.field("frame_bytes", pa.large_binary(), nullable=False),
        pa.field("timestamps_ns", pa.large_list(pa.int64()), nullable=False),
        SOURCE_SCHEMA.field("error_stage"),
        SOURCE_SCHEMA.field("error_message"),
    ]
)


def validate_weights() -> Path:
    """Require the registered runtime checkpoint; staging owns its revision and integrity."""
    path = resolve_registered_model("transnetv2").runtime_model_dir / "transnetv2-pytorch-weights.pth"
    if not path.is_file():
        msg = f"TransNetV2 checkpoint file is not staged at {path}"
        raise FileNotFoundError(msg)
    return path


def normalize_frame_timestamps(timestamps_ns: list[int]) -> npt.NDArray[np.int64]:
    """Validate decoded timestamps and normalize them to the first frame."""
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


def decode_frames(path: Path, *, threads: int) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.int64]]:
    """Decode the first video stream at native cadence, retaining relative frame PTS.

    With several decoder threads, a helper thread resizes frames in order so this
    thread keeps the decoder fed; PyAV releases the GIL while scaling.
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
            stream.thread_type = "AUTO"
            stream.codec_context.thread_count = threads
            pending: deque[Future[npt.NDArray[np.uint8]]] = deque()
            for frame in container.decode(stream):
                if frame.pts is None or frame.time_base is None:
                    msg = "Decoded video frame has no presentation timestamp"
                    raise InvalidMediaError(msg)
                timestamps.append(round(frame.pts * frame.time_base * 1_000_000_000))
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
    return np.stack(frames), times


def _decode_source(row: dict[str, Any], execution: ExecutionConfig, *, nvdec: bool = False) -> dict[str, Any]:
    result = {
        "source_id": row["source_id"],
        "source_uri": row["source_uri"],
        "frame_bytes": b"",
        "timestamps_ns": [],
        "error_stage": None,
        "error_message": None,
    }
    if row["media_error"] is not None:
        return result | error_details("source-read", row["media_error"]["message"])
    error_stage = "source-probe"
    try:
        with TemporaryDirectory(prefix="curator_transnetv2_") as directory:
            path = Path(directory) / "source.mp4"
            path.write_bytes(row.pop("media_bytes"))
            media = media_fields(probe_video_path(path, timeout_s=execution.probe_timeout_s), path.stat().st_size)
            error_stage = "source-decode"
            if nvdec:
                from cosmos_curator.next.recipes.video_cut.transnetv2_nvdec import decode_frames_nvdec  # noqa: PLC0415

                frames, timestamps = decode_frames_nvdec(path)
            else:
                threads = decoder_threads(execution.transnetv2.cpus, media)
                frames, timestamps = decode_frames(path, threads=threads)
    except MediaError as exc:
        return result | error_details(error_stage, str(exc))
    return result | media | {"frame_bytes": frames.tobytes(), "timestamps_ns": timestamps.tolist()}


def decode_sources(batch: pa.Table, *, execution: ExecutionConfig) -> pa.Table:
    """Probe and decode on CPUs, dropping encoded payloads before the GPU boundary."""
    return pa.Table.from_pylist(
        [_decode_source(row, execution) for row in batch.to_pylist()], schema=_DECODED_SOURCE_SCHEMA
    )


def scene_spans(
    transitions: npt.NDArray[np.bool_],
    timestamps_ns: npt.NDArray[np.int64],
    *,
    duration_ns: int,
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
    spans: list[Span] = []
    for start, end in zip(starts, ends, strict=True):
        start_ns = int(timestamps_ns[start])
        end_ns = duration_ns if end == len(timestamps_ns) else int(timestamps_ns[end])
        spans.extend(
            Span(start_ns + span.start_ns, start_ns + span.end_ns)
            for span in fixed_stride_spans(
                end_ns - start_ns, duration_ns=maximum, stride_ns=maximum, min_duration_ns=minimum
            )
        )
    return tuple(spans)


class TransNetV2Planner:
    """Keep one model resident; NVDEC also decodes sources on the actor's GPU."""

    def __init__(self, *, split: TransNetV2Config, execution: ExecutionConfig) -> None:
        """Validate staged weights and initialize each new GPU actor independently."""
        from cosmos_curator.models.transnetv2 import load_transnetv2_model  # noqa: PLC0415

        self._split = split
        self._execution = execution
        self._model = load_transnetv2_model(validate_weights())

    def __call__(self, batch: pa.Table) -> pa.Table:
        """Return exactly one typed terminal result per source, without media payloads."""
        return pa.Table.from_pylist([self._plan(row) for row in batch.to_pylist()], schema=SOURCE_SCHEMA)

    def _plan(self, row: dict[str, Any]) -> dict[str, Any]:
        if self._split.decoder == "nvdec":
            row = _decode_source(row, self._execution, nvdec=True)
        if row["error_stage"] is not None:
            return error_result(row, error_stage=row["error_stage"], error_message=row["error_message"])
        frames = np.frombuffer(row.pop("frame_bytes"), dtype=np.uint8).reshape(-1, _HEIGHT, _WIDTH, 3)
        timestamps = np.asarray(row["timestamps_ns"], dtype=np.int64)
        try:
            transitions = predict_transitions(
                self._model,
                frames,
                threshold=self._split.threshold,
                window_batch_size=self._execution.transnetv2.window_batch_size,
            )
            spans = scene_spans(transitions, timestamps, duration_ns=row["source_duration_ns"], split=self._split)
        except MediaError as exc:
            return error_result(row, error_stage="source-decode", error_message=str(exc))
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


def plan(sources: ray.data.Dataset, config: ResolvedVideoCutConfig, *, selected_sources: int) -> ray.data.Dataset:
    """Download, decode, and plan each selected source with a bounded inference pool."""
    split = config.split
    assert isinstance(split, TransNetV2Config)
    validate_weights()
    # Ray Data reserves an even slice of half the cluster for every operator, including the
    # checkpoint writer's repartition and write steps, which never use more than a CPU. Decoding
    # needs nearly every CPU, so operators share one pool beyond the resources of a single task.
    sources.context.op_resource_reservation_ratio = 0.0
    downloaded = source_media_fetch(config.execution).apply(sources)
    execution = config.execution.transnetv2
    decoded = downloaded
    inference_memory_gib = execution.inference_memory_gib
    if split.decoder == "pyav":
        decoded = downloaded.map_batches(
            cast("Any", decode_sources),
            fn_kwargs={"execution": config.execution},
            batch_size=1,
            batch_format="pyarrow",
            num_cpus=execution.cpus,
            num_gpus=0,
            memory=int(execution.memory_gib * 1024**3),
            max_retries=3,
        )
    else:
        # NVDEC and inference share a GPU actor; account for both host-memory needs.
        inference_memory_gib += execution.memory_gib
    return decoded.map_batches(
        TransNetV2Planner,
        fn_constructor_kwargs={"split": split, "execution": config.execution},
        batch_size=1,
        batch_format="pyarrow",
        # A second source waits at each actor, so its frames arrive while the first is
        # inferred; backlog and resources grow the pool within its work-sized ceiling.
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
        max_concurrency=1,
        runtime_env=ray_data_gpu_runtime_env("default"),
    )
