# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Video utilities for the sensor library.

Given stream timestamps / keyframes / decoder state, these utilities decode
frames at the requested timestamps.
"""

import os
import time
import weakref
from collections.abc import Callable, Generator, Iterator
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from typing import (
    Any,
    BinaryIO,
    Protocol,
    Self,
    cast,
    overload,
)

import attrs
import av
import numpy as np
import numpy.typing as npt
from av.container import InputContainer
from av.video.codeccontext import VideoCodecContext
from loguru import logger

from cosmos_curator.core.sensors.data.camera_data import MotionVectorData, MotionVectorFrameData
from cosmos_curator.core.sensors.data.mp4 import Mp4FrameIndex, Mp4Metadata
from cosmos_curator.core.sensors.data.video import VideoIndex, VideoMetadata, VideoProbe
from cosmos_curator.core.sensors.mp4.box_layout import boxes_only_stream
from cosmos_curator.core.sensors.mp4.box_locate import get_moov_full_walk
from cosmos_curator.core.sensors.mp4.errors import UnindexableVideoError
from cosmos_curator.core.sensors.types.types import DataSource, VideoIndexCreationMethod
from cosmos_curator.core.sensors.utils.io import open_data_source
from cosmos_curator.core.sensors.utils.validation import require_1d

type DecodePlan = list[tuple[int, list[tuple[int, int]]]]
type DecodeResult = tuple[npt.NDArray[np.uint8], MotionVectorData | None]

_VALID_THREAD_TYPES = {"NONE", "FRAME", "SLICE", "AUTO"}
_CPU_OUTPUT_FORMATS: dict[str, tuple[np.dtype[np.uint8], int]] = {
    "rgb24": (np.dtype(np.uint8), 3),
}


@attrs.define(frozen=True)
class VideoDecodeConfig:
    """Base class for video decoder backend configuration."""


@attrs.define(frozen=True)
class CpuVideoDecodeConfig(VideoDecodeConfig):
    """Configuration for the CPU video decoder backend."""

    thread_type: str = "AUTO"
    thread_count: int = 4
    dest_format: str = "rgb24"
    export_mvs: bool = False

    def __attrs_post_init__(self) -> None:
        """Validate CPU decoder threading parameters."""
        if self.thread_type not in _VALID_THREAD_TYPES:
            msg = f"thread_type must be one of {sorted(_VALID_THREAD_TYPES)}, got {self.thread_type!r}"
            raise ValueError(msg)
        if self.thread_count < 0:
            msg = f"thread_count must be non-negative, got {self.thread_count}"
            raise ValueError(msg)
        if self.dest_format not in _CPU_OUTPUT_FORMATS:
            msg = f"unsupported dest_format {self.dest_format!r}"
            raise ValueError(msg)

    @property
    def dest_dtype(self) -> np.dtype[np.uint8]:
        """Return the NumPy dtype for ``dest_format``."""
        return _CPU_OUTPUT_FORMATS[self.dest_format][0]

    @property
    def channels(self) -> int:
        """Return the number of output channels for ``dest_format``."""
        return _CPU_OUTPUT_FORMATS[self.dest_format][1]


@attrs.define(frozen=True)
class GpuVideoDecodeConfig(VideoDecodeConfig):
    """Configuration for the GPU video decoder backend."""


DEFAULT_VIDEO_DECODE_CONFIG = CpuVideoDecodeConfig()


class VideoDecoder(Protocol):
    """Decoder interface for exact frame extraction from a video stream."""

    @property
    def time_base(self) -> Fraction:
        """Return the stream time base for the opened decoder session."""

    def decode(self, decode_plan: DecodePlan) -> DecodeResult:
        """Decode frames described by ``decode_plan``."""


class CpuVideoDecoder:
    """CPU implementation of exact frame extraction for one opened video stream."""

    def __init__(
        self,
        container: InputContainer,
        stream: av.video.stream.VideoStream,
        config: CpuVideoDecodeConfig | None = None,
        stats: dict[str, float] | None = None,
    ) -> None:
        """Initialize the decoder for one already-opened video stream.

        Preferred method for creating a decoder is via the :meth:`open`
        class method.

        Args:
            container: The PyAV container containing the video stream.
            stream: The PyAV video stream to decode.
            config: The configuration for the decoder.
            stats: Optional dict for benchmarking instrumentation.

        Raises:
            ValueError: If the selected video stream has no ``time_base``.

        """
        if not stream.time_base:
            msg = "Time base is None for the opened video stream"
            raise ValueError(msg)
        self.container = container
        self.stream = stream
        self._time_base = Fraction(stream.time_base.numerator, stream.time_base.denominator)
        self.config = config or CpuVideoDecodeConfig()
        self.stats = stats
        self.stream.thread_type = self.config.thread_type
        self.stream.thread_count = self.config.thread_count
        if self.config.export_mvs:
            self.stream.codec_context.flags2 |= av.codec.context.Flags2.export_mvs
        self.last_decoded_pts: int | None = None

    @property
    def time_base(self) -> Fraction:
        """Return the stream time base for the opened decoder session."""
        return self._time_base

    @classmethod
    @contextmanager
    def open(
        cls,
        source: DataSource,
        stream_idx: int = 0,
        config: CpuVideoDecodeConfig | None = None,
        stats: dict[str, float] | None = None,
    ) -> Generator[Self]:
        """Open a CPU decoder session that owns the underlying video source.

        The returned session owns the source/container/stream lifetime for the
        duration of the context manager and exposes the validated stream
        ``time_base`` through ``decoder.time_base``.

        Args:
            source: Video data source to decode. See
                :data:`cosmos_curator.core.sensors.types.types.DataSource`.
                Cloud-backed inputs must be wrapped as a
                :class:`io.BufferedIOBase` by the caller.
            stream_idx: PyAV index of the video stream to decode, usually 0.
            config: Optional CPU decoder configuration. Defaults to
                :class:`CpuVideoDecodeConfig` with FFmpeg-controlled threading.
            stats: Optional dict for benchmarking instrumentation. When
                provided, ``t_seek`` (seek + flush_buffers wall time),
                ``t_convert`` (``to_ndarray`` wall time), ``t_copy``
                (output-buffer write time), and ``frames_decoded`` are
                accumulated. Pass ``None`` (default) in production.

        Yields:
            An open :class:`CpuVideoDecoder` session ready for repeated
            :meth:`decode` calls.

        Raises:
            ValueError: If the selected video stream has no ``time_base``.

        """
        with (
            open_data_source(source, mode="rb") as stream,
            open_video_container(stream, stream_idx=stream_idx) as (container, video_stream),
        ):
            yield cls(container, video_stream, config, stats)

    def _accumulate_stat(self, key: str, delta: float) -> None:
        """Add ``delta`` to ``stats[key]`` if instrumentation is enabled."""
        if self.stats is not None:
            self.stats[key] = self.stats.get(key, 0.0) + delta

    def _increment_frames_decoded(self) -> None:
        """Increment the decoded-frame counter if instrumentation is enabled."""
        if self.stats is not None:
            self.stats["frames_decoded"] = self.stats.get("frames_decoded", 0) + 1

    def _seek_and_flush(self, kf_pts_stream: int) -> None:
        """Seek to one governing keyframe and flush decoder state."""
        t0 = time.perf_counter()
        self.container.seek(kf_pts_stream, stream=self.stream)
        self.stream.codec_context.flush_buffers()
        self._accumulate_stat("t_seek", time.perf_counter() - t0)

    def _validate_monotonic_frame_pts(self, frame_pts: int, kf_pts_stream: int) -> None:
        """Ensure decoded frame PTS values stay strictly increasing within a single seek/GOP decode.

        The baseline (``last_decoded_pts``) is reset per group in
        :meth:`_decode_group`, so this only guards monotonicity *within* one
        seek -- not across re-seeks, where the decoder legitimately re-emits
        earlier frames (see the open-GOP note there).
        """
        if self.last_decoded_pts is not None and frame_pts <= self.last_decoded_pts:
            msg = (
                f"Non-monotonic frame pts={frame_pts} decoded after {self.last_decoded_pts} "
                f"(GOP kf_pts_stream={kf_pts_stream}) — "
                "decoder output regressed in presentation order within a single seek. "
                "This indicates a malformed video stream or a decoder bug."
            )
            raise RuntimeError(msg)
        self.last_decoded_pts = frame_pts

    def _copy_decoded_frame(
        self,
        dest: npt.NDArray[np.uint8],
        dest_idx: int,
        frame: av.VideoFrame,
        current_count: int,
    ) -> int:
        """Convert one decoded frame to rgb24 and copy it into the output buffer."""
        t0 = time.perf_counter()
        arr = frame.to_ndarray(format=self.config.dest_format)
        self._accumulate_stat("t_convert", time.perf_counter() - t0)

        t0 = time.perf_counter()
        if current_count == 1:
            dest[dest_idx] = arr
        else:
            dest[dest_idx : dest_idx + current_count] = np.broadcast_to(
                arr, (current_count, self.stream.height, self.stream.width, self.config.channels)
            )
        self._accumulate_stat("t_copy", time.perf_counter() - t0)
        return dest_idx + current_count

    @staticmethod
    def _motion_vector_frame_from_video_frame(frame: av.VideoFrame) -> MotionVectorFrameData:
        """Convert PyAV motion-vector side data into the sensor data model."""
        for side_data in frame.side_data.values():
            if side_data.type != av.sidedata.sidedata.Type.MOTION_VECTORS:  # type: ignore[attr-defined]
                continue

            raw_motion_vectors = side_data.to_ndarray()  # type: ignore[attr-defined]
            field_names = raw_motion_vectors.dtype.names
            if field_names is None:
                msg = "PyAV motion-vector side data did not expose structured fields"
                raise ValueError(msg)

            return MotionVectorFrameData(
                source=np.asarray(raw_motion_vectors["source"], dtype=np.int32),
                w=np.asarray(raw_motion_vectors["w"], dtype=np.int32),
                h=np.asarray(raw_motion_vectors["h"], dtype=np.int32),
                src_x=np.asarray(raw_motion_vectors["src_x"], dtype=np.int32),
                src_y=np.asarray(raw_motion_vectors["src_y"], dtype=np.int32),
                dst_x=np.asarray(raw_motion_vectors["dst_x"], dtype=np.int32),
                dst_y=np.asarray(raw_motion_vectors["dst_y"], dtype=np.int32),
                flags=np.asarray(raw_motion_vectors["flags"], dtype=np.int64),
                motion_x=np.asarray(raw_motion_vectors["motion_x"], dtype=np.int32),
                motion_y=np.asarray(raw_motion_vectors["motion_y"], dtype=np.int32),
                motion_scale=np.asarray(raw_motion_vectors["motion_scale"], dtype=np.int32),
            )

        return MotionVectorFrameData.empty()

    def _decode_group(
        self,
        dest: npt.NDArray[np.uint8],
        dest_idx: int,
        kf_pts_stream: int,
        group_targets: list[tuple[int, int]],
        motion_vector_frames: list[MotionVectorFrameData] | None = None,
    ) -> int:
        """Decode one GOP-worth of target frames after seeking to its keyframe."""
        self._seek_and_flush(kf_pts_stream)
        # The seek may legitimately land on an earlier sync sample than the
        # requested keyframe: MP4 marks only true sync samples (stss) as
        # seekable, but open-GOP streams flag non-IDR I-frames as keyframes too.
        # The decoder then re-emits frames from before the previous group, so
        # PTS only needs to be monotonic within this single decode, not across
        # groups. Reset the baseline per seek to avoid a false regression.
        self.last_decoded_pts = None

        target_idx = 0
        for packet in self.container.demux(self.stream):
            try:
                frames_in_packet = list(packet.decode())
            except av.error.EOFError:
                break

            for frame in frames_in_packet:
                if frame.pts is None:
                    continue

                self._validate_monotonic_frame_pts(frame.pts, kf_pts_stream)
                self._increment_frames_decoded()

                if target_idx >= len(group_targets) or frame.pts != group_targets[target_idx][0]:
                    continue

                current_count = group_targets[target_idx][1]
                if self.config.export_mvs and motion_vector_frames is not None:
                    motion_vector_frame = self._motion_vector_frame_from_video_frame(frame)
                    motion_vector_frames.extend([motion_vector_frame] * current_count)

                dest_idx = self._copy_decoded_frame(dest, dest_idx, frame, current_count)
                target_idx += 1
                if target_idx >= len(group_targets):
                    return dest_idx

            if packet.size == 0:
                break

        if target_idx < len(group_targets):
            missing = [pts for pts, _ in group_targets[target_idx:]]
            msg = (
                f"GOP kf_pts_stream={kf_pts_stream}: {len(missing)} target(s) not found in "
                f"decoded frames — container index may not match packet stream. "
                f"Missing pts_stream: {missing[:5]}{'...' if len(missing) > 5 else ''}"  # noqa: PLR2004
            )
            raise ValueError(msg)
        return dest_idx

    def decode(self, decode_plan: DecodePlan) -> DecodeResult:
        """Decode the exact frame for each target timestamp in ``decode_plan``.

        For each ``(kf_pts_stream, group)`` entry in ``decode_plan``:

        - Seeks to ``kf_pts_stream`` (stream-native pts, no conversion needed).
        - Flushes the codec buffer.
        - Decodes forward. When a frame whose PTS exactly matches a target is
          reached, copies it to the output and advances to the next target.
        - Breaks out of demux as soon as all targets in the group are resolved,
          avoiding reading the rest of that GOP from disk.

        Every target PTS must be an exact frame PTS from the container index.
        Since callers build targets from ``VideoIndex.pts_stream``, this is
        always true. All comparisons are done in stream-native pts units to
        avoid the lossy ns↔stream_pts round-trip (which causes precision errors
        for fps-rate time_bases such as ``Fraction(1, 30)``).

        Across GOP boundaries, this implementation assumes decoded frame PTS
        values remain strictly increasing after each seek. If decoder output
        regresses or re-emits earlier presentation timestamps at a GOP seam,
        that is treated as malformed stream data or unsupported seek behavior
        and raises ``RuntimeError``.

        Args:
            decode_plan: List of ``(kf_pts_stream, group)`` as returned by
                :func:`make_decode_plan`. Each group is a list of
                ``(pts_stream, count)`` pairs, all in stream time_base units.

        Returns:
            Tuple of ``(frames, motion_vectors)``. ``frames`` is a fresh
            ``uint8`` array of shape ``(total_count, height, width, 3)`` in
            rgb24 order. ``motion_vectors`` is ``None`` unless
            ``CpuVideoDecodeConfig.export_mvs`` is enabled, in which case it
            contains one aligned per-frame payload per decoded RGB frame.

            ``total_count = sum(count for _, group in decode_plan for _, count in group)``.

        Raises:
            RuntimeError: If decoded frame PTS values are duplicated or move
                backward. This usually indicates a bug in the seek/decode plan
                logic, but can also occur when the container index or decoded
                stream timestamps are malformed.
            ValueError: If a target PTS in the plan was not found in the
                decoded frames (container index / packet stream mismatch).

        """
        total_count = sum(count for _, group in decode_plan for _, count in group)
        frames_np = np.empty(
            (total_count, self.stream.height, self.stream.width, self.config.channels), dtype=self.config.dest_dtype
        )
        frames_np_idx = 0
        self.last_decoded_pts = None
        motion_vector_frames: list[MotionVectorFrameData] | None = [] if self.config.export_mvs else None
        for kf_pts_stream, group in decode_plan:
            frames_np_idx = self._decode_group(frames_np, frames_np_idx, kf_pts_stream, group, motion_vector_frames)

        if frames_np_idx != total_count:
            msg = (
                f"Decode produced {frames_np_idx} frame slots but expected {total_count} — "
                "internal accounting error (bug in decode logic)."
            )
            raise RuntimeError(msg)

        motion_vectors = (
            None
            if motion_vector_frames is None
            else MotionVectorData(
                frames=motion_vector_frames,  # type: ignore[arg-type]  # attrs converter stores an immutable tuple
            )
        )
        return frames_np, motion_vectors


class GpuVideoDecoder:
    """GPU decoder placeholder for future exact frame extraction."""

    def __init__(
        self,
        container: InputContainer,
        stream: av.video.stream.VideoStream,
        config: GpuVideoDecodeConfig | None = None,
        stats: dict[str, float] | None = None,
    ) -> None:
        """Initialize the decoder for one already-opened video stream."""
        if not stream.time_base:
            msg = "Time base is None for the opened video stream"
            raise ValueError(msg)
        self.container = container
        self.stream = stream
        self._time_base = Fraction(stream.time_base.numerator, stream.time_base.denominator)
        self.config = config or GpuVideoDecodeConfig()
        self.stats = stats

    @property
    def time_base(self) -> Fraction:
        """Return the stream time base for the opened decoder session."""
        return self._time_base

    @classmethod
    @contextmanager
    def open(
        cls,
        source: DataSource,
        stream_idx: int = 0,
        config: GpuVideoDecodeConfig | None = None,
        stats: dict[str, float] | None = None,
    ) -> Generator["GpuVideoDecoder"]:
        """Open a decoder session that owns the underlying video source."""
        with (
            open_data_source(source, mode="rb") as stream,
            open_video_container(stream, stream_idx=stream_idx) as (container, video_stream),
        ):
            yield cls(container, video_stream, config, stats)

    def decode(self, decode_plan: DecodePlan) -> DecodeResult:
        """Decode the frame closest to each target timestamp using the GPU."""
        del decode_plan
        msg = "GPU decode mode not implemented"
        raise NotImplementedError(msg)


class HeaderIndexUnavailableError(ValueError):
    """Header-based packet indexing is unavailable for this stream."""


@overload
def pts_to_ns(pts: int, time_base: Fraction) -> int: ...


@overload
def pts_to_ns(pts: npt.NDArray[np.int64], time_base: Fraction) -> npt.NDArray[np.int64]: ...


def pts_to_ns(pts: int | npt.NDArray[np.int64], time_base: Fraction) -> int | npt.NDArray[np.int64]:
    """Convert a packet PTS value to nanoseconds (MCAP-compatible time base).

    Args:
        pts: packet PTS value in stream-native time_base units.
        time_base: time base of the video stream.

    Returns:
        PTS value in nanoseconds.

    """
    # time_base.denominator is guaranteed non-zero by the Fraction initializer.
    #
    # Overflow note: the intermediate product  pts * 1_000_000_000 * numerator
    # exceeds int64_max for pts > ~9.22e9 when numerator == 1 (e.g. H.264 at
    # 90 kHz overflows for recordings longer than ~28.5 hours).  The scalar
    # path is already safe because Python ints are arbitrary precision.  For
    # the array path we promote to object dtype (Python ints) for the
    # intermediate multiply then cast back, mirroring the i128 widening cast
    # used in Rust/C++:
    #
    # >>>  // Rust equivalent
    # >>>  fn pts_to_ns(pts: i64, numerator: i64, denominator: i64) -> i64 {
    # >>>      (pts as i128 * 1_000_000_000 * numerator as i128 / denominator as i128) as i64
    # >>>  }
    if isinstance(pts, np.ndarray):
        pts_wide = pts.astype(object)  # promotes each element to a Python int
        return (pts_wide * 1_000_000_000 * time_base.numerator // time_base.denominator).astype(pts.dtype)
    return int(pts * 1_000_000_000 * time_base.numerator // time_base.denominator)


def mp4_track_id(stream: av.stream.Stream) -> int:
    """Return *stream*'s MP4 track ID as the container stores it, an unsigned 32-bit integer.

    libav reads ``tkhd``'s track ID into a signed int, so IDs of 2**31 and above come back negative.
    """
    return stream.id & 0xFFFFFFFF


@contextmanager
def open_video_container(
    stream: BinaryIO,
    stream_idx: int = 0,
    video_format: str | None = None,
    options: dict[str, str] | None = None,
    *,
    track_id: int | None = None,
) -> Generator[tuple[InputContainer, av.video.stream.VideoStream]]:
    """Context manager for an already-open binary stream containing video data.

    This provides a common pattern for opening video containers and extracting
    one video stream. The caller retains ownership of the underlying binary stream.

    Args:
        stream: already-open binary stream containing video data. The caller
            retains ownership and is responsible for closing it.
        stream_idx: PyAv index of the video stream to decode, usually 0.
        video_format: Format of the video stream, like "mp4", "mkv", etc.
            None is probably best
        options: libavformat demuxer options, e.g. ``{"ignore_editlist": "1"}``.
        track_id: Native MP4 track ID to select instead of a video-stream position.

    Yields:
        Tuple of ``(container, video_stream)``.

    Example:
        with (
            video_path.open("rb") as stream:
            open_video_container(stream) as (container, video_stream)
        ):
            for packet in container.demux(video=0):
                if packet.pts is not None and video_stream.time_base is not None:
                    ts = float(packet.pts) * video_stream.time_base

    """
    # PyAV's ``av.open`` reads from the stream's current position rather than
    # from absolute 0. The sensor library's DataSource contract for
    # ``io.BufferedIOBase`` inputs is "use absolute offsets starting from 0";
    # we realise that here by seeking to 0 before handing the stream to PyAV.
    # ``open_data_source`` itself remains a thin pass-through (no seek / no
    # restore); positioning at the container origin is the responsibility of
    # the consumer wrapper (this function, for video, or the image sensor's
    # load helper for PIL).
    if stream.seekable():
        stream.seek(0)
    with av.open(stream, format=video_format, options=options) as container:
        container = cast("InputContainer", container)
        video_stream: av.video.stream.VideoStream | None
        if track_id is None:
            video_stream = container.streams.video[stream_idx]
        else:
            video_stream = next((video for video in container.streams.video if mp4_track_id(video) == track_id), None)
            if video_stream is None:
                msg = f"Video track ID {track_id} not found"
                raise ValueError(msg)
        yield container, video_stream


def _get_video_index_full_demux(
    container: InputContainer, stream_idx: int
) -> tuple[list[int], list[int], list[int], list[bool], list[bool]]:
    """Build packet lists by demuxing the stream (``VideoIndexCreationMethod.FULL_DEMUX``)."""
    offset: list[int] = []
    size: list[int] = []
    pts: list[int] = []
    is_keyframe: list[bool] = []
    is_discard: list[bool] = []

    for packet in container.demux(video=stream_idx):
        if packet.pts is None or packet.pos is None:
            continue

        pts.append(packet.pts)
        offset.append(packet.pos)
        size.append(packet.size)
        is_keyframe.append(packet.is_keyframe)
        is_discard.append(packet.is_discard)

    return offset, size, pts, is_keyframe, is_discard


def _get_video_index_from_header(
    video_stream: av.video.stream.VideoStream,
) -> tuple[list[int], list[int], list[int], list[bool], list[bool]]:
    """Build packet lists from header index entries (``VideoIndexCreationMethod.FROM_HEADER``).

    Raises:
        HeaderIndexUnavailableError: If the stream exposes no usable
            ``index_entries`` and callers should retry with full demux.

    """
    offset: list[int] = []
    size: list[int] = []
    pts: list[int] = []
    is_keyframe: list[bool] = []
    is_discard: list[bool] = []

    # PyAV exposes CFFI index entries at runtime; stubs omit ``index_entries``.
    # Note: PyAV did not provide index_entries until version 17.
    stream_index: Any = video_stream
    index_entries = getattr(stream_index, "index_entries", None)
    if index_entries is None:
        msg = "stream does not expose header index entries; retry with FULL_DEMUX"
        raise HeaderIndexUnavailableError(msg)

    for entry in index_entries:
        pts.append(entry.timestamp)
        offset.append(entry.pos)
        size.append(entry.size)
        is_keyframe.append(entry.is_keyframe)
        is_discard.append(entry.is_discard)

    if len(pts) == 0:
        msg = "stream header index is empty; retry with FULL_DEMUX"
        raise HeaderIndexUnavailableError(msg)

    return offset, size, pts, is_keyframe, is_discard


# Bounded packet prefix scanned to detect a ctts composition offset for AUTO.
# A composition offset, when present, manifests on the earliest packets, so a
# small prefix is enough; this keeps the FROM_HEADER fast path from degrading
# into a full demux. The bound is the residual gap the AUTO heuristic accepts:
# an offset that first appears only after this prefix is not detected.
#
# Two bounds apply, whichever is reached first. The packet count bounds how much
# of the timeline is examined; the byte budget bounds what examining it costs to
# fetch, which matters because mean packet size varies by orders of magnitude
# between sources. At a few KB per packet the count is reached first and the
# budget never binds, so short-packet streams keep the full 300-packet window.
# Without the budget, a 165 KB-per-packet camera stream pulls ~50 MB over the
# wire purely to decide that it may use the free header index.
_AUTO_COMPOSITION_PROBE_PACKETS = 300
_AUTO_COMPOSITION_PROBE_BYTES = 4 * 1024 * 1024


def _has_composition_offset(container: InputContainer, stream_idx: int) -> bool:
    """Return whether the stream's first packets carry a ctts composition offset.

    A composition offset means ``PTS = DTS + offset`` for some packets, so the
    DTS-based ``FROM_HEADER`` index would not match presentation order even when
    no B-frames are signaled. Detected by scanning a bounded prefix for any
    ``pts != dts``; packets missing either timestamp are not inspected, though
    they are still charged against the byte budget because demuxing them cost
    that much to fetch.

    The scan stops at :data:`_AUTO_COMPOSITION_PROBE_PACKETS` inspected packets or
    :data:`_AUTO_COMPOSITION_PROBE_BYTES` demuxed bytes, whichever comes first. The
    byte budget is checked after each packet rather than before, so the true
    ceiling is the budget plus one packet: a bound cannot be enforced on a packet
    whose size is only known once it has been read.
    """
    inspected = 0
    remaining = _AUTO_COMPOSITION_PROBE_BYTES
    for packet in container.demux(video=stream_idx):
        if packet.pts is not None and packet.dts is not None:
            if packet.pts != packet.dts:
                return True
            inspected += 1
        remaining -= packet.size
        if inspected >= _AUTO_COMPOSITION_PROBE_PACKETS or remaining <= 0:
            break
    return False


def _resolve_auto_index_method(
    container: InputContainer,
    video_stream: av.video.stream.VideoStream,
    stream_idx: int = 0,
) -> tuple[VideoIndexCreationMethod, bool]:
    """Resolve ``AUTO`` to ``FROM_HEADER`` (fast) or ``FULL_DEMUX`` (correct).

    ``FROM_HEADER`` reads ``AVIndexEntry.timestamp`` (DTS), which equals PTS only
    when presentation order matches decode order. Two things break that:

    * B-frames — signaled by ``codec_context.has_b_frames`` (the decoder reorder
      delay, parsed from the codec header at open without decoding frames).
      ``max_b_frames`` is the *encoder* config and reads 0 on a decoded stream,
      so it cannot be used here.
    * A ``ctts`` composition offset — not reflected in ``has_b_frames``, so it is
      checked separately over a bounded packet prefix (see
      :func:`_has_composition_offset`).

    Either condition routes to ``FULL_DEMUX``; otherwise the fast header path is
    exact.

    Args:
        container: already-open container for the source being indexed.
        video_stream: the video stream ``container`` is being indexed on.
        stream_idx: index of the video stream to probe.

    Returns:
        ``(method, probe_consumed_packets)``. ``probe_consumed_packets`` is True
        when the composition-offset probe demuxed from ``container``, leaving the
        demuxer mid-stream. A caller that then runs ``FULL_DEMUX`` needs a fresh
        container; ``FROM_HEADER`` is unaffected because it reads the header index
        instead of demuxing.

    """
    # Ordered so the free header read short-circuits before the probe: when
    # B-frames are signaled the probe never runs and the demuxer stays pristine.
    if video_stream.codec_context.has_b_frames:
        return VideoIndexCreationMethod.FULL_DEMUX, False
    if _has_composition_offset(container, stream_idx):
        return VideoIndexCreationMethod.FULL_DEMUX, True
    return VideoIndexCreationMethod.FROM_HEADER, True


def resolve_auto_index_method_for_source(
    data: DataSource,
    stream_idx: int = 0,
    video_format: str | None = None,
) -> VideoIndexCreationMethod:
    """Return the method ``AUTO`` would pick for *data*, opening it solely to decide.

    Diagnostics helper for callers that need the routing decision on its own.
    :func:`make_index_and_metadata` deliberately does not use this: it resolves
    inside the container it already has open, so it never re-reads the header.
    """
    with (
        open_data_source(data, mode="rb") as stream,
        open_video_container(stream, stream_idx=stream_idx, video_format=video_format) as (container, video_stream),
    ):
        method, _probe_consumed_packets = _resolve_auto_index_method(container, video_stream, stream_idx)
        return method


def make_index_and_metadata(
    data: DataSource,
    stream_idx: int = 0,
    video_format: str | None = None,
    index_method: VideoIndexCreationMethod = VideoIndexCreationMethod.AUTO,
    allow_header_fallback: bool = True,  # noqa: FBT001, FBT002
) -> tuple[VideoIndex, VideoMetadata]:
    """Build a :class:`VideoIndex` and :class:`VideoMetadata` from a video source.

    Packets are indexed in presentation timestamp (PTS) order, not file/decode
    order.  For B-frame video (e.g. H.264 main/high profile), the container
    stores packets in decode order (DTS order), which produces a non-monotonic
    PTS sequence such as ``[0, 3, 1, 2, 6, 4, 5, ...]``.  All arrays are
    argsorted by PTS so that ``VideoIndex.pts_ns`` is always monotonically
    increasing.  As a consequence, ``VideoIndex.offset`` is **not** monotonically
    increasing for B-frame video — it is a per-packet lookup, not a scan order.

    The source is opened once. ``AUTO`` resolves and builds within that single
    container; only a B-frame-free stream that carries a ctts composition offset
    needs a second open, because the probe that detects it consumes packets that
    ``FULL_DEMUX`` would otherwise index. This matters for cloud-backed sources,
    where every open re-reads and re-parses the container header.

    Args:
        data: Video data source. See
            :data:`cosmos_curator.core.sensors.types.types.DataSource`.
            Cloud-backed inputs must be wrapped as a
            :class:`io.BufferedIOBase` by the caller.
        stream_idx: index of the video stream to use (default: 0).
        video_format: container format hint (default: ``None``; let libav detect).
        index_method: how to collect per-packet metadata. ``AUTO`` (default)
            picks ``FROM_HEADER`` when the fast header path is exact for the
            stream and ``FULL_DEMUX`` otherwise (see
            :func:`_resolve_auto_index_method`). ``FROM_HEADER`` reads from the
            container index (fast, DTS-based); ``FULL_DEMUX`` scans every packet
            (slow, always PTS-correct).
        allow_header_fallback: If ``True`` and ``FROM_HEADER`` is unavailable,
            transparently fall back to ``FULL_DEMUX``. If ``False``, raise the
            header-index error instead. Diagnostics should set this to ``False``
            when they need to know whether the embedded header index is usable.

    Returns:
        ``(index, metadata)`` where ``index`` holds per-packet arrays and
        ``time_base``, and ``metadata`` holds scalar stream properties
        (codec, resolution, container format).

    Raises:
        ValueError: if the stream contains no packets with valid PTS.
        ValueError: if the stream contains no keyframes.

    """
    with (
        open_data_source(data, mode="rb") as stream,
        open_video_container(stream, stream_idx=stream_idx, video_format=video_format) as (
            container,
            video_stream,
        ),
    ):
        if index_method != VideoIndexCreationMethod.AUTO:
            return _build_index_and_metadata(
                container, video_stream, stream_idx, index_method, allow_header_fallback=allow_header_fallback
            )

        resolved, probe_consumed_packets = _resolve_auto_index_method(container, video_stream, stream_idx)
        if not probe_consumed_packets:
            # The probe short-circuited before demuxing, so the demuxer is still at the
            # first packet and any method can build from this container.
            return _build_index_and_metadata(
                container, video_stream, stream_idx, resolved, allow_header_fallback=allow_header_fallback
            )

        if resolved == VideoIndexCreationMethod.FROM_HEADER:
            # FROM_HEADER ignores demuxer position, but its FULL_DEMUX fallback would
            # resume from wherever the probe stopped and silently drop the packets it
            # consumed. Deny that fallback here and reopen below instead.
            try:
                return _build_index_and_metadata(
                    container, video_stream, stream_idx, resolved, allow_header_fallback=False
                )
            except HeaderIndexUnavailableError as e:
                if not allow_header_fallback:
                    raise
                logger.warning(
                    "FROM_HEADER unavailable for stream {} ({}); reopening for FULL_DEMUX",
                    stream_idx,
                    e,
                )

    # Reached only when the probe consumed packets and the build needs a demuxer sitting
    # at the first packet: AUTO resolved to FULL_DEMUX (B-frame-free stream with a ctts
    # composition offset), or FROM_HEADER turned out to be unavailable. Passing an
    # explicit method keeps this to a single retry — the probe cannot run again.
    return make_index_and_metadata(
        data,
        stream_idx=stream_idx,
        video_format=video_format,
        index_method=VideoIndexCreationMethod.FULL_DEMUX,
        allow_header_fallback=allow_header_fallback,
    )


def _build_index_and_metadata(
    container: InputContainer,
    video_stream: av.video.stream.VideoStream,
    stream_idx: int,
    index_method: VideoIndexCreationMethod,
    *,
    allow_header_fallback: bool,
) -> tuple[VideoIndex, VideoMetadata]:
    """Collect packet metadata from an open container and assemble the index/metadata pair.

    Args:
        container: already-open container positioned for indexing. ``FULL_DEMUX``
            requires the demuxer to still be at the first packet.
        video_stream: the video stream to index.
        stream_idx: index of that stream within the container.
        index_method: already-resolved method; ``AUTO`` is rejected.
        allow_header_fallback: see :func:`make_index_and_metadata`.

    Returns:
        ``(index, metadata)`` as described on :func:`make_index_and_metadata`.

    Raises:
        ValueError: if the stream has no time base, no packets with valid PTS, no
            keyframes, or ``index_method`` is unsupported.

    """
    if not video_stream.time_base:
        error_msg = f"Time base is None for video stream {stream_idx}"
        raise ValueError(error_msg)
    time_base = Fraction(video_stream.time_base.numerator, video_stream.time_base.denominator)

    match index_method:
        case VideoIndexCreationMethod.FULL_DEMUX:
            offset, size, pts, is_keyframe, is_discard = _get_video_index_full_demux(container, stream_idx)
        case VideoIndexCreationMethod.FROM_HEADER:
            try:
                offset, size, pts, is_keyframe, is_discard = _get_video_index_from_header(video_stream)
            except HeaderIndexUnavailableError as e:
                if not allow_header_fallback:
                    raise
                logger.warning(
                    "FROM_HEADER unavailable for stream {} ({}); falling back to FULL_DEMUX",
                    stream_idx,
                    e,
                )
                offset, size, pts, is_keyframe, is_discard = _get_video_index_full_demux(container, stream_idx)
        case _:
            error_msg = f"unsupported index_method: {index_method!r}"
            raise ValueError(error_msg)

    pts_stream_np = np.array(pts, dtype=np.int64)
    pts_ns_np = pts_to_ns(pts_stream_np, time_base)
    offset_np = np.array(offset, dtype=np.int64)
    size_np = np.array(size, dtype=np.int64)
    is_keyframe_np = np.array(is_keyframe, dtype=np.bool_)
    is_discard_np = np.array(is_discard, dtype=np.bool_)

    # Sort all arrays by PTS so that pts_ns is monotonically increasing.
    # For non-B-frame video this is a no-op.  For B-frame video, packets
    # arrive in decode order (DTS order) which is not PTS order, so without
    # this sort pts_ns[-1] would not be the maximum PTS and any sorted
    # assumption (e.g. searchsorted in make_decode_plan) would be violated.
    sort_idx = np.argsort(pts_ns_np, kind="stable")
    pts_ns_np = pts_ns_np[sort_idx]
    pts_stream_np = pts_stream_np[sort_idx]
    offset_np = offset_np[sort_idx]
    size_np = size_np[sort_idx]
    is_keyframe_np = is_keyframe_np[sort_idx]
    is_discard_np = is_discard_np[sort_idx]

    if len(pts_ns_np) == 0:
        error_msg = f"video stream {stream_idx} contains no packets with valid PTS"
        raise ValueError(error_msg)

    if not is_keyframe_np.any():
        error_msg = f"video stream {stream_idx} contains no keyframes"
        raise ValueError(error_msg)

    kf_pts_ns_np = pts_ns_np[is_keyframe_np]
    kf_pts_stream_np = pts_stream_np[is_keyframe_np]

    index = VideoIndex(
        offset=offset_np,
        size=size_np,
        pts_ns=pts_ns_np,
        pts_stream=pts_stream_np,
        is_keyframe=is_keyframe_np,
        is_discard=is_discard_np,
        kf_pts_ns=kf_pts_ns_np,
        kf_pts_stream=kf_pts_stream_np,
        time_base=time_base,
    )

    duration_s = (pts_ns_np[-1] - pts_ns_np[0]) / 1_000_000_000.0
    bit_rate_bps = int(size_np.sum() * 8 / duration_s) if duration_s > 0 else 0

    metadata = VideoMetadata(
        codec_name=video_stream.codec_context.name,
        has_bframes=bool(video_stream.codec_context.has_b_frames),
        codec_profile=video_stream.codec_context.profile or "",
        container_format=container.format.name,
        height=video_stream.height,
        width=video_stream.width,
        avg_frame_rate=_average_frame_rate(video_stream),
        pix_fmt=str(video_stream.codec_context.pix_fmt) if video_stream.codec_context.pix_fmt else "",
        bit_rate_bps=bit_rate_bps,
    )

    return index, metadata


def _average_frame_rate(video_stream: av.video.stream.VideoStream) -> Fraction:
    """Return the stream's nominal frame rate, or ``Fraction(0)`` when unknown."""
    avg_rate = video_stream.average_rate
    # Defensive code, denominator should never be zero, handle it anyway
    if avg_rate and avg_rate.denominator != 0:
        return Fraction(avg_rate.numerator, avg_rate.denominator)
    return Fraction(0)


class IncompletePacketError(ValueError):
    """A demuxed packet lacks its decode timestamp, presentation timestamp, or byte position.

    :func:`video_probe` refuses the stream rather than dropping the packet: an index with
    one row per sample would silently misdescribe every sample after a dropped one.
    """


def _probe_full_demux(
    container: InputContainer, stream_idx: int
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[bool], list[bool]]:
    """Collect ``(dts, pts, offset, size, duration, is_keyframe, is_discard)`` lists from every demuxed packet.

    Raises:
        IncompletePacketError: see that class's own docstring.

    """
    dts: list[int] = []
    pts: list[int] = []
    offset: list[int] = []
    size: list[int] = []
    duration: list[int] = []
    is_keyframe: list[bool] = []
    is_discard: list[bool] = []
    for packet in container.demux(video=stream_idx):
        # PyAV ends each stream with an empty flush packet carrying no timestamps.
        if packet.size == 0 and packet.dts is None:
            continue
        if packet.dts is None or packet.pts is None or packet.pos is None:
            msg = (
                f"video stream {stream_idx} packet {len(dts)} has dts={packet.dts}, pts={packet.pts}, "
                f"pos={packet.pos}; every sample needs all three"
            )
            raise IncompletePacketError(msg)
        dts.append(packet.dts)
        pts.append(packet.pts)
        offset.append(packet.pos)
        size.append(packet.size)
        duration.append(packet.duration or 0)
        is_keyframe.append(packet.is_keyframe)
        is_discard.append(packet.is_discard)
    return dts, pts, offset, size, duration, is_keyframe, is_discard


def _make_video_probe(  # noqa: PLR0913 -- one argument per per-sample array, all independent
    container: InputContainer,
    video_stream: av.video.stream.VideoStream,
    index_method: VideoIndexCreationMethod,
    *,
    dts: list[int],
    composition_offset: npt.NDArray[np.int64] | None,
    offset: list[int],
    size: list[int],
    duration: list[int] | None,
    is_keyframe: list[bool],
    is_discard: list[bool],
) -> VideoProbe:
    """Copy one stream's index and properties out of PyAV while its container is still open."""
    if not video_stream.time_base:
        msg = f"Time base is None for video stream {video_stream.index}"
        raise ValueError(msg)
    codec_context = video_stream.codec_context
    return VideoProbe(
        index_method=index_method,
        time_base=Fraction(video_stream.time_base.numerator, video_stream.time_base.denominator),
        dts=np.array(dts, dtype=np.int64),
        composition_offset=composition_offset,
        is_keyframe=np.array(is_keyframe, dtype=np.bool_),
        offset=np.array(offset, dtype=np.int64),
        size=np.array(size, dtype=np.int64),
        duration=None if duration is None else np.array(duration, dtype=np.int64),
        is_discard=np.array(is_discard, dtype=np.bool_),
        codec_name=codec_context.name,
        extradata=bytes(codec_context.extradata or b""),
        width=video_stream.width,
        height=video_stream.height,
        has_b_frames=bool(codec_context.has_b_frames),
        avg_frame_rate=_average_frame_rate(video_stream),
        container_format=container.format.name,
    )


def probe_open_video_stream(
    container: InputContainer, stream_idx: int, index_method: VideoIndexCreationMethod
) -> VideoProbe:
    """Index one video stream of an already-open container as :func:`video_probe` does, without fallback.

    ``FROM_HEADER`` reads the header index and consumes no packets, so a ``FULL_DEMUX`` of the
    same container afterwards still sees every packet. ``FULL_DEMUX`` needs the demuxer still at
    the first packet. Open the container with ``ignore_editlist`` for :func:`video_probe`'s stored
    timestamps.

    Args:
        container: already-open container holding the stream.
        stream_idx: index of the stream among the container's video streams.
        index_method: ``FROM_HEADER`` or ``FULL_DEMUX``.

    Returns:
        A :class:`VideoProbe` whose values are copies, safe to use after the container closes.

    Raises:
        HeaderIndexUnavailableError: ``FROM_HEADER`` and the stream's header index is missing or empty.
        IncompletePacketError: a demuxed packet lacks dts, pts, or byte position.
        ValueError: *index_method* is neither ``FROM_HEADER`` nor ``FULL_DEMUX``.
        av.FFmpegError: libav cannot demux the stream.

    """
    video_stream = container.streams.video[stream_idx]
    match index_method:
        case VideoIndexCreationMethod.FROM_HEADER:
            offset, size, dts, is_keyframe, is_discard = _get_video_index_from_header(video_stream)
            return _make_video_probe(
                container,
                video_stream,
                index_method,
                dts=dts,
                composition_offset=None,
                offset=offset,
                size=size,
                duration=None,
                is_keyframe=is_keyframe,
                is_discard=is_discard,
            )
        case VideoIndexCreationMethod.FULL_DEMUX:
            dts, pts, offset, size, duration, is_keyframe, is_discard = _probe_full_demux(container, stream_idx)
            composition_offset = np.array(pts, dtype=np.int64) - np.array(dts, dtype=np.int64)
            return _make_video_probe(
                container,
                video_stream,
                index_method,
                dts=dts,
                composition_offset=composition_offset if composition_offset.any() else None,
                offset=offset,
                size=size,
                duration=duration,
                is_keyframe=is_keyframe,
                is_discard=is_discard,
            )
        case _:
            msg = f"unsupported index_method: {index_method!r}"
            raise ValueError(msg)


def video_probe(
    data: DataSource,
    stream_idx: int = 0,
    index_method: VideoIndexCreationMethod = VideoIndexCreationMethod.AUTO,
) -> VideoProbe:
    """Index every sample of one video stream in decode order, with raw container timestamps.

    Named after ``ffprobe``: it reports what the demuxer reads, one entry per sample, without
    reordering or decoding. Unlike :func:`make_index_and_metadata`, nothing is sorted into
    presentation order and decode timestamps are kept. The container is opened with
    ``ignore_editlist`` so timestamps are the stored ticks rather than ticks FFmpeg has
    shifted by an edit list.

    ``AUTO`` resolves exactly as it does for :func:`make_index_and_metadata`. ``FROM_HEADER``
    reads no presentation timestamps, so its ``composition_offset`` is ``None``; that is
    exact only when ``AUTO`` chose it, having found no B-frames and no composition offset in
    a bounded packet prefix. ``FULL_DEMUX`` reads every packet and reports ``pts - dts``.

    Args:
        data: Video data source. See
            :data:`cosmos_curator.core.sensors.types.types.DataSource`.
            Cloud-backed inputs must be wrapped as a
            :class:`io.BufferedIOBase` by the caller.
        stream_idx: index of the video stream to use (default: 0).
        index_method: how to collect per-sample fields; see :class:`VideoIndexCreationMethod`.
            An unavailable header index falls back to ``FULL_DEMUX``.

    Returns:
        A :class:`VideoProbe` whose values are copies, safe to use after the source closes.

    Raises:
        IncompletePacketError: a demuxed packet lacks dts, pts, or byte position.
        av.FFmpegError: libav cannot open or demux the source.

    """
    with (
        open_data_source(data, mode="rb") as stream,
        open_video_container(stream, stream_idx=stream_idx, options={"ignore_editlist": "1"}) as (
            container,
            video_stream,
        ),
    ):
        probe_consumed_packets = False
        if index_method == VideoIndexCreationMethod.AUTO:
            index_method, probe_consumed_packets = _resolve_auto_index_method(container, video_stream, stream_idx)

        if index_method == VideoIndexCreationMethod.FROM_HEADER:
            try:
                return probe_open_video_stream(container, stream_idx, index_method)
            except HeaderIndexUnavailableError as e:
                logger.warning("FROM_HEADER unavailable for stream {} ({}); using FULL_DEMUX", stream_idx, e)
                index_method = VideoIndexCreationMethod.FULL_DEMUX

        if not probe_consumed_packets:
            return probe_open_video_stream(container, stream_idx, index_method)

    # AUTO's composition-offset probe consumed packets FULL_DEMUX must index; reopen once.
    return video_probe(data, stream_idx=stream_idx, index_method=VideoIndexCreationMethod.FULL_DEMUX)


def _validate_decode_plan_timestamp_inputs(
    kf_pts_stream: npt.NDArray[np.int64],
    pts_stream: npt.NDArray[np.int64],
) -> None:
    """Validate keyframe/target timestamp inputs for make_decode_plan."""
    if kf_pts_stream.ndim != 1:
        error_msg = f"kf_pts_stream must be 1-D, got ndim={kf_pts_stream.ndim}"
        raise ValueError(error_msg)

    if pts_stream.ndim != 1:
        error_msg = f"pts_stream must be 1-D, got ndim={pts_stream.ndim}"
        raise ValueError(error_msg)

    if len(kf_pts_stream) == 0:
        error_msg = "kf_pts_stream is empty (no keyframes)"
        raise ValueError(error_msg)

    if len(kf_pts_stream) > 1 and not np.all(kf_pts_stream[:-1] < kf_pts_stream[1:]):
        error_msg = "kf_pts_stream must be sorted in ascending order"
        raise ValueError(error_msg)

    if len(pts_stream) == 0:
        return

    if len(pts_stream) > 1 and not np.all(pts_stream[:-1] < pts_stream[1:]):
        error_msg = "pts_stream must be sorted in ascending order"
        raise ValueError(error_msg)

    before_first_kf = pts_stream[pts_stream < kf_pts_stream[0]]
    if len(before_first_kf) > 0:
        error_msg = (
            f"pts_stream contains timestamps before the first keyframe ({kf_pts_stream[0]}): {before_first_kf.tolist()}"
        )
        raise ValueError(error_msg)


def _validate_decode_plan_counts(
    pts_stream: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
) -> None:
    """Validate per-target multiplicities for make_decode_plan."""
    if len(pts_stream) != len(counts):
        error_msg = f"pts_stream and counts must have the same length: {len(pts_stream)} != {len(counts)}"
        raise ValueError(error_msg)

    if counts.ndim != 1:
        error_msg = f"counts must be 1-D, got ndim={counts.ndim}"
        raise ValueError(error_msg)

    if np.any(counts <= 0):
        error_msg = f"counts must be strictly positive, got {counts.tolist()}"
        raise ValueError(error_msg)


def make_decode_plan(
    kf_pts_stream: npt.NDArray[np.int64],
    pts_stream: npt.NDArray[np.int64],
    counts: npt.NDArray[np.int64],
) -> DecodePlan:
    """Pre-compute all seek targets and their associated frame targets.

    Groups target timestamps by their governing keyframe so that multiple
    targets in the same GOP require only one seek.  Returns entries in
    ascending keyframe order so all seeks are strictly forward.

    All timestamp values are in stream-native time_base units (not nanoseconds).
    Passing stream pts directly avoids lossy ns↔stream_pts round-trips for
    fps-rate time_bases (e.g. ``Fraction(1, 30)``).

    Args:
        kf_pts_stream: Monotonically increasing keyframe presentation timestamps
            in stream time_base units.  Callers typically obtain this from
            ``VideoIndex.kf_pts_stream``.
        pts_stream: Sorted array of target frame timestamps in stream time_base
            units.  Each entry is a frame the decoder must produce.
        counts: Number of times each target frame appears in the output.
            Must be the same length as ``pts_stream``.

    Returns:
        List of ``(kf_pts_stream, group)`` pairs, one per unique governing
        keyframe.  ``group`` is a list of ``(pts_stream, count)`` pairs for
        all targets whose GOP starts at ``kf_pts_stream``, in ascending
        timestamp order.

        kf_pts_stream -> list of (pts_stream, count) pairs

    Raises:
        ValueError: If ``kf_pts_stream`` is empty.
        ValueError: If ``kf_pts_stream`` is not sorted in ascending order.
        ValueError: If ``pts_stream`` and ``counts`` differ in length.
        ValueError: If ``counts`` is not 1-D or contains non-positive values.
        ValueError: If ``pts_stream`` is not sorted in ascending order.
        ValueError: If any target in ``pts_stream`` is before the first keyframe.

    """
    _validate_decode_plan_timestamp_inputs(kf_pts_stream, pts_stream)
    _validate_decode_plan_counts(pts_stream, counts)

    if len(pts_stream) == 0:
        return []

    # For each target find the preceding keyframe (the I-frame that opens the
    # GOP containing that target).
    # searchsorted(..., side='right') - 1  →  last kf_pts_stream <= target
    insert = np.searchsorted(kf_pts_stream, pts_stream, side="right") - 1
    np.clip(insert, 0, len(kf_pts_stream) - 1, out=insert)
    governing_kf_pts = kf_pts_stream[insert]

    # Group targets by governing keyframe, preserving ascending order.
    unique_kf_pts = np.unique(governing_kf_pts)
    plan: list[tuple[int, list[tuple[int, int]]]] = []
    for kf in unique_kf_pts:
        mask = governing_kf_pts == kf
        group: list[tuple[int, int]] = list(zip(pts_stream[mask].tolist(), counts[mask].tolist(), strict=True))
        plan.append((int(kf), group))

    return plan


def iter_video_frames(
    source: DataSource,
    stream_idx: int = 0,
    config: CpuVideoDecodeConfig = DEFAULT_VIDEO_DECODE_CONFIG,
    *,
    track_id: int | None = None,
) -> Generator[tuple[int, npt.NDArray[np.uint8]]]:
    """Decode ``source`` from the beginning, yielding ``(pts_ns, frame)`` in presentation order.

    Walks the container once instead of seeking to planned targets, so a caller
    reading every frame decodes each of them exactly once and holds one at a
    time. PyAV emits frames in presentation order even when the stream is coded
    out of order, so B-frame video needs no special handling here.

    Every frame is converted to an RGB array on the way past, whether or not the
    caller keeps it. That is deliberate, and it follows from the walk this
    function is for: a dense read, where nearly every decoded frame is used.
    Converting lazily would put a wrapper and an indirection on all of them to
    save on the few that get dropped.

    Which makes this the wrong entry point for a caller reading a small fraction
    of a recording -- it pays a conversion for every frame it skips. Sampling at
    a lower rate does not by itself make a caller sparse: a rate that divides the
    dense one draws its frames from the same walk and costs nothing extra. The
    cost appears when nothing else is reading the frames in between.

    Args:
        source: Video data source. See
            :data:`cosmos_curator.core.sensors.types.types.DataSource`. The
            library accepts no URIs; callers open their own stream.
        stream_idx: PyAV index of the video stream to decode, usually 0.
        config: Decoder backend configuration. Threading matters most: a
            single-threaded walk of 4K footage measured 10.5s against 2.8s at the
            default four threads.
        track_id: Native MP4 track ID to decode instead of a video-stream position.

    Yields:
        ``(pts_ns, frame)``, where ``pts_ns`` is the frame's presentation
        timestamp in nanoseconds and ``frame`` is RGB ``uint8`` of shape
        ``(H, W, 3)``.

    Raises:
        ValueError: If the selected video stream has no ``time_base``.

    """
    with (
        open_data_source(source, mode="rb") as stream,
        open_video_container(stream, stream_idx=stream_idx, track_id=track_id) as (container, video_stream),
    ):
        if not video_stream.time_base:
            msg = "Time base is None for the opened video stream"
            raise ValueError(msg)
        video_stream.thread_type = config.thread_type
        video_stream.thread_count = config.thread_count
        time_base = Fraction(video_stream.time_base.numerator, video_stream.time_base.denominator)
        for frame in container.decode(video_stream):
            if frame.pts is None:
                continue
            yield pts_to_ns(frame.pts, time_base), cast("npt.NDArray[np.uint8]", frame.to_ndarray(format="rgb24"))


@attrs.define(frozen=True)
class StreamingDecodePlan:
    """Which frames to return, how often to return each, and where decoding begins.

    The caller has already selected the frames. Their positions follow
    presentation order: the order frames are intended to be shown. Each selected
    frame is stored once, with a count of how many times to return it.

    For example, selecting presentation positions ``[101, 101, 103]`` produces
    ``frame_indices=[101, 103]`` and ``counts=[2, 1]``: return frame 101
    twice, then frame 103 once.

    Attributes:
        preceding_keyframe_idx: Decode-order row in ``Mp4FrameIndex`` of a
            keyframe at or before the first selected frame. ``None`` for
            an empty plan.
        frame_indices: Strictly increasing frame positions in presentation order.
        counts: Number of outputs for each entry in ``frame_indices``.

    """

    preceding_keyframe_idx: int | None
    frame_indices: npt.NDArray[np.int64]
    counts: npt.NDArray[np.int64]


def _frame_pts_ticks(index: Mp4FrameIndex, frame_idx: int) -> int:
    """Return PTS for a decode-order index row in stream time-base ticks."""
    offset = 0 if index.composition_offset_ticks is None else int(index.composition_offset_ticks[frame_idx])
    return int(index.dts_ticks[frame_idx]) + offset


def make_streaming_decode_plan(index: Mp4FrameIndex, frame_indices: npt.NDArray[np.int64]) -> StreamingDecodePlan:
    """Plan selected frames in presentation order without reading media or allocating pixels."""
    require_1d("frame_indices", frame_indices, np.int64)
    if np.any(frame_indices < 0) or np.any(frame_indices >= len(index)):
        msg = "frame_indices must lie within the frame index"
        raise ValueError(msg)
    if np.any(frame_indices[1:] < frame_indices[:-1]):
        msg = "frame_indices must be nondecreasing"
        raise ValueError(msg)
    positions, counts = np.unique(frame_indices, return_counts=True)
    positions.flags.writeable = counts.flags.writeable = False
    if not len(positions):
        return StreamingDecodePlan(None, positions, counts)
    first_frame_idx = int(index.pts_sort_order[positions[0]])
    first_pts = _frame_pts_ticks(index, first_frame_idx)
    candidates = index.keyframe_indices[: np.searchsorted(index.keyframe_indices, first_frame_idx, side="right")]
    for keyframe_idx in reversed(candidates):
        if _frame_pts_ticks(index, int(keyframe_idx)) <= first_pts:
            return StreamingDecodePlan(int(keyframe_idx), positions, counts)
    msg = f"no preceding keyframe can decode presentation position {positions[0]}"
    raise ValueError(msg)


class _PacketIdentity(int):
    """A frame index that is a distinct object for each packet.

    PyAV registers ``opaque`` values by object identity and unregisters one when the packet and
    frames carrying it are freed. CPython shares small ``int`` objects, so freeing another decoder's
    frame with the same plain index would unregister this packet's.
    """


def iter_indexed_video_packets(
    stream: BinaryIO, index: Mp4FrameIndex, *, start_decode_index: int = 0
) -> Generator[tuple[int, "av.Packet[Any]"]]:
    """Yield ``(frame_idx, packet)`` pairs in decode order.

    Start at ``start_decode_index``, a row in ``Mp4FrameIndex``.
    Packets carry the indexed timestamps and keyframe flags.
    The supplied stream must be seekable and remains open after iteration.
    """
    if not 0 <= start_decode_index < len(index):
        msg = "start_decode_index must lie within the frame index"
        raise ValueError(msg)
    file_size = stream.seek(0, os.SEEK_END)
    time_base = Fraction(index.time_base_num, index.time_base_den)
    for frame_idx in range(start_decode_index, len(index)):
        offset, size = int(index.offset[frame_idx]), int(index.size[frame_idx])
        if offset < 0 or size <= 0 or size > file_size - offset:
            msg = (
                f"frame index {frame_idx} byte range [{offset}, {offset + size}) is invalid for media size {file_size}"
            )
            raise ValueError(msg)
        if stream.tell() != offset:
            stream.seek(offset)
        packet_bytes = stream.read(size)
        if len(packet_bytes) != size:
            msg = f"short read for frame index {frame_idx}: expected {size} bytes at {offset}, got {len(packet_bytes)}"
            raise ValueError(msg)
        # PyAV 17's byte-input storage can expire during threaded decoding; allocate FFmpeg-owned storage.
        packet = av.Packet(size)
        packet.update(packet_bytes)
        packet.dts = int(index.dts_ticks[frame_idx])
        packet.pts = _frame_pts_ticks(index, frame_idx)
        packet.time_base = time_base
        packet.is_keyframe = bool(index.is_keyframe[frame_idx])
        # Preserve the index row through frame reordering and duplicate PTS values.
        packet.opaque = _PacketIdentity(frame_idx)
        yield frame_idx, packet


@attrs.define
class StreamingVideoDecoder:
    """Shared state for forward-only decoding across a sequence of plans.

    Decoding starts when the first frame is requested. Finishing or abandoning
    a plan preserves the decoding position for later plans, which must continue
    in presentation order.

    Call ``close()`` to release owned resources. Caller-supplied streams
    remain open.

    The decoder is configured from ``moov_bytes``, the source's ``moov`` box, when
    supplied; otherwise from the ``moov`` read from the source.
    """

    source: DataSource
    metadata: Mp4Metadata
    frame_index: Mp4FrameIndex
    config: CpuVideoDecodeConfig = DEFAULT_VIDEO_DECODE_CONFIG
    moov_bytes: bytes | None = attrs.field(default=None, kw_only=True, repr=False)
    exit_stack: ExitStack = attrs.field(factory=ExitStack, init=False, repr=False)
    context: VideoCodecContext | None = attrs.field(default=None, init=False, repr=False)
    packets: "Iterator[tuple[int, av.Packet[Any]]]" = attrs.field(factory=lambda: iter(()), init=False, repr=False)
    pending: Iterator[av.VideoFrame] = attrs.field(factory=lambda: iter(()), init=False, repr=False)
    flushed: bool = attrs.field(default=False, init=False)
    closed: bool = attrs.field(default=False, init=False)
    last_position: int = attrs.field(default=-1, init=False)
    last_pixels: npt.NDArray[np.uint8] | None = attrs.field(default=None, init=False, repr=False)
    _finalizer: Callable[[], object] = attrs.field(init=False, repr=False)

    def __attrs_post_init__(self) -> None:
        """Register cleanup of owned media when the decoder is released."""
        self._finalizer = weakref.finalize(self, self.exit_stack.close)

    def close(self) -> None:
        """Cancel the shared pass and release codec buffers and owned media."""
        self.closed = True
        self.pending = iter(())
        self.packets = iter(())
        self.context = None
        self.last_pixels = None
        self._finalizer()


class DecoderSetupError(ValueError):
    """The video's ``moov`` cannot set up a decoder for the indexed video track."""


def _open_track_codec_context(
    stream: BinaryIO, metadata: Mp4Metadata, moov_bytes: bytes | None, exit_stack: ExitStack
) -> VideoCodecContext:
    """Return the unopened codec context libav configures for ``metadata``'s track.

    libav reads ``metadata.ftyp_bytes`` and the track's ``moov``. That is ``moov_bytes`` when supplied,
    in which case ``stream`` is only measured for its size. Otherwise the ``moov`` is read from the
    seekable ``stream``.

    The returned context belongs to a container opened on the boxes-only layout. That container is
    registered on the decoder's ``exit_stack``, which keeps it open until the decoder closes. Its media
    is zeros, so packets to decode are read from the source.

    Raises:
        DecoderSetupError: no ``moov`` is supplied and ``stream`` has no readable top-level ``moov``,
            libav cannot open the boxes, or they have no video track with ``metadata.track_id``
            coded with ``metadata.codec_name``.

    """
    file_size = stream.seek(0, os.SEEK_END)

    def fetch_range(offset: int, length: int) -> bytes:
        stream.seek(offset)
        return stream.read(length)

    try:
        if moov_bytes is None:
            moov_bytes = get_moov_full_walk(file_size, fetch_range)
        boxes = boxes_only_stream(file_size, moov_bytes, ftyp_bytes=metadata.ftyp_bytes)
        container = exit_stack.enter_context(av.open(boxes, mode="r", options={"ignore_editlist": "1"}))
    except (av.error.FFmpegError, UnindexableVideoError) as exc:
        msg = f"cannot set up a decoder from the moov: {exc}"
        raise DecoderSetupError(msg) from exc
    video_stream = next((video for video in container.streams.video if mp4_track_id(video) == metadata.track_id), None)
    if video_stream is None:
        msg = f"the moov has no video track with ID {metadata.track_id}"
        raise DecoderSetupError(msg)
    context = video_stream.codec_context
    try:
        codec_matches = context.codec.id == av.Codec(metadata.codec_name, "r").id
    except av.codec.codec.UnknownCodecError:
        codec_matches = False
    if not codec_matches:
        msg = f"metadata names codec {metadata.codec_name!r}, but track {metadata.track_id} is {context.name!r}"
        raise DecoderSetupError(msg)
    return context


def _start_streaming_decode(state: StreamingVideoDecoder, plan: StreamingDecodePlan) -> None:
    """Create a codec session at the first consumed plan's preceding keyframe."""
    if plan.preceding_keyframe_idx is None:
        msg = "a nonempty streaming plan requires a preceding keyframe index"
        raise ValueError(msg)
    metadata, index = state.metadata, state.frame_index
    if metadata.frame_count != len(index) or Fraction(metadata.time_base_num, metadata.time_base_den) != Fraction(
        index.time_base_num, index.time_base_den
    ):
        msg = "metadata and frame index disagree on frame count or time base"
        raise ValueError(msg)
    stream = state.exit_stack.enter_context(open_data_source(state.source))
    context = _open_track_codec_context(stream, metadata, state.moov_bytes, state.exit_stack)
    context.thread_type = av.codec.context.ThreadType[state.config.thread_type]
    context.thread_count = state.config.thread_count
    context.copy_opaque = True
    if state.config.export_mvs:
        context.flags2 |= av.codec.context.Flags2.export_mvs
    state.packets = iter_indexed_video_packets(stream, index, start_decode_index=plan.preceding_keyframe_idx)
    state.context = context


def _next_streaming_frame(state: StreamingVideoDecoder) -> av.VideoFrame | None:
    """Consume pending decoded frames before feeding more encoded packets, flushing once at EOF."""
    context = state.context
    if context is None:
        msg = "streaming decoder has not started"
        raise RuntimeError(msg)
    while True:
        frame = next(state.pending, None)
        if frame is not None:
            return frame
        if state.flushed:
            return None
        row = next(state.packets, None)
        if row is None:
            state.flushed = True
        state.pending = iter(context.decode(None if row is None else row[1]))


def _decode_streaming_target(state: StreamingVideoDecoder, position: int) -> npt.NDArray[np.uint8]:
    """Decode dependency frames and convert only the selected frame to an RGB array."""
    frame_idx = int(state.frame_index.pts_sort_order[position])
    while True:
        frame = _next_streaming_frame(state)
        if frame is None:
            msg = f"indexed media ended before target frame index {frame_idx} (presentation position {position})"
            raise UnindexableVideoError(msg)
        identity = frame.opaque
        if not isinstance(identity, int) or not 0 <= identity < len(state.frame_index):
            msg = "decoder output has no valid indexed frame identity"
            raise ValueError(msg)
        if identity == frame_idx:
            return cast("npt.NDArray[np.uint8]", frame.to_ndarray(format=state.config.dest_format))


def execute_streaming_decode_plan(
    state: StreamingVideoDecoder, plan: StreamingDecodePlan
) -> Generator[tuple[int, npt.NDArray[np.uint8]]]:
    """Yield planned ``(position, pixels)`` pairs in presentation order.

    Positions are presentation-order frame indices; pixels are RGB arrays.
    Frames are materialized on demand. Repeated outputs for the same frame
    share an array, including across plans.

    Plans sharing ``state`` must be consumed in presentation order.
    Closing this iterator abandons the plan without closing the decoder.
    Errors close the decoder.
    """
    try:
        for position_value, count in zip(plan.frame_indices, plan.counts, strict=True):
            position = int(position_value)
            if state.closed:
                msg = "streaming decoder is closed"
                raise RuntimeError(msg)  # noqa: TRY301 -- errors must close the shared pass
            if position < state.last_position:
                msg = "streaming decode plans must be consumed in presentation order"
                raise RuntimeError(msg)  # noqa: TRY301 -- errors must close the shared pass
            if state.context is None:
                _start_streaming_decode(state, plan)
            if position != state.last_position:
                state.last_pixels = _decode_streaming_target(state, position)
                state.last_position = position
            pixels = state.last_pixels
            if pixels is None:
                msg = "streaming decoder has no selected frame"
                raise RuntimeError(msg)  # noqa: TRY301 -- errors must close the shared pass
            for _ in range(int(count)):
                if state.closed or state.last_position != position:
                    msg = "streaming decode plans must be consumed in order on an open decoder"
                    raise RuntimeError(msg)  # noqa: TRY301 -- errors must close the shared pass
                yield position, pixels
    except Exception:
        state.close()
        raise
