# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video container probing and presentation-order packet indexing, without frame decoding."""

from collections.abc import Generator
from contextlib import contextmanager
from fractions import Fraction
from typing import BinaryIO, cast, overload

import av
import numpy as np
import numpy.typing as npt
from av.container import InputContainer
from loguru import logger

from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.containers.mp4.probing import (
    HeaderIndexUnavailableError,
    _average_frame_rate,
    _get_video_index_from_header,
    mp4_track_id,
    probe_open_video_stream,
)
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from cosmos_curator.sensors.data.video import VideoIndex, VideoMetadata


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
        with open_video_container(stream) as (container, video_stream):
            for packet in container.demux(video=0):
                if packet.pts is not None and video_stream.time_base is not None:
                    ts = float(packet.pts) * video_stream.time_base

    """
    if not stream.readable() or not stream.seekable():
        msg = "video source must be readable and seekable"
        raise ValueError(msg)
    # PyAV opens at the current position; probing retries need the container origin.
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
    data: BinaryIO,
    stream_idx: int = 0,
    video_format: str | None = None,
) -> VideoIndexCreationMethod:
    """Return the method ``AUTO`` would pick for *data*, opening it solely to decide.

    Diagnostics helper for callers that need the routing decision on its own.
    :func:`make_index_and_metadata` deliberately does not use this: it resolves
    inside the container it already has open, so it never re-reads the header.
    """
    with open_video_container(data, stream_idx=stream_idx, video_format=video_format) as (container, video_stream):
        method, _probe_consumed_packets = _resolve_auto_index_method(container, video_stream, stream_idx)
        return method


def make_index_and_metadata(
    data: BinaryIO,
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

    ``AUTO`` resolves and builds within one PyAV container where possible. A probe
    that consumes packets can require rewinding the same borrowed stream and opening
    another PyAV container before ``FULL_DEMUX``. The caller's stream stays open.

    Args:
        data: Borrowed readable, seekable binary stream. The caller opens and closes it;
            container probing may change its position.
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
    with open_video_container(data, stream_idx=stream_idx, video_format=video_format) as (container, video_stream):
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
    if video_stream.time_base is None:
        error_msg = f"Time base is None for video stream {stream_idx}"
        raise ValueError(error_msg)
    time_base = video_stream.time_base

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


def video_probe(
    data: BinaryIO,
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
        data: Borrowed readable, seekable binary stream. The caller opens and closes it;
            container probing may change its position.
        stream_idx: index of the video stream to use (default: 0).
        index_method: how to collect per-sample fields; see :class:`VideoIndexCreationMethod`.
            An unavailable header index falls back to ``FULL_DEMUX``.

    Returns:
        A :class:`VideoProbe` whose values are copies, safe to use after the source closes.

    Raises:
        IncompletePacketError: a demuxed packet lacks dts, pts, or byte position.
        av.FFmpegError: libav cannot open or demux the source.

    """
    with open_video_container(data, stream_idx=stream_idx, options={"ignore_editlist": "1"}) as (
        container,
        video_stream,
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
