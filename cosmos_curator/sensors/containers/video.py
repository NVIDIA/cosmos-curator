# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video container probing and presentation-order packet indexing, without frame decoding.

An index lists every packet of one video stream: byte offset, size, timestamp, and keyframe flag.

    borrowed stream --> open container: libav parses the header and seeds its packet index
      --> validate the selected MOV/MP4 video stream's indexed byte ranges against the source size
      --> choose the index method (AUTO decides in _resolve_auto_index_method)
      --> refuse a stream with no time base or a non-positive width or height
      --> read the index with the chosen method
            FROM_HEADER: copy libav's header index
              -> reads only the last indexed packet, so cheap on remote storage; used only when that index is exact
            FULL_DEMUX: read every packet
              -> always exact, at the cost of reading the whole stream
      --> sort every per-packet array by PTS
            -> pts_ns increases even when the container stores packets in decode order
      --> refuse a stream with no valid PTS, no keyframe, or a repeated PTS
            -> every index has a packet to start from, strictly increasing PTS, and a keyframe to decode from
      --> validate the indexed byte ranges again as the container closes
            -> libav can list a fragment's samples only once its packets are read
      --> VideoIndex (per-packet arrays) + VideoMetadata (codec, resolution, frame rate, bit rate)

An unusable FROM_HEADER index falls back to FULL_DEMUX unless the caller denies it. When AUTO's
composition-offset probe has already demuxed packets and resolved to FULL_DEMUX, indexing
reopens the container so no packet is skipped.
AUTO itself refuses a MOV/MP4 header index that ends before the stream rather than reading the whole file.
``video_probe`` indexes the same stream in decode order with stored timestamps instead.
"""

from collections.abc import Generator
from contextlib import contextmanager
from fractions import Fraction
from typing import BinaryIO, cast, overload

import av
import numpy as np
import numpy.typing as npt
from av.container import InputContainer
from loguru import logger

from cosmos_curator.sensors.containers.mp4.errors import (
    DuplicatePtsError,
    InvalidVideoDimensionsError,
    MissingTimeBaseError,
    NoKeyframeError,
    NoValidPtsError,
    NoVideoStreamError,
)
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.containers.mp4.probing import (
    HeaderIndexUnavailableError,
    _average_frame_rate,
    _check_mov_mp4_frame_byte_ranges,
    _get_video_index_from_header,
    _header_index_is_complete,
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


def _borrowed_stream_size(stream: BinaryIO) -> int:
    """Return the borrowed stream size without changing its position."""
    position = stream.tell()
    stream.seek(0, 2)
    size = stream.tell()
    stream.seek(position)
    return size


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

    Raises:
        NoVideoStreamError: The container holds no video stream.
        InvalidFrameByteRangeError: The selected MOV/MP4 video stream has an indexed byte range outside the source,
            checked at open and again when the block exits without an exception.
        IndexError: ``stream_idx`` is past the last video stream of a container that holds one.
        ValueError: The stream is not readable and seekable, or ``track_id`` is not found.

    Example:
        with open_video_container(stream) as (container, video_stream):
            for packet in container.demux(video=0):
                if packet.pts is not None and video_stream.time_base is not None:
                    ts = float(packet.pts) * video_stream.time_base

    """
    if not stream.readable() or not stream.seekable():
        msg = "video source must be readable and seekable"
        raise ValueError(msg)
    file_size = _borrowed_stream_size(stream)
    # PyAV opens at the current position; probing retries need the container origin.
    stream.seek(0)
    with av.open(stream, format=video_format, options=options) as container:
        container = cast("InputContainer", container)
        if not container.streams.video:
            msg = "container has no video stream"
            raise NoVideoStreamError(msg)
        video_stream: av.video.stream.VideoStream | None
        if track_id is None:
            video_stream = container.streams.video[stream_idx]
        else:
            video_stream = next((video for video in container.streams.video if mp4_track_id(video) == track_id), None)
            if video_stream is None:
                msg = f"Video track ID {track_id} not found"
                raise ValueError(msg)
        # Validate header-declared sample locations before method selection: a short
        # demux must not turn a MOV/MP4 source whose header lists samples past its end
        # into a readable-prefix index.
        _check_mov_mp4_frame_byte_ranges(video_stream, file_size)
        yield container, video_stream
        # Check again on exit: libav can list a fragment's samples only once its packets are
        # read (for example when a sidx covers the whole source), and a demux that reaches a
        # sample outside the source stops there without an error.
        _check_mov_mp4_frame_byte_ranges(video_stream, file_size)


def _get_video_index_full_demux(
    container: InputContainer, stream_idx: int
) -> tuple[list[int], list[int], list[int], list[bool], list[bool], int | None]:
    """Build packet lists and capture the last display duration in stream ticks."""
    offset: list[int] = []
    size: list[int] = []
    pts: list[int] = []
    is_keyframe: list[bool] = []
    is_discard: list[bool] = []
    last_display_pts: int | None = None
    last_display_duration_ticks: int | None = None

    for packet in container.demux(video=stream_idx):
        packet_pts = packet.pts
        if packet_pts is None or packet.pos is None:
            continue

        pts.append(packet_pts)
        offset.append(packet.pos)
        size.append(packet.size)
        is_keyframe.append(packet.is_keyframe)
        discard = packet.is_discard
        is_discard.append(discard)

        # Demux order can differ from display order. The latest display PTS
        # supersedes the earlier duration even when its own duration is unknown.
        if not discard and (last_display_pts is None or packet_pts > last_display_pts):
            last_display_pts = packet_pts
            duration_ticks = packet.duration
            last_display_duration_ticks = duration_ticks if duration_ticks is not None and duration_ticks > 0 else None

    return offset, size, pts, is_keyframe, is_discard, last_display_duration_ticks


# AUTO's composition-offset probe reads only a prefix so that choosing the header path stays cheap. An
# offset that first appears after the prefix goes undetected; that is the gap AUTO accepts. Two bounds
# apply, whichever binds first: the packet count bounds how much of the timeline is examined, the byte
# budget bounds what examining it costs to fetch. Packet sizes differ by orders of magnitude between
# sources, so 300 large packets can be tens of megabytes; at a few kilobytes per packet the count binds.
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
    when presentation order matches decode order, and covers the whole stream only
    when libav's header index reaches the stream duration. B-frames, a container other
    than MOV/MP4, and a ``ctts`` composition offset route to ``FULL_DEMUX``, checked in
    that order (the comments at each check say how it is detected); a MOV/MP4 header
    index that ends before the stream is refused. When none applies, the fast header
    path is exact.

    Args:
        container: already-open container for the source being indexed.
        video_stream: the video stream ``container`` is being indexed on.
        stream_idx: index of the video stream to probe.

    Returns:
        ``(method, probe_consumed_packets)``. ``probe_consumed_packets`` is True
        when the composition-offset probe demuxed from ``container``, leaving the demuxer
        mid-stream; a caller that then runs ``FULL_DEMUX`` needs a fresh container. A
        ``FROM_HEADER`` result follows the completeness check, which seeks back to the first
        indexed packet, and the header build reads the index rather than the demuxer position.

    Raises:
        HeaderIndexUnavailableError: The MOV/MP4 header index ends before the stream.

    """
    # Ordered so signaled B-frames and incompatible containers short-circuit before
    # the probe, while ctts is detected before completeness reads the last packet.
    #
    #   B-frames signaled? ------------------------- yes --> (FULL_DEMUX, False)
    #     | no
    #   MOV/MP4 container? ------------------------- no ---> (FULL_DEMUX, False)
    #     | yes
    #   composition offset in the probe prefix? ---- yes --> (FULL_DEMUX, True)
    #     | no
    #   header index reaches stream duration? ------ no ---> raise
    #     | yes
    #     +--------------------------------------------------> (FROM_HEADER, True)
    #
    # The second value reports whether the probe ran and so moved the demuxer.
    #
    # codec_context.has_b_frames is the decoder reorder delay, parsed from the codec
    # header at open without decoding frames. max_b_frames is the encoder config and
    # reads 0 on a decoded stream, so it cannot be used here.
    if video_stream.codec_context.has_b_frames:
        return VideoIndexCreationMethod.FULL_DEMUX, False
    # Only a MOV/MP4 header index can be shown complete; any other container keeps the
    # full scan here, before the completeness check would refuse it.
    container_names = set(container.format.name.split(","))
    if not container_names.intersection({"mov", "mp4"}):
        return VideoIndexCreationMethod.FULL_DEMUX, False
    # A ctts composition offset is not reflected in has_b_frames, so it is checked
    # over a bounded packet prefix before the completeness check seeks near EOF.
    if _has_composition_offset(container, stream_idx):
        return VideoIndexCreationMethod.FULL_DEMUX, True
    # A short MOV/MP4 header is refused rather than silently turning AUTO into a
    # whole-file read; _header_index_is_complete restores the first indexed position.
    if not _header_index_is_complete(video_stream):
        msg = (
            f"video stream {stream_idx} MOV/MP4 header index ends before the stream; a stream-copy remux writes "
            "a complete header, or request FULL_DEMUX to read every packet"
        )
        raise HeaderIndexUnavailableError(msg)
    return VideoIndexCreationMethod.FROM_HEADER, True


def resolve_auto_index_method_for_source(
    data: BinaryIO,
    stream_idx: int = 0,
    video_format: str | None = None,
) -> VideoIndexCreationMethod:
    """Return the method ``AUTO`` would pick for *data*, opening it solely to decide.

    Diagnostics helper for callers that need the initial routing decision on its
    own. It returns ``FROM_HEADER`` only when the MOV/MP4 header reaches the stream
    duration, and raises when that header ends early. :func:`make_index_and_metadata`
    deliberately does not use this: it resolves inside the container it already has
    open, so it never re-reads the header.

    Raises:
        HeaderIndexUnavailableError: The MOV/MP4 header index ends before the stream.
        InvalidFrameByteRangeError: The selected MOV/MP4 video stream has an indexed byte range outside the source.
        ValueError: The stream is not readable and seekable.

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
            stream, ``FULL_DEMUX`` for reordered or non-MOV/MP4 streams, and
            refuses a short MOV/MP4 header index (see
            :func:`_resolve_auto_index_method`). ``FROM_HEADER`` reads from the
            container index (fast, DTS-based), and verifies that the last indexed
            packet reaches the stream duration;
            ``FULL_DEMUX`` scans every packet (slow, always PTS-correct).
        allow_header_fallback: If ``True`` and ``FROM_HEADER`` is unavailable
            (no header index, or one that ends before the stream), transparently
            fall back to ``FULL_DEMUX``. If ``False``, raise the header-index error
            instead. Diagnostics should set this to ``False`` when they need to know
            whether the embedded header index is usable. ``AUTO`` raises for a short
            MOV/MP4 header index regardless of this value.

    Returns:
        ``(index, metadata)`` where ``index`` holds per-packet arrays and
        ``time_base``, and ``metadata`` holds scalar stream properties
        (codec, resolution, container format).

    Raises:
        InvalidFrameByteRangeError: The selected MOV/MP4 video stream has an indexed byte range outside the source.
        MissingTimeBaseError: The stream declares no time base.
        InvalidVideoDimensionsError: The stream declares a non-positive width or height.
        NoValidPtsError: The stream contains no packets with valid PTS.
        NoKeyframeError: The stream contains no keyframes.
        DuplicatePtsError: The stream contains packets with duplicate PTS.
        HeaderIndexUnavailableError: ``AUTO`` finds a short MOV/MP4 header index, or
            explicit ``FROM_HEADER`` cannot use the header and ``allow_header_fallback`` is ``False``.
        av.FFmpegError: libav cannot open or demux the source.
        ValueError: The stream is not readable and seekable, or ``index_method`` is unsupported.

    """
    with open_video_container(data, stream_idx=stream_idx, video_format=video_format) as (container, video_stream):
        if index_method != VideoIndexCreationMethod.AUTO:
            return _build_index_and_metadata(
                container,
                video_stream,
                stream_idx,
                index_method,
                allow_header_fallback=allow_header_fallback,
            )

        resolved, probe_consumed_packets = _resolve_auto_index_method(container, video_stream, stream_idx)
        if not probe_consumed_packets:
            # The probe short-circuited before demuxing, so the demuxer is still at the
            # first packet and any method can build from this container.
            return _build_index_and_metadata(
                container,
                video_stream,
                stream_idx,
                resolved,
                allow_header_fallback=allow_header_fallback,
            )

        if resolved == VideoIndexCreationMethod.FROM_HEADER:
            # FROM_HEADER ignores demuxer position, but its FULL_DEMUX fallback would
            # resume from wherever the probe stopped and silently drop the packets it
            # consumed. Deny that fallback here. The resolver already proved the header
            # complete, so the build does not repeat that check.
            return _build_index_and_metadata(
                container,
                video_stream,
                stream_idx,
                resolved,
                allow_header_fallback=False,
                header_proven_complete=True,
            )

    # Reached only when the probe consumed packets and the build needs a demuxer sitting
    # at the first packet: AUTO resolved to FULL_DEMUX (B-frame-free stream with a ctts
    # composition offset). Reopening is load-bearing because probing can grow a hybrid
    # header index. Passing an explicit method keeps this to a single retry.
    return make_index_and_metadata(
        data,
        stream_idx=stream_idx,
        video_format=video_format,
        index_method=VideoIndexCreationMethod.FULL_DEMUX,
        allow_header_fallback=allow_header_fallback,
    )


def _validate_stream_header(video_stream: av.video.stream.VideoStream, stream_idx: int) -> Fraction:
    """Validate stream header fields needed before packet indexing and return the time base."""
    if not video_stream.time_base:
        error_msg = f"Time base is None for video stream {stream_idx}"
        raise MissingTimeBaseError(error_msg)
    # Refuse non-positive dimensions from the stream header before demuxing;
    # this pre-empts the VideoMetadata gt(0) validators.
    if video_stream.width <= 0 or video_stream.height <= 0:
        error_msg = (
            f"video stream {stream_idx} has invalid dimensions: "
            f"width={video_stream.width}, height={video_stream.height}"
        )
        raise InvalidVideoDimensionsError(error_msg)
    return Fraction(video_stream.time_base.numerator, video_stream.time_base.denominator)


def _build_index_and_metadata(  # noqa: PLR0913 -- the open stream, its resolved method, and two header flags
    container: InputContainer,
    video_stream: av.video.stream.VideoStream,
    stream_idx: int,
    index_method: VideoIndexCreationMethod,
    *,
    allow_header_fallback: bool,
    header_proven_complete: bool = False,
) -> tuple[VideoIndex, VideoMetadata]:
    """Collect packet metadata from an open container and assemble the index/metadata pair.

    Args:
        container: already-open container positioned for indexing. ``FULL_DEMUX``
            requires the demuxer to still be at the first packet.
        video_stream: the video stream to index.
        stream_idx: index of that stream within the container.
        index_method: already-resolved method; ``AUTO`` is rejected.
        allow_header_fallback: see :func:`make_index_and_metadata`.
        header_proven_complete: the caller already proved the header index complete, as
            AUTO's resolver does before it returns ``FROM_HEADER``, so ``FROM_HEADER`` does
            not repeat that check.

    Returns:
        ``(index, metadata)`` as described on :func:`make_index_and_metadata`.

    Raises:
        MissingTimeBaseError: The stream declares no time base.
        InvalidVideoDimensionsError: The stream declares a non-positive width or height.
        NoValidPtsError: The stream contains no packets with valid PTS.
        NoKeyframeError: The stream contains no keyframes.
        DuplicatePtsError: The stream contains packets with duplicate PTS.
        HeaderIndexUnavailableError: ``allow_header_fallback`` is ``False`` and the header index is unusable.
        ValueError: ``index_method`` is unsupported.

    """
    time_base = _validate_stream_header(video_stream, stream_idx)

    match index_method:
        case VideoIndexCreationMethod.FULL_DEMUX:
            offset, size, pts, is_keyframe, is_discard, last_display_duration_ticks = _get_video_index_full_demux(
                container, stream_idx
            )
        case VideoIndexCreationMethod.FROM_HEADER:
            try:
                offset, size, pts, is_keyframe, is_discard, last_display_duration_ticks = (
                    *_get_video_index_from_header(video_stream, require_complete=not header_proven_complete),
                    None,
                )
            except HeaderIndexUnavailableError as e:
                if not allow_header_fallback:
                    raise
                logger.warning(
                    "FROM_HEADER unavailable for stream {} ({}); falling back to FULL_DEMUX",
                    stream_idx,
                    e,
                )
                offset, size, pts, is_keyframe, is_discard, last_display_duration_ticks = _get_video_index_full_demux(
                    container, stream_idx
                )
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
        raise NoValidPtsError(error_msg)

    if not is_keyframe_np.any():
        error_msg = f"video stream {stream_idx} contains no keyframes"
        raise NoKeyframeError(error_msg)

    # After the stable PTS sort, equal adjacent pts_ns values are the duplicates;
    # strictly increasing pts_ns also implies strictly increasing pts_stream
    # because pts_to_ns is monotone, pre-empting both VideoIndex validators.
    duplicate_count = int(np.count_nonzero(pts_ns_np[1:] == pts_ns_np[:-1]))
    if duplicate_count > 0:
        noun = "packet" if duplicate_count == 1 else "packets"
        error_msg = f"video stream {stream_idx} has {duplicate_count} {noun} repeating a PTS"
        raise DuplicatePtsError(error_msg)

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
        last_display_sample_duration_ticks=last_display_duration_ticks,
    )

    # Header entries carry no duration, so the final observed spacing supplies
    # the final frame's duration for bitrate estimation in both methods. A pause
    # before the final frame therefore counts once before it and once as its duration.
    duration_ns = 0
    if len(pts_ns_np) > 1:
        last_frame_spacing_ns = int(pts_ns_np[-1]) - int(pts_ns_np[-2])
        duration_ns = int(pts_ns_np[-1]) - int(pts_ns_np[0]) + last_frame_spacing_ns
    duration_s = duration_ns / 1_000_000_000.0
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

    ``AUTO`` resolves exactly as it does for :func:`make_index_and_metadata`, including
    refusing a short MOV/MP4 header index. ``FROM_HEADER`` reads no presentation timestamps,
    so its ``composition_offset`` is ``None``; that is exact only when ``AUTO`` chose it,
    having found no B-frames, a header index reaching the stream duration, and no composition
    offset in a bounded packet prefix. ``FULL_DEMUX`` reads every packet and reports ``pts - dts``.

    Args:
        data: Borrowed readable, seekable binary stream. The caller opens and closes it;
            container probing may change its position.
        stream_idx: index of the video stream to use (default: 0).
        index_method: how to collect per-sample fields; see :class:`VideoIndexCreationMethod`.
            Explicit ``FROM_HEADER`` falls back to ``FULL_DEMUX`` when unavailable.

    Returns:
        A :class:`VideoProbe` whose values are copies, safe to use after the source closes.

    Raises:
        HeaderIndexUnavailableError: ``AUTO`` finds a short MOV/MP4 header index.
        InvalidFrameByteRangeError: The selected MOV/MP4 video stream has an indexed byte range outside the source.
        IncompletePacketError: a demuxed packet lacks dts, pts, or byte position.
        MissingTimeBaseError: the selected video stream declares no time base.
        av.FFmpegError: libav cannot open or demux the source.

    """
    with open_video_container(data, stream_idx=stream_idx, options={"ignore_editlist": "1"}) as (
        container,
        video_stream,
    ):
        probe_consumed_packets = False
        header_proven_complete = False
        if index_method == VideoIndexCreationMethod.AUTO:
            index_method, probe_consumed_packets = _resolve_auto_index_method(container, video_stream, stream_idx)
            header_proven_complete = index_method == VideoIndexCreationMethod.FROM_HEADER

        if index_method == VideoIndexCreationMethod.FROM_HEADER:
            try:
                return probe_open_video_stream(
                    container,
                    stream_idx,
                    index_method,
                    require_complete_header=not header_proven_complete,
                )
            except HeaderIndexUnavailableError as e:
                logger.warning("FROM_HEADER unavailable for stream {} ({}); using FULL_DEMUX", stream_idx, e)
                index_method = VideoIndexCreationMethod.FULL_DEMUX

        if not probe_consumed_packets:
            return probe_open_video_stream(container, stream_idx, index_method)

    # AUTO's composition-offset probe consumed packets FULL_DEMUX must index; reopen once.
    return video_probe(data, stream_idx=stream_idx, index_method=VideoIndexCreationMethod.FULL_DEMUX)
