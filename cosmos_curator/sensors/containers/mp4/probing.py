# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe MP4 headers and packets with PyAV.

Two readers list one video stream's packets without decoding:

    open container --> validate the selected MOV/MP4 video stream's indexed byte ranges (again on close)
      +--> header index (FROM_HEADER): libav's index entries, as parsed at open
      |      -> reads the last indexed packet, seeks back to the first; trusted only when complete
      +--> full demux (FULL_DEMUX): every packet, in decode order
             -> always complete, at the cost of reading the whole stream

This module owns the rule that decides when a header index may stand in for a full demux.
:func:`probe_open_video_stream` returns the decode-order ``VideoProbe``, with stored timestamps when
the container is opened with ``ignore_editlist``. Full demux takes any container libav opens; only the
MOV/MP4 demuxer uses the trusted header path.
"""

from fractions import Fraction
from typing import Any

import av
import numpy as np
import numpy.typing as npt
from av.container import InputContainer

from cosmos_curator.sensors.containers.mp4.errors import InvalidFrameByteRangeError, MissingTimeBaseError
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod

# Packets read after the completeness check's seek to the last indexed timestamp. The seek
# lands at or just before that packet, so a short scan finds it; a miss leaves the index
# unproven instead of reading on toward the end of the file.
_LAST_PACKET_LOOKUP_PACKETS = 8


class HeaderIndexUnavailableError(ValueError):
    """Header-based packet indexing is unavailable for this stream."""


def mp4_track_id(stream: av.stream.Stream) -> int:
    """Return *stream*'s MP4 track ID as the container stores it, an unsigned 32-bit integer.

    libav reads ``tkhd``'s track ID into a signed int, so IDs of 2**31 and above come back negative.
    """
    return stream.id & 0xFFFFFFFF


def check_frame_byte_ranges(offset: npt.NDArray[np.int64], size: npt.NDArray[np.int64], file_size: int) -> None:
    """Raise unless every frame's byte range ``[offset, offset + size)`` lies within the source.

    Raises:
        InvalidFrameByteRangeError: Naming the first frame whose range does not.

    """
    # Subtract from the file size to avoid overflowing int64 when a range extends past EOF.
    remaining = file_size - offset.clip(min=0)
    invalid = (offset < 0) | (size < 0) | (size > remaining)
    if invalid.any():
        index = int(invalid.argmax())
        start, length = int(offset[index]), int(size[index])
        msg = f"Frame {index} has byte range [{start}, {start + length}) outside media size {file_size}"
        raise InvalidFrameByteRangeError(msg)


def _check_mov_mp4_frame_byte_ranges(video_stream: av.video.stream.VideoStream, file_size: int) -> None:
    """Validate *video_stream*'s libav index entries against the source size when the container is MOV/MP4."""
    container_names = set(video_stream.container.format.name.split(","))
    if not container_names.intersection({"mov", "mp4"}):
        return
    # PyAV exposes CFFI index entries at runtime; stubs omit ``index_entries``.
    stream_index: Any = video_stream
    index_entries = getattr(stream_index, "index_entries", None)
    if index_entries is None:
        return
    # PyAV builds a new Python object on every index-entry access, so both fields are read from one
    # access; a separate pass per field, np.fromiter included, would build every object twice.
    offsets: list[int] = []
    sizes: list[int] = []
    for entry in index_entries:
        offsets.append(entry.pos)
        sizes.append(entry.size)
    check_frame_byte_ranges(np.asarray(offsets, dtype=np.int64), np.asarray(sizes, dtype=np.int64), file_size)


def _header_index_is_complete(video_stream: av.video.stream.VideoStream) -> bool:
    """Return whether libav's header index covers *video_stream* through its declared duration.

    Only a header index proven complete may stand in for a full demux. False means its final indexed
    packet does not establish coverage through the declared duration; the body lists each layout.
    """
    container_names = set(video_stream.container.format.name.split(","))
    if not container_names.intersection({"mov", "mp4"}):
        return False
    # PyAV exposes CFFI index entries at runtime; stubs omit ``index_entries``.
    stream_index: Any = video_stream
    index_entries = getattr(stream_index, "index_entries", None)
    entries = [] if index_entries is None else list(index_entries)
    stream_duration: int | None = video_stream.duration
    # libav's index holds only the packets the demuxer has parsed so far, so a non-empty index is
    # no proof of a complete one; coverage through the stream's declared duration is that proof:
    #   - Classic MP4 / MOV: libav normally indexes every sample of the moov sample table at open,
    #     so the last entry reaches the declared duration.
    #   - Matroska / WebM: seeded from cues, keyframes only, each entry with size 0; not MOV/MP4,
    #     so this check fails before inspecting entries.
    #   - Fragmented MP4: a fragment's samples are added only when the demuxer reaches its moof.
    #     With a sidx libav stops reading at open and the index is short; without one it reads
    #     every moof at open.
    #   - Hybrid MP4, first samples in moov and the rest in fragments: declares the moov samples.
    #     It passes without a sidx and fails with one because the open-time index ends early.
    # A hybrid MP4 with a sidx therefore fails instead of returning only its initial samples.
    # Read the last indexed packet to include its actual duration, then seek back to the first
    # indexed packet so a later full demux on this container still sees every packet.
    if not entries or stream_duration is None or stream_duration <= 0:
        return False
    first_timestamp: int = min(entry.timestamp for entry in entries)
    last_timestamp: int = max(entry.timestamp for entry in entries)
    container: Any = video_stream.container
    last_packet_duration: int | None = None
    seek_happened = False
    try:
        container.seek(last_timestamp, stream=video_stream, any_frame=True, backward=True)
        seek_happened = True
        packets = (packet for packet in container.demux(video_stream) if packet.size)
        for inspected_packets, packet in enumerate(packets, start=1):
            if packet.dts == last_timestamp and packet.duration is not None:
                last_packet_duration = int(packet.duration)
                break
            if inspected_packets >= _LAST_PACKET_LOOKUP_PACKETS:
                break
    finally:
        if seek_happened:
            container.seek(first_timestamp, stream=video_stream, any_frame=True, backward=True)
    if last_packet_duration is None:
        return False
    return last_timestamp - first_timestamp + last_packet_duration >= stream_duration


def _get_video_index_from_header(
    video_stream: av.video.stream.VideoStream,
    *,
    require_complete: bool = True,
) -> tuple[list[int], list[int], list[int], list[bool], list[bool]]:
    """Build packet lists from header index entries (``VideoIndexCreationMethod.FROM_HEADER``).

    Args:
        video_stream: the stream whose header index to read.
        require_complete: refuse an index :func:`_header_index_is_complete` cannot prove
            complete. Pass ``False`` only when the caller compares the result with a full demux.

    Raises:
        HeaderIndexUnavailableError: If the stream exposes no ``index_entries``, an empty
            one, or, with *require_complete*, one :func:`_header_index_is_complete` cannot
            prove complete, and callers should retry with full demux.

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

    if require_complete and not _header_index_is_complete(video_stream):
        msg = "stream header index ends before the stream's duration; retry with FULL_DEMUX"
        raise HeaderIndexUnavailableError(msg)

    return offset, size, pts, is_keyframe, is_discard


def _average_frame_rate(video_stream: av.video.stream.VideoStream) -> Fraction:
    """Return the stream's nominal frame rate, or ``Fraction(0)`` when unknown."""
    avg_rate = video_stream.average_rate
    # Defensive code, denominator should never be zero, handle it anyway
    if avg_rate and avg_rate.denominator != 0:
        return Fraction(avg_rate.numerator, avg_rate.denominator)
    return Fraction(0)


class IncompletePacketError(ValueError):
    """A demuxed packet lacks its decode timestamp, presentation timestamp, or byte position.

    :func:`probe_open_video_stream` refuses the stream rather than dropping the packet: an index
    with one row per sample would silently misdescribe every sample after a dropped one.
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
        raise MissingTimeBaseError(msg)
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
    container: InputContainer,
    stream_idx: int,
    index_method: VideoIndexCreationMethod,
    *,
    require_complete_header: bool = True,
) -> VideoProbe:
    """Index one video stream of an already-open container in decode order, without fallback.

    ``FROM_HEADER`` reads the last indexed packet for its completeness check and seeks back to the
    first, so a ``FULL_DEMUX`` of the same container afterwards still sees every packet.
    ``FULL_DEMUX`` needs the demuxer still at the first packet. Open the container with
    ``ignore_editlist`` for one row per stored sample with stored timestamps; otherwise libav applies
    the edit list, shifting timestamps, marking retained samples it does not present as discarded,
    and possibly omitting stored samples entirely.

    Args:
        container: already-open container holding the stream.
        stream_idx: index of the stream among the container's video streams.
        index_method: ``FROM_HEADER`` or ``FULL_DEMUX``.
        require_complete_header: for ``FROM_HEADER``, refuse a header index that cannot be shown to
            list every packet. Pass ``False`` only when the caller compares the result with a
            ``FULL_DEMUX`` of the same container.

    Returns:
        A :class:`VideoProbe` whose values are copies, safe to use after the container closes.

    Raises:
        HeaderIndexUnavailableError: ``FROM_HEADER`` and the stream's header index is missing, empty,
            or, with *require_complete_header*, cannot be shown to list every packet; retry with
            ``FULL_DEMUX`` for a full scan.
        IncompletePacketError: a demuxed packet lacks dts, pts, or byte position.
        MissingTimeBaseError: the stream declares no time base.
        ValueError: *index_method* is neither ``FROM_HEADER`` nor ``FULL_DEMUX``.
        av.FFmpegError: libav cannot demux the stream.

    """
    video_stream = container.streams.video[stream_idx]
    match index_method:
        case VideoIndexCreationMethod.FROM_HEADER:
            offset, size, dts, is_keyframe, is_discard = _get_video_index_from_header(
                video_stream,
                require_complete=require_complete_header,
            )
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
            # mypy accepts an unreachable guard only as a lone raise statement.
            raise ValueError(f"unsupported index_method: {index_method!r}")  # noqa: EM102
