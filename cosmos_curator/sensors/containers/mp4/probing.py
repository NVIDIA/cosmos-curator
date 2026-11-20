# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Probe MP4 headers and packets with PyAV."""

from fractions import Fraction
from typing import Any

import av
import numpy as np
import numpy.typing as npt
from av.container import InputContainer

from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod


class HeaderIndexUnavailableError(ValueError):
    """Header-based packet indexing is unavailable for this stream."""


def mp4_track_id(stream: av.stream.Stream) -> int:
    """Return *stream*'s MP4 track ID as the container stores it, an unsigned 32-bit integer.

    libav reads ``tkhd``'s track ID into a signed int, so IDs of 2**31 and above come back negative.
    """
    return stream.id & 0xFFFFFFFF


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
    if video_stream.time_base is None:
        msg = f"Time base is None for video stream {video_stream.index}"
        raise ValueError(msg)
    codec_context = video_stream.codec_context
    return VideoProbe(
        index_method=index_method,
        time_base=video_stream.time_base,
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
