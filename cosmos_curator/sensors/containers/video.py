# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Open a borrowed video stream with PyAV, and convert its presentation timestamps to nanoseconds.

:func:`open_video_container` validates the selected MOV/MP4 video stream's indexed byte ranges against
the source size as the container opens and again as it closes, since libav can list a fragment's
samples only once its packets are read.
"""

from collections.abc import Generator
from contextlib import contextmanager
from fractions import Fraction
from typing import BinaryIO, cast, overload

import av
import numpy as np
import numpy.typing as npt
from av.container import InputContainer

from cosmos_curator.sensors.containers.mp4.errors import NoVideoStreamError
from cosmos_curator.sensors.containers.mp4.probing import _check_mov_mp4_frame_byte_ranges, mp4_track_id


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
