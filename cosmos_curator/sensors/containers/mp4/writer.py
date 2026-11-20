# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Encode RGB frames into a borrowed MP4 sink."""

import io
from collections.abc import Iterable
from contextlib import ExitStack
from fractions import Fraction
from itertools import chain
from typing import BinaryIO, cast

import av
import numpy as np
import numpy.typing as npt


def encode_rgb_frames(  # noqa: PLR0913 -- one stream's codec and timing settings.
    frames: Iterable[npt.NDArray[np.uint8]],
    container: av.container.OutputContainer,
    *,
    fps: Fraction,
    encoder: str,
    bitrate_bps: int,
    gop_size: int,
) -> int:
    """Encode nonempty, equally shaped uint8 RGB frames at a constant playback rate.

    Consume frames individually, flush delayed packets, and leave the container open.
    The caller owns container creation, finalization, and partial-output cleanup.
    """
    if fps <= 0 or bitrate_bps <= 0 or gop_size <= 0:
        msg = "fps, bitrate_bps, and gop_size must be positive"
        raise ValueError(msg)
    iterator = iter(frames)
    first = next(iterator, None)
    if first is None:
        msg = "no frames were supplied"
        raise ValueError(msg)
    if first.ndim != 3 or first.shape[2] != 3:  # noqa: PLR2004 -- RGB image dimensions.
        msg = f"frames must have shape (H, W, 3), got shape {first.shape}"
        raise ValueError(msg)
    shape = first.shape
    stream = cast("av.video.stream.VideoStream", container.add_stream(encoder, rate=fps))
    stream.width, stream.height = int(shape[1]), int(shape[0])
    stream.pix_fmt = "yuv420p"
    stream.bit_rate = bitrate_bps
    stream.gop_size = gop_size
    written = 0
    for frame in chain((first,), iterator):
        if frame.shape != shape:
            msg = f"every frame in one clip must have shape {shape}, got shape {frame.shape}"
            raise ValueError(msg)
        if frame.dtype != np.uint8:
            msg = f"frames must be uint8, got {frame.dtype}"
            raise ValueError(msg)
        # Wrap contiguous RGB storage without copying the full frame.
        video_frame = av.VideoFrame.from_numpy_buffer(np.ascontiguousarray(frame), format="rgb24")
        for packet in stream.encode(video_frame):
            container.mux(packet)
        written += 1
    for packet in stream.encode(None):
        container.mux(packet)
    return written


def write_mp4(  # noqa: PLR0913 -- one stream's output and encoding settings.
    frames: Iterable[npt.NDArray[np.uint8]],
    sink: BinaryIO,
    *,
    fps: Fraction,
    encoder: str = "libopenh264",
    bitrate_bps: int = 8_000_000,
    gop_size: int = 30,
) -> int:
    """Write one encoded frame per RGB input; return the frame count.

    Borrow an empty, writable, seekable sink at offset zero. Consume and close the input
    iterator, leaving the sink open on success or failure. The caller owns source timing
    and identity metadata, flushing, publication, and partial-output cleanup.
    """
    iterator = iter(frames)
    with ExitStack() as resources:
        if close := getattr(iterator, "close", None):
            resources.callback(close)
        if not sink.writable() or not sink.seekable() or sink.tell() != 0:
            msg = "MP4 sink must be writable, seekable, and empty at offset zero"
            raise ValueError(msg)
        size = sink.seek(0, io.SEEK_END)
        sink.seek(0)
        if size:
            msg = "MP4 sink must be empty"
            raise ValueError(msg)
        container = resources.enter_context(av.open(sink, mode="w", format="mp4"))
        return encode_rgb_frames(
            iterator, container, fps=fps, encoder=encoder, bitrate_bps=bitrate_bps, gop_size=gop_size
        )
