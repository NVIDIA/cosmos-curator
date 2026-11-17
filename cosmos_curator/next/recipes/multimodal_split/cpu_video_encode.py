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

"""Stream decoded RGB frames into MP4 files."""

from collections import deque
from collections.abc import Generator, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path
from typing import cast

import av
import numpy as np
import numpy.typing as npt

_RGB_CHANNELS = 3
_RGB_NDIM = 3
_PIXEL_FORMAT = "yuv420p"
# ``rate`` takes a Fraction; every rate this recipe accepts is a whole number of
# frames per second, so the denominator is always 1.
_RATE_DENOMINATOR = 1


def encode_frames_to_path(  # noqa: PLR0913 -- the encode settings are one flat group, not a nested one
    frames: Iterable[npt.NDArray[np.uint8]],
    path: Path,
    *,
    fps: int,
    encoder: str,
    bitrate: str,
    gop_size: int,
    faststart: bool,
    decode_pool: ThreadPoolExecutor | None = None,
) -> int:
    """Stream RGB frames to an MP4 and return the encoded frame count.

    Require nonempty uint8 frames of identical shape (H, W, 3); otherwise raise ValueError.
    decode_pool must be single-threaded; two-frame prefetch requires independently owned frame storage.
    Remove the destination if encoding fails.
    """
    try:
        with (
            nullcontext(iter(frames))
            if decode_pool is None
            else _prefetched_frames(iter(frames), decode_pool=decode_pool)
        ) as iterator:
            first = next(iterator, None)
            if first is None:
                msg = f"Refusing to write {path}: no frames were supplied"
                raise ValueError(msg)  # noqa: TRY301 -- remove any incomplete output on every failure
            _validate_frame(first, expected_shape=None)
            return _encode(
                _chain(first, iterator),
                path,
                fps=fps,
                encoder=encoder,
                bitrate=bitrate,
                gop_size=gop_size,
                faststart=faststart,
                shape=first.shape,
            )
    except BaseException:
        # A half-written MP4 is indistinguishable from a finished one to whatever
        # reads the output tree next, so a clip that fails leaves nothing behind.
        path.unlink(missing_ok=True)
        raise


def _encode(  # noqa: PLR0913
    frames: Iterable[npt.NDArray[np.uint8]],
    path: Path,
    *,
    fps: int,
    encoder: str,
    bitrate: str,
    gop_size: int,
    faststart: bool,
    shape: tuple[int, ...],
) -> int:
    height, width = int(shape[0]), int(shape[1])
    written = 0
    # faststart is a muxer setting rather than an encoder one, so it belongs to
    # the container and not to the stream below.
    options = {"movflags": "faststart"} if faststart else {}
    with av.open(str(path), mode="w", format="mp4", options=options) as container:
        # add_stream widens to a Video|Audio|Subtitle union for a non-literal
        # encoder name; only video encoders are ever requested here.
        stream = cast(
            "av.video.stream.VideoStream",
            container.add_stream(encoder, rate=Fraction(fps, _RATE_DENOMINATOR)),
        )
        stream.width = width
        stream.height = height
        stream.pix_fmt = _PIXEL_FORMAT
        stream.bit_rate = _parse_bitrate(bitrate)
        stream.gop_size = gop_size
        for frame in frames:
            _validate_frame(frame, expected_shape=shape)
            # ``from_numpy_buffer`` wraps the array rather than copying it into a
            # fresh AVFrame, which at 4K is a 24 MB copy per frame -- measured at
            # 10.8 ms against 0.6 ms, roughly 7% of a clip's wall clock. The
            # AVFrame holds a reference to the array, so it outlives this line for
            # as long as the encoder needs it. ``ascontiguousarray`` stays because
            # the wrap requires a contiguous buffer, and is a no-op when the frame
            # already is one.
            video_frame = av.VideoFrame.from_numpy_buffer(np.ascontiguousarray(frame), format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
            written += 1
        for packet in stream.encode(None):
            container.mux(packet)
    return written


@contextmanager
def _prefetched_frames(
    frames: Iterator[npt.NDArray[np.uint8]], *, decode_pool: ThreadPoolExecutor
) -> Iterator[Iterator[npt.NDArray[np.uint8]]]:
    """Decode on one thread with at most two prefetched frames; join before closing the source."""
    pool = decode_pool
    pending = deque(pool.submit(next, frames, None) for _ in range(2))

    def consume() -> Generator[npt.NDArray[np.uint8]]:
        while pending:
            frame = pending.popleft().result()
            if frame is None:
                return
            pending.append(pool.submit(next, frames, None))
            yield frame

    iterator = consume()
    try:
        yield iterator
    finally:
        iterator.close()
        for future in pending:
            future.cancel()
        wait(pending)
        pending.clear()
        if isinstance(frames, Generator):
            frames.close()


def _chain(first: npt.NDArray[np.uint8], rest: Iterable[npt.NDArray[np.uint8]]) -> Iterable[npt.NDArray[np.uint8]]:
    yield first
    yield from rest


def _validate_frame(frame: npt.NDArray[np.uint8], *, expected_shape: tuple[int, ...] | None) -> None:
    if expected_shape is None:
        if frame.ndim != _RGB_NDIM or frame.shape[2] != _RGB_CHANNELS:
            msg = f"frames must have shape (H, W, {_RGB_CHANNELS}), got shape {frame.shape}"
            raise ValueError(msg)
    elif frame.shape != expected_shape:
        msg = f"every frame in one clip must have shape {expected_shape}, got shape {frame.shape}"
        raise ValueError(msg)
    if frame.dtype != np.uint8:
        msg = f"frames must be uint8, got {frame.dtype}"
        raise ValueError(msg)


def _parse_bitrate(bitrate: str) -> int:
    """Convert an FFmpeg-style bitrate such as ``4M`` or ``800K`` to bits per second."""
    multipliers = {"K": 1_000, "M": 1_000_000}
    suffix = bitrate[-1].upper()
    if suffix in multipliers:
        return int(float(bitrate[:-1]) * multipliers[suffix])
    return int(float(bitrate))
