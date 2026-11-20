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

"""Write local MP4s with optional decode prefetch and partial-file cleanup."""

from collections import deque
from collections.abc import Generator, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.containers.mp4.writer import encode_rgb_frames


def encode_frames_to_path(  # noqa: PLR0913 -- the encode settings are one flat group, not a nested one
    frames: Iterable[npt.NDArray[np.uint8]],
    path: Path,
    *,
    fps: int | Fraction,
    encoder: str,
    bitrate: str,
    gop_size: int,
    faststart: bool,
    decode_pool: ThreadPoolExecutor | None = None,
) -> int:
    """Encode equally shaped uint8 RGB frames; return the count and remove output on failure.

    ``fps`` defines the constant playback rate. ``decode_pool`` enables two-frame prefetch
    and requires input frames with independent storage. ``faststart`` places the MP4 index
    ahead of the media.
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
            return _encode(
                _chain(first, iterator),
                path,
                fps=fps,
                encoder=encoder,
                bitrate=bitrate,
                gop_size=gop_size,
                faststart=faststart,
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
    fps: int | Fraction,
    encoder: str,
    bitrate: str,
    gop_size: int,
    faststart: bool,
) -> int:
    # faststart is a muxer setting rather than an encoder one, so it belongs to
    # the container and not to the stream below.
    options = {"movflags": "faststart"} if faststart else {}
    with av.open(str(path), mode="w", format="mp4", options=options) as container:
        return encode_rgb_frames(
            frames,
            container,
            fps=Fraction(fps),
            encoder=encoder,
            bitrate_bps=_parse_bitrate(bitrate),
            gop_size=gop_size,
        )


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


def _parse_bitrate(bitrate: str) -> int:
    """Convert an FFmpeg-style bitrate such as ``4M`` or ``800K`` to bits per second."""
    multipliers = {"K": 1_000, "M": 1_000_000}
    suffix = bitrate[-1].upper()
    if suffix in multipliers:
        return int(float(bitrate[:-1]) * multipliers[suffix])
    return int(float(bitrate))
