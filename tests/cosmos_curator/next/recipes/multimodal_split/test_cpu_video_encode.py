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

"""Tests for writing decoded frames to an MP4."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace
from typing import Any

import av
import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.next.recipes.multimodal_split import cpu_video_encode
from cosmos_curator.next.recipes.multimodal_split.cpu_video_encode import _parse_bitrate, encode_frames_to_path

_WIDTH = 32
_HEIGHT = 16
_ENCODER = "libopenh264"
_BITRATE = "400K"
_GOP = 10


def test_decode_prefetch_is_bounded_and_encoder_failure_closes_the_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The encoder can overlap decoding without retaining a clip or abandoning a producer."""
    three_ready = Event()
    closed = Event()
    produced: list[int] = []
    producer_threads: set[int] = set()

    def frames() -> Iterator[npt.NDArray[np.uint8]]:
        try:
            for value in range(20):
                producer_threads.add(get_ident())
                produced.append(value)
                if len(produced) == 3:
                    three_ready.set()
                yield _frame(value)
        finally:
            closed.set()

    def fail_encoder(frames: Iterator[npt.NDArray[np.uint8]], *_args: Any, **_kwargs: Any) -> int:  # noqa: ANN401 -- encoder spy
        assert int(next(frames)[0, 0, 0]) == 0
        assert three_ready.wait(timeout=3)
        assert produced == [0, 1, 2]
        assert producer_threads != {get_ident()}
        message = "controlled encoder failure"
        raise ValueError(message)

    monkeypatch.setattr(cpu_video_encode, "_encode", fail_encoder)
    path = tmp_path / "clip.mp4"
    with ThreadPoolExecutor(max_workers=1) as decode_pool:
        with pytest.raises(ValueError, match="controlled encoder failure"):
            encode_frames_to_path(
                frames(),
                path,
                fps=30,
                encoder=_ENCODER,
                bitrate=_BITRATE,
                gop_size=_GOP,
                faststart=False,
                decode_pool=decode_pool,
            )
        assert closed.is_set()
        assert decode_pool.submit(lambda: 1).result(timeout=3) == 1
    assert not path.exists()


def test_prefetch_propagates_decode_failure_and_joins_the_decoder(tmp_path: Path) -> None:
    """A decoder exception reaches the caller and leaves no partial MP4 or active producer."""
    closed = Event()

    def frames() -> Iterator[npt.NDArray[np.uint8]]:
        try:
            yield _frame(0)
            message = "controlled decoder failure"
            raise ValueError(message)
        finally:
            closed.set()

    path = tmp_path / "clip.mp4"
    with ThreadPoolExecutor(max_workers=1) as decode_pool:
        with pytest.raises(ValueError, match="controlled decoder failure"):
            encode_frames_to_path(
                frames(),
                path,
                fps=30,
                encoder=_ENCODER,
                bitrate=_BITRATE,
                gop_size=_GOP,
                faststart=False,
                decode_pool=decode_pool,
            )
        assert decode_pool.submit(closed.is_set).result(timeout=3)
    assert not path.exists()


def _frame(value: int) -> npt.NDArray[np.uint8]:
    return np.full((_HEIGHT, _WIDTH, 3), value, dtype=np.uint8)


def _decoded_frame_count(path: Path) -> int:
    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


def test_frames_are_written_at_the_requested_geometry_and_rate(tmp_path: Path) -> None:
    """The written file is playable and carries what the caller handed over."""
    path = tmp_path / "clip.mp4"

    written = encode_frames_to_path(
        (_frame(index * 8) for index in range(10)),
        path,
        fps=30,
        encoder=_ENCODER,
        bitrate=_BITRATE,
        gop_size=_GOP,
        faststart=False,
    )

    assert written == 10
    assert _decoded_frame_count(path) == 10
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert (stream.codec_context.width, stream.codec_context.height) == (_WIDTH, _HEIGHT)
        assert stream.average_rate == 30


def test_each_frame_is_encoded_before_the_next_is_pulled(tmp_path: Path) -> None:
    """Bounding peak memory is the point of interval batching, so the clip is never collected.

    The generator yields one buffer over and over, rewriting it in place each
    time. An encoder that consumes a frame before pulling the next sees four
    different images; one that collects them first holds four references to the
    same buffer and sees the last value four times over.
    """
    buffer = np.zeros((_HEIGHT, _WIDTH, 3), dtype=np.uint8)

    def frames() -> Iterator[npt.NDArray[np.uint8]]:
        for value in (0, 70, 140, 210):
            buffer[:] = value
            yield buffer

    path = tmp_path / "clip.mp4"
    encode_frames_to_path(frames(), path, fps=30, encoder=_ENCODER, bitrate=_BITRATE, gop_size=_GOP, faststart=False)

    with av.open(str(path)) as container:
        means = [float(frame.to_ndarray(format="rgb24").mean()) for frame in container.decode(video=0)]
    assert len(means) == 4
    assert means == sorted(means)
    assert means[-1] - means[0] > 100


def test_a_failure_part_way_through_leaves_no_partial_file(tmp_path: Path) -> None:
    """A clip that cannot be finished must not look like output to whatever reads the tree next."""
    path = tmp_path / "clip.mp4"
    frames = iter([_frame(10), _frame(20), np.full((_HEIGHT * 2, _WIDTH, 3), 30, dtype=np.uint8)])

    with pytest.raises(ValueError, match="shape"):
        encode_frames_to_path(frames, path, fps=30, encoder=_ENCODER, bitrate=_BITRATE, gop_size=_GOP, faststart=False)

    assert not path.exists()


def test_a_producer_that_raises_leaves_no_partial_file(tmp_path: Path) -> None:
    """The same holds when the failure comes from upstream decoding rather than from a bad frame."""
    path = tmp_path / "clip.mp4"

    def frames() -> Iterator[npt.NDArray[np.uint8]]:
        yield _frame(10)
        msg = "decode failed"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="decode failed"):
        encode_frames_to_path(
            frames(), path, fps=30, encoder=_ENCODER, bitrate=_BITRATE, gop_size=_GOP, faststart=False
        )

    assert not path.exists()


def test_writing_no_frames_is_rejected(tmp_path: Path) -> None:
    """An empty MP4 is not a clip; a caller reaching here with nothing has already gone wrong."""
    path = tmp_path / "clip.mp4"

    with pytest.raises(ValueError, match="no frames"):
        encode_frames_to_path(
            iter(()), path, fps=30, encoder=_ENCODER, bitrate=_BITRATE, gop_size=_GOP, faststart=False
        )

    assert not path.exists()


def test_a_frame_that_changes_shape_mid_clip_is_rejected(tmp_path: Path) -> None:
    """Geometry is fixed by the first frame, so a later mismatch is a defect and not a resize."""
    frames = iter([_frame(10), np.full((_HEIGHT * 2, _WIDTH, 3), 20, dtype=np.uint8)])

    with pytest.raises(ValueError, match="shape"):
        encode_frames_to_path(
            frames, tmp_path / "clip.mp4", fps=30, encoder=_ENCODER, bitrate=_BITRATE, gop_size=_GOP, faststart=False
        )


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.int8])
def test_a_frame_that_is_not_uint8_is_rejected(tmp_path: Path, dtype: type) -> None:
    """Pixel depth is not inferable from shape, so a wider frame fails by name here.

    Left through, it reaches PyAV's own converter and fails there instead --
    same outcome, but with a message about a format string rather than about the
    caller's frames.
    """
    frames = iter([np.zeros((_HEIGHT, _WIDTH, 3), dtype=dtype)])

    with pytest.raises(ValueError, match="frames must be uint8"):
        encode_frames_to_path(
            frames, tmp_path / "clip.mp4", fps=30, encoder=_ENCODER, bitrate=_BITRATE, gop_size=_GOP, faststart=False
        )


@pytest.mark.parametrize(
    ("bitrate", "expected"), [("400K", 400_000), ("4M", 4_000_000), ("1.5M", 1_500_000), ("900", 900)]
)
def test_a_bitrate_string_converts_to_bits_per_second(bitrate: str, expected: int) -> None:
    """K and M are decimal multipliers here, matching how FFmpeg reads the same strings."""
    assert _parse_bitrate(bitrate) == expected


def test_the_requested_bitrate_reaches_the_encoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The configured bitrate is set on the stream before the first frame is encoded."""
    stream = SimpleNamespace(bit_rate=None)
    frame_bitrates: list[int] = []

    def encode(frame: av.VideoFrame | None) -> tuple[av.Packet, ...]:
        if frame is not None:
            frame_bitrates.append(stream.bit_rate)
        return ()

    stream.encode = encode
    container = SimpleNamespace(add_stream=lambda *_args, **_kwargs: stream)
    monkeypatch.setattr(av, "open", lambda *_args, **_kwargs: nullcontext(container))

    encode_frames_to_path(
        iter([_frame(0)]), tmp_path / "clip.mp4", fps=30, encoder=_ENCODER, bitrate="8M", gop_size=_GOP, faststart=False
    )

    assert frame_bitrates == [8_000_000]


def test_higher_bitrate_increases_encoded_size(tmp_path: Path) -> None:
    """OpenH264 produces a larger MP4 at a higher bitrate for the same detailed frames."""
    rng = np.random.default_rng(0)
    # Use a larger frame so OpenH264 can encode the 8M case within its level limits.
    noise = [rng.integers(0, 256, (192, 256, 3), dtype=np.uint8) for _ in range(30)]

    def size_at(bitrate: str) -> int:
        path = tmp_path / f"{bitrate}.mp4"
        encode_frames_to_path(
            iter(noise), path, fps=30, encoder=_ENCODER, bitrate=bitrate, gop_size=_GOP, faststart=False
        )
        return path.stat().st_size

    assert size_at("8M") > size_at("50K") * 2


def test_a_non_rgb_frame_is_rejected(tmp_path: Path) -> None:
    """Channel order is not inferable, so a wrong-shaped array fails rather than being reinterpreted."""
    frames = iter([np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)])

    with pytest.raises(ValueError, match="shape"):
        encode_frames_to_path(
            frames, tmp_path / "clip.mp4", fps=30, encoder=_ENCODER, bitrate=_BITRATE, gop_size=_GOP, faststart=False
        )


def test_gop_size_places_keyframes_where_it_was_asked_to(tmp_path: Path) -> None:
    """Counting keyframes is the only assertion that fails when the setting is ignored.

    libav accepts encoder settings it does not implement and silently drops them
    -- ``crf`` is one, and libopenh264 encodes byte-identical output for every
    value of it. Asserting the file merely encodes would pass in that case, so
    this reads the keyframes back out.
    """
    path = tmp_path / "clip.mp4"

    encode_frames_to_path(
        (_frame(index * 4) for index in range(30)),
        path,
        fps=30,
        encoder=_ENCODER,
        bitrate=_BITRATE,
        gop_size=10,
        faststart=False,
    )

    with av.open(str(path)) as container:
        keyframes = sum(1 for frame in container.decode(video=0) if frame.key_frame)
    assert keyframes == 3


def test_faststart_puts_the_index_before_the_media(tmp_path: Path) -> None:
    """``faststart`` is a muxer option, so the proof is where ``moov`` lands in the bytes.

    Without it the index is written last, and a reader over object storage pays a
    second range request to find it.
    """
    trailing = tmp_path / "trailing.mp4"
    leading = tmp_path / "leading.mp4"
    for path, faststart in ((trailing, False), (leading, True)):
        encode_frames_to_path(
            (_frame(index * 4) for index in range(10)),
            path,
            fps=30,
            encoder=_ENCODER,
            bitrate=_BITRATE,
            gop_size=10,
            faststart=faststart,
        )

    assert trailing.read_bytes().find(b"moov") > trailing.read_bytes().find(b"mdat")
    assert leading.read_bytes().find(b"moov") < leading.read_bytes().find(b"mdat")
