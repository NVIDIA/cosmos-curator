# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""File-like camera output uses the shared streaming encoder."""

import io
from collections.abc import Generator
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.sensors.containers.mp4.writer import write_mp4


def test_round_trip_is_streaming_and_keeps_sink_open() -> None:
    """Encode reused RGB storage in order, retaining the requested rational playback rate."""
    buffer = np.empty((16, 32, 3), dtype=np.uint8)
    closed = []

    def frames() -> Generator[npt.NDArray[np.uint8]]:
        try:
            for value in (0, 70, 140, 210):
                buffer[:] = value
                yield buffer
        finally:
            closed.append(True)

    with io.BytesIO() as sink:
        assert write_mp4(frames(), sink, fps=Fraction(30_000, 1001)) == 4
        assert closed == [True]
        assert not sink.closed
        sink.seek(0)
        with av.open(sink) as container:
            assert container.streams.video[0].average_rate == Fraction(30_000, 1001)
            means = [float(frame.to_ndarray(format="rgb24").mean()) for frame in container.decode(video=0)]
        np.testing.assert_allclose(means, [0, 70, 140, 210], atol=5)
        assert not sink.closed


@pytest.mark.parametrize("failure", ["producer", "shape", "empty", "settings"])
def test_failure_keeps_unbuffered_sink_open_and_closes_producer(tmp_path: Path, failure: str) -> None:
    """Leave partial-output cleanup to the caller and release the frame producer on failure."""
    closed = []

    def frames() -> Generator[npt.NDArray[np.uint8]]:
        try:
            if failure == "empty":
                return
            yield np.zeros((16, 32, 3), dtype=np.uint8)
            if failure == "producer":
                msg = "decode failed"
                raise RuntimeError(msg)
            yield np.zeros((20, 32, 3), dtype=np.uint8)
        finally:
            closed.append(True)

    with (tmp_path / "clip.mp4").open("wb", buffering=0) as sink:
        with pytest.raises((ValueError, RuntimeError), match=r"decode failed|shape|no frames|positive"):
            write_mp4(frames(), sink, fps=Fraction(0 if failure == "settings" else 30))
        assert not sink.closed
        # An iterator rejected before its first next() has no active generator body to finalize.
        assert closed == ([] if failure == "settings" else [True])


def test_rejects_existing_output() -> None:
    """Preserve existing bytes and release an active producer when rejecting the sink."""
    closed = []

    def frames() -> Generator[npt.NDArray[np.uint8]]:
        try:
            yield np.zeros((16, 32, 3), dtype=np.uint8)
            yield np.zeros((16, 32, 3), dtype=np.uint8)
        finally:
            closed.append(True)

    producer = frames()
    next(producer)
    with io.BytesIO(b"existing output") as sink:
        with pytest.raises(ValueError, match="empty"):
            write_mp4(producer, sink, fps=Fraction(30))
        assert sink.getvalue() == b"existing output"
        assert closed == [True]
