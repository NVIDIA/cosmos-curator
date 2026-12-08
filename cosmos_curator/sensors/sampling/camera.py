# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: SLF001 -- camera windows reuse Sensor's indexed selection and decoding.
"""Share a camera decode pass across consecutive source windows."""

from collections.abc import Generator, Sequence
from contextlib import closing
from itertools import pairwise

import numpy as np

from cosmos_curator.sensors.data.camera import CameraData, CameraFrame
from cosmos_curator.sensors.sampling.window import window_positions
from cosmos_curator.sensors.sensor import Sensor


def read_camera_windows(
    camera: Sensor[object, CameraData], windows: Sequence[tuple[int, int]]
) -> Generator[CameraData]:
    """Read consecutive half-open source intervals through one decode pass.

    Consume each window before advancing. Closing either the current frame iterator or this
    iterator releases the pass. Frame buffers remain borrowed until iteration advances.
    """
    if not windows:
        return
    if any(start >= end for start, end in windows) or any(left[1] != right[0] for left, right in pairwise(windows)):
        msg = "camera windows must be nonempty, ordered, and consecutive"
        raise ValueError(msg)
    camera._require_query_support(np.array([windows[0][0], windows[-1][1] - 1], dtype=np.int64))
    positions = window_positions(camera._timestamps(), windows[0][0], windows[-1][1])
    batch = camera._indexed_batch(positions)
    timestamps = batch.sensor_timestamps_ns
    if np.any(timestamps[1:] < timestamps[:-1]):
        msg = "shared camera windows require nondecreasing source timestamps"
        raise ValueError(msg)
    remaining = 0

    with closing(batch.frames()) as decoded:

        def frames(count: int) -> Generator[CameraFrame]:
            nonlocal remaining
            try:
                for _ in range(count):
                    frame = next(decoded)
                    remaining -= 1
                    yield frame
            finally:
                if remaining:
                    decoded.close()

        for start, end in windows:
            left, right = np.searchsorted(timestamps, [start, end])
            remaining = int(right - left)
            with closing(frames(remaining)) as window_frames:
                yield CameraData(
                    timestamps[left:right],
                    batch.sensor_timestamps_ns[left:right],
                    walk=window_frames,
                    clock=batch.clock,
                    extrinsics=batch.extrinsics,
                )
                if remaining:
                    msg = "consume each camera window before requesting the next"
                    raise RuntimeError(msg)
