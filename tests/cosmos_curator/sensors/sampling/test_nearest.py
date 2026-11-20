# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nearest selection operates on timestamps independently of measurement type."""

import numpy as np
import pytest

from cosmos_curator.sensors.exceptions import AlignmentError
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy


def test_midpoints_repeated_selections_and_epoch_precision() -> None:
    """Preserve ties and repeated selections without converting timestamps to floats."""
    origin = 1_700_000_000_000_000_000
    positions = NearestTimestampSampler().select(
        origin + np.array([0, 10, 30], dtype=np.int64),
        origin + np.array([-1, 0, 5, 6, 20, 31], dtype=np.int64),
        policy=NearestTimestampPolicy(),
    )
    np.testing.assert_array_equal(positions, [0, 0, 0, 1, 1, 2])


def test_signed_int64_distance_does_not_wrap() -> None:
    """Tolerance and nearest selection remain correct across both int64 extremes."""
    limits = np.iinfo(np.int64)
    timestamps = np.array([limits.min, limits.max], dtype=np.int64)
    sampler = NearestTimestampSampler()
    np.testing.assert_array_equal(
        sampler.select(timestamps, np.array([-1, 0], dtype=np.int64), policy=NearestTimestampPolicy()), [0, 1]
    )
    with pytest.raises(AlignmentError, match="max_delta_ns"):
        sampler.select(timestamps, np.array([0], dtype=np.int64), policy=NearestTimestampPolicy(max_delta_ns=1))
