# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nearest timestamp selection and distance checks."""

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.data._validation import require_strictly_increasing
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy, require_nearest_timestamp_policy

# Flips the sign bit, which maps int64 onto uint64 in the same order: INT64_MIN
# to 0 and INT64_MAX to 2**64 - 1.
_SIGN_BIT = np.uint64(0x8000000000000000)


def timestamp_distance_ns(left: npt.NDArray[np.int64], right: npt.NDArray[np.int64]) -> npt.NDArray[np.uint64]:
    """Return exact elementwise distances across the signed-int64 timestamp range."""
    unsigned_left = np.ascontiguousarray(left).view(np.uint64) ^ _SIGN_BIT
    unsigned_right = np.ascontiguousarray(right).view(np.uint64) ^ _SIGN_BIT
    return np.where(unsigned_left > unsigned_right, unsigned_left - unsigned_right, unsigned_right - unsigned_left)


def nearest_timestamp_indices(
    source_timestamps_ns: npt.NDArray[np.int64],
    requested_timestamps_ns: npt.NDArray[np.int64],
    *,
    source_name: str = "source_timestamps_ns",
    requested_name: str = "requested_timestamps_ns",
) -> npt.NDArray[np.int64]:
    """Return the nearest source-timestamp index for every requested timestamp.

    Both timestamp arrays must be strictly increasing. Midpoint ties select the
    earlier source timestamp. This low-level operation has no sensor, clip,
    sampling-window, or policy semantics; callers apply their own locality and
    tolerance rules around it.
    """
    if len(source_timestamps_ns) == 0:
        msg = f"{source_name} must be non-empty"
        raise ValueError(msg)
    if len(requested_timestamps_ns) == 0:
        msg = f"{requested_name} must be non-empty"
        raise ValueError(msg)

    require_strictly_increasing(source_name, source_timestamps_ns)
    require_strictly_increasing(requested_name, requested_timestamps_ns)

    if len(source_timestamps_ns) == 1:
        return np.zeros_like(requested_timestamps_ns, dtype=np.int64)

    right_indices = np.searchsorted(source_timestamps_ns, requested_timestamps_ns)
    right_indices = np.clip(right_indices, 1, len(source_timestamps_ns) - 1)
    nearest_indices = right_indices - 1

    left_timestamps_ns = source_timestamps_ns[nearest_indices]
    right_timestamps_ns = source_timestamps_ns[right_indices]
    right_is_closer = timestamp_distance_ns(requested_timestamps_ns, right_timestamps_ns) < timestamp_distance_ns(
        requested_timestamps_ns, left_timestamps_ns
    )
    nearest_indices[right_is_closer] = right_indices[right_is_closer]
    return nearest_indices.astype(np.int64)


class NearestTimestampSampler:
    """Select nearest source positions using only indexed timestamps."""

    def supports(self, policy: object) -> bool:
        """Accept nearest-timestamp policies."""
        return isinstance(policy, NearestTimestampPolicy)

    def select(
        self, timestamps_ns: npt.NDArray[np.int64], references_ns: npt.NDArray[np.int64], *, policy: object
    ) -> npt.NDArray[np.int64]:
        """Return the source position serving each reference, including repeated selections."""
        nearest = require_nearest_timestamp_policy(policy, sensor_name="NearestTimestampSampler")
        if not len(references_ns):
            return np.empty(0, dtype=np.int64)
        positions = nearest_timestamp_indices(timestamps_ns, references_ns)
        distances = timestamp_distance_ns(timestamps_ns[positions], references_ns)
        if nearest.max_delta_ns is not None and np.any(distances > nearest.max_delta_ns):
            msg = f"nearest observation exceeds max_delta_ns={nearest.max_delta_ns}"
            raise AlignmentError(AlignmentFailureReason.TOLERANCE_EXCEEDED, msg, align_timestamps_ns=references_ns)
        return positions
