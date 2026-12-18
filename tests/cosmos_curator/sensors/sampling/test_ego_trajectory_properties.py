# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for nearest ego-trajectory pose alignment."""

import attrs
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.sensors.sampling.ego_trajectory import align_ego_trajectory_nearest
from cosmos_curator.sensors.sampling.nearest import nearest_timestamp_indices, timestamp_distance_ns
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy


@st.composite
def _ego_source_strategy(draw: st.DrawFn) -> EgoTrajectory:
    """Generate valid EgoTrajectory source batches with distinct poses and offset prior alignment grids."""
    n = draw(st.integers(min_value=1, max_value=15))
    origin = draw(st.integers(min_value=-(10**12), max_value=10**12))
    gaps = draw(st.lists(st.integers(min_value=1, max_value=10**9), min_size=n - 1, max_size=n - 1))
    sensor_ts = [origin]
    for g in gaps:
        sensor_ts.append(sensor_ts[-1] + g)
    sensor_arr = np.array(sensor_ts, dtype=np.int64)
    prior_align = sensor_arr + np.int64(draw(st.integers(min_value=-(10**6), max_value=10**6)))

    coord = st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)
    positions = np.array(
        [[draw(coord), draw(coord), draw(coord)] for _ in range(n)],
        dtype=np.float64,
    )
    # Unit quaternions generated from rotation angles around Z so every orientation is distinct and valid.
    angles = draw(
        st.lists(
            st.floats(min_value=-3.14, max_value=3.14, allow_nan=False, allow_infinity=False),
            min_size=n,
            max_size=n,
        )
    )
    orientations = np.array(
        [[0.0, 0.0, float(np.sin(a / 2.0)), float(np.cos(a / 2.0))] for a in angles],
        dtype=np.float64,
    )
    pose_valid = np.array(draw(st.lists(st.booleans(), min_size=n, max_size=n)), dtype=np.bool_)
    # EgoTrajectory requires invalid poses to carry zero position and the identity quaternion.
    positions[~pose_valid] = 0.0
    orientations[~pose_valid] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    return EgoTrajectory(
        align_timestamps_ns=prior_align,
        sensor_timestamps_ns=sensor_arr,
        positions_m=positions,
        orientations_xyzw=orientations,
        pose_valid=pose_valid,
        sequence_counter=np.arange(n, dtype=np.uint64) + np.uint64(100),
        frame="world_enu",
        clock="ego_clock",
    )


@given(
    source=_ego_source_strategy(),
    shift=st.integers(min_value=-(10**12), max_value=10**12),
    data=st.data(),
)
def test_align_ego_trajectory_nearest_copies_poses_verbatim_translates_and_enforces_max_delta(
    source: EgoTrajectory,
    shift: int,
    data: st.DataObject,
) -> None:
    """Nearest ego alignment copies poses unchanged, ignores prior alignment, translates, and enforces max_delta_ns."""
    low = int(source.sensor_timestamps_ns[0]) - 10**6
    high = int(source.sensor_timestamps_ns[-1]) + 10**6
    req = np.array(
        sorted(set(data.draw(st.lists(st.integers(min_value=low, max_value=high), min_size=0, max_size=16)))),
        dtype=np.int64,
    )

    if len(req) == 0:
        empty = align_ego_trajectory_nearest(source, req, policy=NearestTimestampPolicy(max_delta_ns=0))
        assert len(empty.align_timestamps_ns) == 0
        assert len(empty.positions_m) == 0
        return

    expected_idx = nearest_timestamp_indices(source.sensor_timestamps_ns, req)
    worst_delta = int(np.max(timestamp_distance_ns(source.sensor_timestamps_ns[expected_idx], req)))

    aligned = align_ego_trajectory_nearest(source, req, policy=NearestTimestampPolicy(max_delta_ns=worst_delta))
    np.testing.assert_array_equal(aligned.align_timestamps_ns, req)
    np.testing.assert_array_equal(aligned.sensor_timestamps_ns, source.sensor_timestamps_ns[expected_idx])
    np.testing.assert_array_equal(aligned.positions_m, source.positions_m[expected_idx])
    np.testing.assert_array_equal(aligned.orientations_xyzw, source.orientations_xyzw[expected_idx])
    np.testing.assert_array_equal(aligned.pose_valid, source.pose_valid[expected_idx])
    assert aligned.sequence_counter is not None
    assert source.sequence_counter is not None
    np.testing.assert_array_equal(aligned.sequence_counter, source.sequence_counter[expected_idx])

    # Independent of the source batch's previous alignment grid.
    realigned_source = attrs.evolve(source, align_timestamps_ns=source.sensor_timestamps_ns + np.int64(999_999))
    from_realigned = align_ego_trajectory_nearest(
        realigned_source, req, policy=NearestTimestampPolicy(max_delta_ns=worst_delta)
    )
    np.testing.assert_array_equal(from_realigned.sensor_timestamps_ns, aligned.sensor_timestamps_ns)
    np.testing.assert_array_equal(from_realigned.positions_m, aligned.positions_m)

    # Translation invariance.
    shifted_source = attrs.evolve(
        source,
        align_timestamps_ns=source.align_timestamps_ns + np.int64(shift),
        sensor_timestamps_ns=source.sensor_timestamps_ns + np.int64(shift),
    )
    shifted_aligned = align_ego_trajectory_nearest(
        shifted_source, req + np.int64(shift), policy=NearestTimestampPolicy(max_delta_ns=worst_delta)
    )
    np.testing.assert_array_equal(shifted_aligned.sensor_timestamps_ns, aligned.sensor_timestamps_ns + np.int64(shift))
    np.testing.assert_array_equal(shifted_aligned.positions_m, aligned.positions_m)

    # Exact max_delta_ns failure boundary.
    if worst_delta > 0:
        with pytest.raises(AlignmentError) as exc_info:
            align_ego_trajectory_nearest(source, req, policy=NearestTimestampPolicy(max_delta_ns=worst_delta - 1))
        assert exc_info.value.reason is AlignmentFailureReason.EGO_TRAJECTORY_MAX_DELTA_EXCEEDED
