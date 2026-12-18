# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for LiDAR point windowing and whole-sweep association."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.sensors.data.lidar import LidarData, LidarMetadata
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.sensors.sampling.lidar import LidarSweepSampler, select_lidar_points
from cosmos_curator.sensors.sampling.nearest import nearest_timestamp_indices, timestamp_distance_ns
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sampling.window import window_positions


@st.composite
def _lidar_source_strategy(
    draw: st.DrawFn,
    *,
    motion_compensated: bool = False,
) -> LidarData:
    """Generate valid multi-row LidarData with interleaved points and optional empty sweeps."""
    num_rows = draw(st.integers(min_value=1, max_value=8))
    origin = draw(st.integers(min_value=-(10**9), max_value=10**9))
    row_gaps = draw(st.lists(st.integers(min_value=1, max_value=10**6), min_size=num_rows - 1, max_size=num_rows - 1))
    sensor_ts = [origin]
    for g in row_gaps:
        sensor_ts.append(sensor_ts[-1] + g)
    sensor_arr = np.array(sensor_ts, dtype=np.int64)
    align_arr = sensor_arr + np.int64(draw(st.integers(min_value=-500, max_value=500)))

    num_points = draw(st.integers(min_value=0, max_value=30))
    pt_low = sensor_ts[0] - 10**6
    pt_high = sensor_ts[-1] + 10**6
    point_ts = np.array(
        draw(st.lists(st.integers(min_value=pt_low, max_value=pt_high), min_size=num_points, max_size=num_points)),
        dtype=np.int64,
    )
    point_rows = np.array(
        draw(st.lists(st.integers(min_value=0, max_value=num_rows - 1), min_size=num_points, max_size=num_points)),
        dtype=np.uint16,
    )
    xyz = np.column_stack(
        [
            np.arange(num_points, dtype=np.float32),
            np.zeros(num_points, dtype=np.float32),
            np.ones(num_points, dtype=np.float32),
        ]
    )
    return LidarData(
        align_timestamps_ns=align_arr,
        sensor_timestamps_ns=sensor_arr,
        points_xyz=xyz,
        points_timestamps_ns=point_ts,
        points_intensity=np.arange(num_points, dtype=np.float32) * np.float32(2.0),
        points_sweep_index=(point_rows + np.uint16(10)).astype(np.uint16),
        points_align_index=point_rows,
        metadata=LidarMetadata(
            motion_compensated=motion_compensated,
            reference_frame="lidar" if motion_compensated else "sensor",
        ),
        clock="lidar_clock",
    )


@given(source=_lidar_source_strategy(), data=st.data())
def test_select_lidar_points_preserves_window_membership_compaction_and_partition(
    source: LidarData,
    data: st.DataObject,
) -> None:
    """Point selection keeps exact [start, end) points, compacts row indices densely, and partitions on split."""
    low = int(source.sensor_timestamps_ns[0]) - 10**6
    high = int(source.sensor_timestamps_ns[-1]) + 10**6
    a = data.draw(st.integers(min_value=low, max_value=high))
    b = data.draw(st.integers(min_value=low, max_value=high))
    start_ns, exclusive_end_ns = (a, b) if a <= b else (b, a)

    selected = select_lidar_points(source, start_ns, exclusive_end_ns)
    expected_pos = window_positions(source.points_timestamps_ns, start_ns, exclusive_end_ns)

    assert len(selected.points_timestamps_ns) == len(expected_pos)
    np.testing.assert_array_equal(selected.points_timestamps_ns, source.points_timestamps_ns[expected_pos])
    np.testing.assert_array_equal(selected.points_xyz, source.points_xyz[expected_pos])
    assert selected.points_intensity is not None
    assert source.points_intensity is not None
    np.testing.assert_array_equal(selected.points_intensity, source.points_intensity[expected_pos])
    assert selected.points_sweep_index is not None
    assert source.points_sweep_index is not None
    np.testing.assert_array_equal(selected.points_sweep_index, source.points_sweep_index[expected_pos])
    assert selected.points_align_index is not None
    assert source.points_align_index is not None

    # Every retained point maps through compacted points_align_index back to its original row timestamps,
    # and every retained row is referenced by at least one point.
    num_retained_rows = len(selected.align_timestamps_ns)
    if len(expected_pos) == 0:
        assert num_retained_rows == 0
    else:
        assert set(selected.points_align_index.tolist()) == set(range(num_retained_rows))
        for new_i, orig_pt in enumerate(expected_pos.tolist()):
            orig_row = int(source.points_align_index[orig_pt])
            new_row = int(selected.points_align_index[new_i])
            assert int(selected.align_timestamps_ns[new_row]) == int(source.align_timestamps_ns[orig_row])
            assert int(selected.sensor_timestamps_ns[new_row]) == int(source.sensor_timestamps_ns[orig_row])

    # Half-open split partition on points_xyz[:, 0] (unique point IDs).
    mid = data.draw(st.integers(min_value=start_ns, max_value=exclusive_end_ns))
    left = select_lidar_points(source, start_ns, mid)
    right = select_lidar_points(source, mid, exclusive_end_ns)
    left_ids = set(left.points_xyz[:, 0].astype(np.int64).tolist())
    right_ids = set(right.points_xyz[:, 0].astype(np.int64).tolist())
    whole_ids = set(selected.points_xyz[:, 0].astype(np.int64).tolist())
    assert left_ids.isdisjoint(right_ids)
    assert left_ids | right_ids == whole_ids


@given(source=_lidar_source_strategy(motion_compensated=False), data=st.data())
def test_lidar_sweep_sampler_associates_complete_nearest_sweeps_and_enforces_tolerance(
    source: LidarData,
    data: st.DataObject,
) -> None:
    """LidarSweepSampler attaches each reference's complete nearest sweep in source order and enforces max_delta_ns."""
    low = int(source.sensor_timestamps_ns[0]) - 10**6
    high = int(source.sensor_timestamps_ns[-1]) + 10**6
    req = np.array(
        sorted(set(data.draw(st.lists(st.integers(min_value=low, max_value=high), min_size=1, max_size=10)))),
        dtype=np.int64,
    )
    expected_rows = nearest_timestamp_indices(source.sensor_timestamps_ns, req)
    worst_delta = int(np.max(timestamp_distance_ns(source.sensor_timestamps_ns[expected_rows], req)))

    sampler = LidarSweepSampler()
    sampled = sampler.sample(source, req, policy=NearestTimestampPolicy(max_delta_ns=worst_delta))

    np.testing.assert_array_equal(sampled.align_timestamps_ns, req)
    np.testing.assert_array_equal(sampled.sensor_timestamps_ns, source.sensor_timestamps_ns[expected_rows])
    assert sampled.points_align_index is not None
    assert source.points_align_index is not None

    # Every output row holds the exact complete point set of its associated source sweep, in source point order.
    for out_row, src_row in enumerate(expected_rows.tolist()):
        out_mask = sampled.points_align_index == out_row
        src_mask = source.points_align_index == src_row
        np.testing.assert_array_equal(sampled.points_xyz[out_mask], source.points_xyz[src_mask])
        np.testing.assert_array_equal(sampled.points_timestamps_ns[out_mask], source.points_timestamps_ns[src_mask])

    # Overall points_xyz[:, 0] (source point indices) stay nondecreasing across the output batch.
    assert np.all(np.diff(sampled.points_xyz[:, 0].astype(np.int64)) >= 0)

    if worst_delta > 0:
        with pytest.raises(AlignmentError) as exc_info:
            sampler.sample(source, req, policy=NearestTimestampPolicy(max_delta_ns=worst_delta - 1))
        assert exc_info.value.reason is AlignmentFailureReason.TOLERANCE_EXCEEDED


@given(source=_lidar_source_strategy(motion_compensated=True))
def test_lidar_sweep_sampler_rejects_motion_compensated_batches(source: LidarData) -> None:
    """Compensated points carry pose-coupled alignment times and cannot be relabeled by nearest sweep sampling."""
    req = source.sensor_timestamps_ns[:1]
    with pytest.raises(ValueError, match="uncompensated"):
        LidarSweepSampler().sample(source, req, policy=NearestTimestampPolicy())
