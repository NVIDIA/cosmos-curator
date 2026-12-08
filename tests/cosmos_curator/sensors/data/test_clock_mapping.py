# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-clock batches preserve measurement events, ownership and lazy decoding."""

from collections.abc import Generator
from contextlib import closing

import attrs
import numpy as np
import pytest

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.camera import CameraData, CameraFrame
from cosmos_curator.sensors.data.clock_mapping import map_batch_clock
from cosmos_curator.sensors.data.lidar import LidarData, LidarMetadata
from cosmos_curator.sensors.sampling.ego_trajectory import align_ego_trajectory_nearest
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from tests.cosmos_curator.sensors.helpers import identity_mounting
from tests.cosmos_curator.sensors.sampling.test_ego_trajectory import _source_trajectory

AXIS = TimeAxis("sensor_timestamp_ns", "device")
MAP = ClockMap("device", "common", np.array([0, 1000]), np.array([1000, 3000]))


def test_pose_sampling_keeps_selected_measurement_times_in_the_batch_clock() -> None:
    """Requested grid times and selected pose times stay distinct in one clock."""
    source = _source_trajectory()
    source = attrs.evolve(source, clock=AXIS.clock, extrinsics=identity_mounting("ego"))
    mapped = map_batch_clock(source, MAP, source_time_axis=AXIS)
    sampled = align_ego_trajectory_nearest(mapped, np.array([1210, 1220, 1790]), policy=NearestTimestampPolicy())
    np.testing.assert_array_equal(sampled.align_timestamps_ns, [1210, 1220, 1790])
    np.testing.assert_array_equal(sampled.sensor_timestamps_ns, [1200, 1200, 1800])
    assert sampled.clock == mapped.clock == "common"
    assert source.clock == "device"
    assert sampled.extrinsics is mapped.extrinsics is source.extrinsics
    np.testing.assert_array_equal(source.sensor_timestamps_ns, [100, 200, 400])
    assert np.shares_memory(mapped.positions_m, source.positions_m)
    assert not hasattr(sampled, "observation_timestamps_ns")


@pytest.mark.parametrize("references", [None, np.array([1021, 1039])])
def test_camera_mapping_is_lazy_and_closes_the_original_pass(references: np.ndarray | None) -> None:
    """Frame tuples and metadata agree, including when requested references differ."""
    events = []
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)

    def frames() -> Generator[CameraFrame]:
        events.append("started")
        try:
            yield 10, 10, pixels
            yield 20, 20, pixels
        finally:
            events.append("closed")

    source = CameraData(
        np.array([10, 20]), np.array([10, 20]), frames(), clock=AXIS.clock, extrinsics=identity_mounting("camera")
    )
    mapped = map_batch_clock(source, MAP, source_time_axis=AXIS, reference_timestamps_ns=references)
    assert events == []
    np.testing.assert_array_equal(mapped.sensor_timestamps_ns, [1020, 1040])
    np.testing.assert_array_equal(mapped.align_timestamps_ns, [1020, 1040] if references is None else references)
    assert mapped.clock == "common"
    assert mapped.extrinsics is source.extrinsics
    assert source.clock == "device"
    np.testing.assert_array_equal(source.sensor_timestamps_ns, [10, 20])
    with closing(mapped.frames()) as decoded:
        align_ns, sensor_ns, image = next(decoded)
        assert (align_ns, sensor_ns) == (1020 if references is None else references[0], 1020)
        assert image is pixels
    assert events == ["started", "closed"]
    with pytest.raises(RuntimeError, match="single-use"):
        mapped.frames()


@pytest.mark.parametrize("references", [None, np.array([1021, 1039])])
def test_lidar_mapping_keeps_one_point_timeline(references: np.ndarray | None) -> None:
    """Mapping changes row and point times without changing point memberships."""
    source = LidarData(
        np.array([10, 20]),
        np.array([10, 20]),
        np.array([[1, 0, 0], [2, 0, 0]], dtype=np.float32),
        np.array([11, 21]),
        LidarMetadata(motion_compensated=False, reference_frame="sensor"),
        points_align_index=np.array([0, 1], dtype=np.uint16),
        extrinsics=identity_mounting("lidar"),
        clock=AXIS.clock,
    )
    mapped = map_batch_clock(source, MAP, source_time_axis=AXIS, reference_timestamps_ns=references)
    np.testing.assert_array_equal(mapped.align_timestamps_ns, [1020, 1040] if references is None else references)
    np.testing.assert_array_equal(mapped.sensor_timestamps_ns, [1020, 1040])
    np.testing.assert_array_equal(mapped.points_timestamps_ns, [1022, 1042])
    np.testing.assert_array_equal(mapped.points_align_index, [0, 1])
    assert mapped.extrinsics is source.extrinsics
    assert mapped.clock == "common"
    assert np.shares_memory(mapped.points_xyz, source.points_xyz)
    np.testing.assert_array_equal(source.points_timestamps_ns, [11, 21])
    np.testing.assert_array_equal(source.sensor_timestamps_ns, [10, 20])
    assert source.clock == "device"
    assert not hasattr(mapped, "points_align_timestamps_ns")
    with pytest.raises(ValueError, match="device axis"):
        map_batch_clock(source, MAP, source_time_axis=TimeAxis("log_time_ns", "device"))
    with pytest.raises(ValueError, match="per-point arrays"):
        attrs.evolve(mapped, points_timestamps_ns=np.array([1022]))
    if references is not None:
        compensated = attrs.evolve(source, metadata=LidarMetadata(motion_compensated=True, reference_frame="world"))
        same_references = np.array([1020, 1040])
        np.testing.assert_array_equal(
            map_batch_clock(
                compensated, MAP, source_time_axis=AXIS, reference_timestamps_ns=same_references
            ).align_timestamps_ns,
            same_references,
        )
        with pytest.raises(ValueError, match="motion-compensated LiDAR reference time"):
            map_batch_clock(compensated, MAP, source_time_axis=AXIS, reference_timestamps_ns=references)


def test_mapping_rejects_wrong_clock_and_unknown_batch_types() -> None:
    """Check both the selected axis and the batch's actual clock declaration."""
    with pytest.raises(ValueError, match="source clock"):
        map_batch_clock(object(), MAP, source_time_axis=TimeAxis("pts_ns", "other"))
    with pytest.raises(TypeError, match="not implemented"):
        map_batch_clock(object(), MAP, source_time_axis=AXIS)
    source = _source_trajectory()
    with pytest.raises(ValueError, match="batch clock"):
        map_batch_clock(source, MAP, source_time_axis=AXIS)


def test_lidar_mapping_preserves_fields_and_original() -> None:
    """Convert all source event times together while retaining point association."""
    original = LidarData(
        align_timestamps_ns=np.array([10, 20]),
        sensor_timestamps_ns=np.array([10, 20]),
        points_xyz=np.array([[np.nan, 2, 3], [4, 5, 6]], dtype=np.float32),
        points_timestamps_ns=np.array([11, 21]),
        points_ring=np.array([3, 4], dtype=np.uint16),
        points_intensity=np.array([0.2, 0.4], dtype=np.float32),
        points_validity=np.array([False, True]),
        points_radial_velocity=np.array([np.nan, 2], dtype=np.float32),
        metadata=LidarMetadata(motion_compensated=False, reference_frame="sensor"),
        clock="device",
    )
    mapping = ClockMap("device", "trajectory", np.array([0, 30]), np.array([100, 130]))
    mapped = map_batch_clock(original, mapping, source_time_axis=AXIS)
    np.testing.assert_array_equal(mapped.points_timestamps_ns, [111, 121])
    np.testing.assert_array_equal(mapped.sensor_timestamps_ns, [110, 120])
    assert mapped.clock == "trajectory"
    assert original.clock == "device"
    np.testing.assert_array_equal(mapped.align_timestamps_ns, [110, 120])
    np.testing.assert_array_equal(original.points_timestamps_ns, [11, 21])
    assert np.shares_memory(mapped.points_xyz, original.points_xyz)
    np.testing.assert_array_equal(mapped.points_xyz, original.points_xyz)
    np.testing.assert_array_equal(mapped.points_validity, original.points_validity)
    np.testing.assert_array_equal(mapped.points_radial_velocity, original.points_radial_velocity)
    np.testing.assert_array_equal(mapped.points_ring, original.points_ring)
    np.testing.assert_array_equal(mapped.points_intensity, original.points_intensity)
    with pytest.raises(ValueError, match="source clock"):
        map_batch_clock(original, mapping, source_time_axis=TimeAxis("sensor_timestamp_ns", "wrong"))
    with pytest.raises(ValueError, match="clock support"):
        map_batch_clock(
            original,
            ClockMap("device", "trajectory", np.array([0, 20]), np.array([100, 120])),
            source_time_axis=AXIS,
        )
