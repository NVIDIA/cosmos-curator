# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical application and output-frame contracts for composable batches."""

import attrs
import numpy as np
import numpy.typing as npt
import pytest
from ncore.impl.common.transformations import PoseGraphInterpolator
from scipy.spatial.transform import Rotation

from cosmos_curator.sensors.calibration.application import rebase_trajectory, rotate_imu
from cosmos_curator.sensors.calibration.binding import bind_extrinsics
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sampling.ego_trajectory import EgoTrajectorySampler, align_ego_trajectory_nearest
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.helpers import one_window_spec
from tests.cosmos_curator.sensors.test_sensor import _AXIS, _EPOCH, _SENSORS, _TIME_AXES, _recording


def _mounting(dtype: npt.DTypeLike = np.float64) -> PoseGraphInterpolator.Edge:
    matrix = np.array(
        [[0.0, -1.0, 0.0, 2.0], [1.0, 0.0, 0.0, 3.0], [0.0, 0.0, 1.0, 4.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=dtype,
    )
    return PoseGraphInterpolator.Edge("sensor", "rig", matrix, timestamps_us=None)


def test_trajectory_rebases_valid_rows_and_tracks_body_frame() -> None:
    """Verify the world pose of a different mounted body."""
    times = np.array([1, 2], dtype=np.int64)
    source = EgoTrajectory(
        times,
        times,
        np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
        np.array([True, False]),
        "world",
        clock="test_clock",
        extrinsics=_mounting(),
        body_frame="sensor",
    )
    result = rebase_trajectory(source)
    unlabeled = attrs.evolve(source, body_frame=None)
    with pytest.raises(ValueError, match="explicit source_frame"):
        rebase_trajectory(unlabeled)
    with pytest.raises(ValueError, match="current frame"):
        rebase_trajectory(unlabeled, source_frame="other_body")
    with pytest.raises(ValueError, match="current frame"):
        rebase_trajectory(source, source_frame="other_body")
    np.testing.assert_array_equal(rebase_trajectory(unlabeled, source_frame="sensor").positions_m, result.positions_m)
    np.testing.assert_allclose(result.positions_m, [[13.0, -2.0, -4.0], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        result.as_homogeneous_matrices()[0, :3, :3], [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], atol=1e-14
    )
    np.testing.assert_array_equal(result.orientations_xyzw[1], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(result.sensor_timestamps_ns, times)
    assert result.body_frame == "rig"
    assert result.frame == "world"
    assert source.positions_m[0, 0] == 10
    aligned = align_ego_trajectory_nearest(result, times[:1], policy=NearestTimestampPolicy())
    assert aligned.body_frame == "rig"
    with pytest.raises(ValueError, match="current frame"):
        rebase_trajectory(aligned)
    empty = attrs.evolve(
        source,
        align_timestamps_ns=times[:0],
        sensor_timestamps_ns=times[:0],
        positions_m=source.positions_m[:0],
        orientations_xyzw=source.orientations_xyzw[:0],
        pose_valid=source.pose_valid[:0],
    )
    assert rebase_trajectory(empty).body_frame == "rig"


def test_ncore_signed_zero_mountings_are_equivalent() -> None:
    """Binding and application agree when NCore inverts a zero translation."""
    transform = np.eye(4)
    mounting = PoseGraphInterpolator.Edge("sensor", "rig", transform, timestamps_us=None)
    reverse = PoseGraphInterpolator.Edge("rig", "sensor", transform, timestamps_us=None)
    inverse = PoseGraphInterpolator([reverse]).evaluate_poses("sensor", "rig", np.zeros((), dtype=np.uint64))
    equivalent = PoseGraphInterpolator.Edge("sensor", "rig", inverse, timestamps_us=None)
    assert np.signbit(inverse).any()
    np.testing.assert_array_equal(inverse, transform)

    times = np.array([1], dtype=np.int64)
    source = EgoTrajectory(
        times,
        times,
        np.zeros((1, 3)),
        np.array([[0.0, 0.0, 0.0, 1.0]]),
        np.ones(1, dtype=np.bool_),
        "world",
        clock="test_clock",
        body_frame="sensor",
        extrinsics=mounting,
    )
    assert bind_extrinsics(source, equivalent) is source
    result = rebase_trajectory(source, equivalent)
    assert result.extrinsics is mounting
    assert result.body_frame == "rig"
    np.testing.assert_array_equal(result.positions_m, source.positions_m)

    different = transform.copy()
    different[0, 3] = 1e-12
    conflicting = PoseGraphInterpolator.Edge("sensor", "rig", different, timestamps_us=None)
    with pytest.raises(ValueError, match="conflicts"):
        bind_extrinsics(source, conflicting)
    with pytest.raises(ValueError, match="differs"):
        rebase_trajectory(source, conflicting)


@pytest.mark.parametrize("measurement_origin", [None, "imu_origin"], ids=["unknown", "known"])
def test_imu_rotates_axis_values_covariances_and_validity_without_moving_origin(
    measurement_origin: str | None,
) -> None:
    """Verify vectors, masks, covariance, and orientation together."""
    times = np.array([1], dtype=np.int64)
    source = ImuData(
        times,
        times,
        np.array([[2.0, np.nan, 4.0]]),
        np.array([[1.0, 0.0, 9.0]]),
        clock="test_clock",
        angular_velocity_valid=np.array([[True, False, True]]),
        angular_velocity_covariance=np.array([np.diag([1.0, 2.0, 3.0])]),
        angular_velocity_bias_rad_s=np.array([[1.0, 2.0, 3.0]]),
        orientation_quat_xyzw=np.array([[0.0, 0.0, 0.0, 1.0]]),
        measurement_origin=measurement_origin,
        extrinsics=_mounting(),
    )
    with pytest.raises(ValueError, match="explicit source_frame"):
        rotate_imu(source, orientation_world_from_sensor=True)
    with pytest.raises(ValueError, match="current frame"):
        rotate_imu(source, source_frame="other_axes", orientation_world_from_sensor=True)
    with pytest.raises(ValueError, match="explicit world"):
        rotate_imu(source, source_frame="sensor")
    result = rotate_imu(source, source_frame="sensor", orientation_world_from_sensor=True)
    np.testing.assert_allclose(result.angular_velocity_rad_s, [[np.nan, 2.0, 4.0]])
    np.testing.assert_array_equal(result.angular_velocity_valid, [[False, True, True]])
    np.testing.assert_array_equal(result.linear_acceleration_m_s2, [[0.0, 1.0, 9.0]])
    np.testing.assert_array_equal(result.angular_velocity_covariance, [np.diag([2.0, 1.0, 3.0])])
    np.testing.assert_array_equal(result.angular_velocity_bias_rad_s, [[-2.0, 1.0, 3.0]])
    assert result.orientation_quat_xyzw is not None
    np.testing.assert_allclose(
        Rotation.from_quat(result.orientation_quat_xyzw).apply([1.0, 0.0, 0.0]),
        [[0.0, -1.0, 0.0]],
        atol=1e-14,
    )
    assert result.axes_frame == "rig"
    assert result.measurement_origin == measurement_origin
    with pytest.raises(ValueError, match="current frame"):
        rotate_imu(result)


def test_imu_rotation_preserves_covariance_symmetry_with_input_roundoff() -> None:
    """Accept covariance with the small asymmetry allowed by the IMU validator."""
    times = np.array([1], dtype=np.int64)
    source = ImuData(
        times,
        times,
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        clock="test_clock",
        angular_velocity_covariance=np.array([[[2.0, 1.5 + 2e-9, 0.0], [1.5, 2.0, 0.0], [0.0, 0.0, 1.0]]]),
        axes_frame="sensor",
    )
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("z", 45, degrees=True).as_matrix()
    invalid = PoseGraphInterpolator.Edge("sensor", "rig", np.diag([2.0, 1.0, 1.0, 1.0]), timestamps_us=None)
    with pytest.raises(ValueError, match="rigid transforms"):
        rotate_imu(source, invalid)
    result = rotate_imu(source, PoseGraphInterpolator.Edge("sensor", "rig", matrix, timestamps_us=None))
    covariance = result.angular_velocity_covariance
    assert covariance is not None
    np.testing.assert_array_equal(covariance, covariance.swapaxes(-1, -2))
    np.testing.assert_allclose(covariance[0], np.diag([0.5, 3.5, 1.0]), atol=1e-14)


@pytest.mark.parametrize(
    "dtype",
    [np.dtype(np.float64), np.dtype(np.float32).newbyteorder("S"), np.dtype(np.float64).newbyteorder("S")],
    ids=["native", "byte-swapped-float32", "byte-swapped-float64"],
)
def test_camera_mounting_can_be_used_by_ncore(dtype: np.dtype) -> None:
    """Unproject a pixel into the rig without advancing the camera frame iterator."""
    from collections.abc import Generator  # noqa: PLC0415

    from ncore.impl.data.types import IdealPinholeCameraModelParameters, ShutterType  # noqa: PLC0415
    from ncore.impl.sensors.camera import IdealPinholeCameraModel  # noqa: PLC0415

    from cosmos_curator.sensors.data.camera import CameraData, CameraFrame  # noqa: PLC0415

    decoded = False

    def frames() -> Generator[CameraFrame]:
        nonlocal decoded
        decoded = True
        yield 0, 0, np.zeros((4, 4, 3), dtype=np.uint8)

    times = np.zeros(1, dtype=np.int64)
    mounting = _mounting(dtype)
    batch = CameraData(times, times, clock="test_clock", walk=frames(), extrinsics=mounting)
    intrinsics = IdealPinholeCameraModelParameters(
        resolution=np.array([4, 4], dtype=np.uint64),
        shutter_type=ShutterType.GLOBAL,
        principal_point=np.array([2.5, 2.5], dtype=np.float32),
        focal_length=np.array([2.0, 2.0], dtype=np.float32),
    )
    camera = IdealPinholeCameraModel(intrinsics, device="cpu")
    assert batch.extrinsics is mounting
    pixel_indices = np.array([[2, 2], [3, 2]], dtype=np.int64)
    matrix = np.asarray(batch.extrinsics.T_source_target, dtype=np.float64)
    rays = camera.pixels_to_world_rays_static_pose(pixel_indices, matrix).world_rays
    np.testing.assert_allclose(rays[:, :3].numpy(), [[2.0, 3.0, 4.0], [2.0, 3.0, 4.0]])
    np.testing.assert_allclose(rays[0, 3:].numpy(), [0.0, 0.0, 1.0])
    assert rays[1, 4] > 0
    assert rays[1, 3] == 0
    assert not decoded
    assert len(list(batch.frames())) == 1


def test_sampler_receives_bound_mounting_and_result_keeps_it() -> None:
    """Custom samplers can apply the mounting and return a new decoded batch."""

    class RebasingSampler(EgoTrajectorySampler):
        def sample(
            self, source: EgoTrajectory, timestamps_ns: npt.NDArray[np.int64], *, policy: object
        ) -> EgoTrajectory:
            rebased = rebase_trajectory(source, source_frame="ego")
            result = super().sample(rebased, timestamps_ns, policy=policy)
            return attrs.evolve(result, extrinsics=None)

    source, channels = _recording(indexed=True)
    matrix = np.eye(4)
    matrix[0, 3] = 3.0
    mounting = PoseGraphInterpolator.Edge("ego", "rig", matrix, timestamps_us=None)
    decoder = ProtobufDecoder(
        _SENSORS / "examples/egotrajectory_protobuf_mapping.yaml", time_axes=_TIME_AXES, data_type=EgoTrajectory
    )
    with source, McapContainer(source) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=decoder,
            time_axis=_AXIS,
            sampler=RebasingSampler(),
            extrinsics=mounting,
        )
        spec = one_window_spec(_EPOCH + 20, _EPOCH + 21)
        (aligned,) = sensor.sample(spec, policy=NearestTimestampPolicy())
    assert aligned.body_frame == "rig"
    assert aligned.extrinsics is mounting
    np.testing.assert_array_equal(aligned.positions_m, [[17.0, 0.0, 0.0]])
