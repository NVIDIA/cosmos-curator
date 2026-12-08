# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibration ownership and metadata-only binding for every composable batch."""

from collections.abc import Generator
from types import SimpleNamespace

import attrs
import numpy as np
import pytest
from ncore.impl.common.transformations import PoseGraphInterpolator

from cosmos_curator.sensors.calibration.binding import bind_extrinsics
from cosmos_curator.sensors.calibration.pose import validate_static_edge
from cosmos_curator.sensors.data.camera import CameraData, CameraFrame
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.data.lidar import LidarData, LidarMetadata
from cosmos_curator.sensors.sampling.ego_trajectory import align_ego_trajectory_nearest
from cosmos_curator.sensors.sampling.gps import align_gps
from cosmos_curator.sensors.sampling.policy import GpsInterpolationPolicy, NearestTimestampPolicy
from tests.cosmos_curator.sensors.helpers import identity_mounting


def batch(kind: str, size: int, mounting: object = None) -> CameraData | GpsData | ImuData | EgoTrajectory | LidarData:
    """Construct a batch without binding calibration to the measurement values."""
    times = np.arange(size, dtype=np.int64) * 10
    settings = {
        "align_timestamps_ns": times,
        "sensor_timestamps_ns": times,
        "extrinsics": mounting,
        "clock": "test_clock",
    }
    if kind == "camera":

        def frames() -> Generator[CameraFrame]:
            for timestamp in times:
                yield int(timestamp), int(timestamp), np.ones((2, 2, 3), dtype=np.uint8)

        return CameraData(**settings, walk=frames())
    if kind == "gps":
        return GpsData(
            **settings,
            latitude_deg=np.full(size, 37.0),
            longitude_deg=np.full(size, -122.0),
            altitude_m=np.arange(size, dtype=np.float64),
            position_valid=np.ones((size, 3), dtype=np.bool_),
        )
    if kind == "imu":
        return ImuData(
            **settings, angular_velocity_rad_s=np.ones((size, 3)), linear_acceleration_m_s2=np.full((size, 3), 9.81)
        )
    if kind == "lidar":
        return LidarData(
            **settings,
            points_xyz=np.zeros((size, 3), dtype=np.float32),
            points_timestamps_ns=times,
            metadata=LidarMetadata(motion_compensated=False, reference_frame="sensor"),
        )
    return EgoTrajectory(
        **settings,
        positions_m=np.zeros((size, 3)),
        orientations_xyzw=np.tile([0.0, 0.0, 0.0, 1.0], (size, 1)),
        pose_valid=np.ones(size, dtype=np.bool_),
        frame="world_enu",
    )


@pytest.mark.parametrize("kind", ["gps", "imu", "ego", "lidar"])
def test_binding_and_attrs_slicing_preserve_measurements(kind: str) -> None:
    """Binding and slicing carry calibration without changing measurement fields."""
    source = batch(kind, 2)
    pose = identity_mounting("sensor")
    bound = bind_extrinsics(source, pose)
    assert bound is not source
    assert source.extrinsics is None
    for field in attrs.fields(type(source)):
        if field.name == "extrinsics":
            continue
        before, after = getattr(source, field.name), getattr(bound, field.name)
        if isinstance(before, np.ndarray):
            assert after is before
            assert not after.flags.writeable
        else:
            assert after == before
    changes = {
        field.name: getattr(bound, field.name)[:1]
        for field in attrs.fields(type(bound))
        if isinstance(getattr(bound, field.name), np.ndarray)
    }
    sliced = attrs.evolve(bound, **changes)
    assert sliced.extrinsics is pose
    if kind == "ego":
        assert bound.frame == "world_enu"


def test_metadata_binding_does_not_repeat_covariance_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Attaching a mounting must not repeat an eigenvalue solve over IMU measurements."""
    covariance = np.tile(np.eye(3), (2, 1, 1))
    source = attrs.evolve(
        batch("imu", 2),
        angular_velocity_covariance=covariance,
        linear_acceleration_covariance=covariance,
        orientation_covariance=covariance,
    )

    def unexpected_validation(_covariance: object) -> object:
        msg = "calibration binding revalidated measurement covariances"
        raise AssertionError(msg)

    monkeypatch.setattr(np.linalg, "eigvalsh", unexpected_validation)
    pose = identity_mounting("sensor")
    bound = bind_extrinsics(source, pose)
    assert bound is not source
    assert source.extrinsics is None
    assert bound.extrinsics is pose
    assert bound.angular_velocity_covariance is source.angular_velocity_covariance
    assert bound.linear_acceleration_covariance is source.linear_acceleration_covariance
    assert bound.orientation_covariance is source.orientation_covariance


@pytest.mark.parametrize("empty", [False, True])
def test_alignment_keeps_calibration_for_empty_and_populated_results(*, empty: bool) -> None:
    """Nearest and interpolated batches retain mounting metadata for every row count."""
    references = np.array([] if empty else [5], dtype=np.int64)
    pose = identity_mounting("sensor")
    for policy in (NearestTimestampPolicy(), GpsInterpolationPolicy()):
        aligned = align_gps(batch("gps", 2, pose), references, policy=policy)
        assert aligned.extrinsics is pose
    poses = align_ego_trajectory_nearest(batch("ego", 2, pose), references, policy=NearestTimestampPolicy())
    assert poses.extrinsics is pose
    assert poses.frame == "world_enu"


def test_lazy_camera_binding_does_not_consume_or_reset_iteration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Camera binding reuses a validated mounting and the original single-pass iterator."""
    source = batch("camera", 2)
    pose = validate_static_edge(identity_mounting("camera"))

    def unexpected_validation(*_args: object) -> None:
        msg = "camera binding revalidated a mounting"
        raise AssertionError(msg)

    monkeypatch.setattr("cosmos_curator.sensors.calibration.pose.validated_static_matrix", unexpected_validation)
    bound = bind_extrinsics(source, pose)
    assert bound is source
    assert bound.extrinsics is pose
    frames = bound.frames()
    assert next(frames)[0] == 0
    bind_extrinsics(bound, pose)
    with pytest.raises(RuntimeError, match="single-use"):
        bound.frames()
    assert next(frames)[0] == 10
    frames.close()


@pytest.mark.parametrize("kind", ["camera", "gps", "imu", "ego", "lidar"])
def test_binding_reuses_equal_mounting_and_rejects_conflicting_mounting(kind: str) -> None:
    """Keep the original mounting on a batch with equivalent calibration."""
    attached = identity_mounting("sensor")
    source = batch(kind, 2, attached)
    assert source.extrinsics is attached
    assert bind_extrinsics(source, identity_mounting("sensor")) is source
    different = PoseGraphInterpolator.Edge("other_sensor", "rig", attached.T_source_target, timestamps_us=None)
    with pytest.raises(ValueError, match="conflicts with extrinsics already attached"):
        bind_extrinsics(source, different)
    assert source.extrinsics is attached


def test_camera_equality_uses_mounting_values() -> None:
    """Equivalent native edges compare equal as camera batch metadata."""
    source = batch("camera", 1, identity_mounting("camera"))
    assert isinstance(source, CameraData)
    assert source == attrs.evolve(source, extrinsics=identity_mounting("camera"))
    assert source != attrs.evolve(source, extrinsics=None)


@pytest.mark.parametrize("kind", ["gps", "imu", "lidar"])
def test_unsupported_binding_and_invalid_geometry_fail_explicitly(kind: str) -> None:
    """Unsupported batch types and malformed mountings never silently lose calibration."""
    with pytest.raises(TypeError, match="unsupported for batch type"):
        bind_extrinsics(SimpleNamespace(), identity_mounting("sensor"))
    with pytest.raises(TypeError, match="native NCore"):
        batch(kind, 1, np.eye(4))
    invalid = PoseGraphInterpolator.Edge("sensor", "rig", np.diag([10.0, 1.0, 1.0, 1.0]), timestamps_us=None)
    with pytest.raises(ValueError, match="rigid"):
        batch(kind, 1, invalid)
