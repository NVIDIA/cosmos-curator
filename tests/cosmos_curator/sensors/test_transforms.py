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

"""Tests for egomotion-based LiDAR motion compensation."""

import attrs
import numpy as np
import pytest
from ncore.impl.common.transformations import PoseGraphInterpolator
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.transforms import (
    motion_compensate_lidar_points,
    prepare_pose_graph,
    transform_points_to_world,
)


def _straight_line_trajectory(*, pose_valid: np.ndarray | None = None) -> EgoTrajectory:
    """Build a vehicle trajectory driving 20 m/s along +X for 2 s, yawing 90 degrees about Z.

    Rows marked invalid in ``pose_valid`` get the zero-position/identity-quaternion
    placeholder ``EgoTrajectory`` itself requires for them.
    """
    timestamps_ns = np.arange(0, 2_000_000_000 + 1, 10_000_000, dtype=np.int64)  # 100 Hz, 0..2s
    seconds = timestamps_ns.astype(np.float64) / 1e9
    positions = np.zeros((len(timestamps_ns), 3), dtype=np.float64)
    positions[:, 0] = 20.0 * seconds
    # Yaw ramps from 0 to 90 degrees over the same window; build the Z-axis
    # quaternions directly ([0, 0, sin(theta/2), cos(theta/2)]) to sidestep
    # scipy's from_euler shape ambiguity for a single-axis sequence.
    yaw_rad = np.radians(90.0 * (seconds / seconds[-1]))
    orientations = np.zeros((len(timestamps_ns), 4), dtype=np.float64)
    orientations[:, 2] = np.sin(yaw_rad / 2.0)
    orientations[:, 3] = np.cos(yaw_rad / 2.0)
    if pose_valid is None:
        pose_valid = np.ones(len(timestamps_ns), dtype=np.bool_)
    else:
        invalid = ~pose_valid
        positions[invalid] = 0.0
        orientations[invalid] = [0.0, 0.0, 0.0, 1.0]
    return EgoTrajectory(
        align_timestamps_ns=timestamps_ns,
        sensor_timestamps_ns=timestamps_ns,
        positions_m=positions,
        orientations_xyzw=orientations,
        pose_valid=pose_valid,
        frame="world_enu",
        clock="test_clock",
        body_frame="imu_body",
    )


def _rig_edge(source_frame: str, matrix: np.ndarray | None = None) -> PoseGraphInterpolator.Edge:
    return PoseGraphInterpolator.Edge(
        source_frame, "vehicle_rig", np.eye(4) if matrix is None else matrix, timestamps_us=None
    )


def _reference_world_from_ins(trajectory: EgoTrajectory, query_timestamps_ns: np.ndarray) -> np.ndarray:
    """Independent linear+SLERP interpolation of T_worldENU_from_INS, for test ground truth.

    Deliberately not implemented via the module under test -- this is scipy
    directly, the same two primitives (linear position, SLERP orientation)
    nCore itself uses, but reimplemented here so the test doesn't just check
    the implementation against itself.
    """
    timestamps_ns = trajectory.sensor_timestamps_ns.astype(np.float64)
    query = query_timestamps_ns.astype(np.float64)
    positions = interp1d(timestamps_ns, trajectory.positions_m, axis=0)(query)
    slerp = Slerp(timestamps_ns, Rotation.from_quat(trajectory.orientations_xyzw))
    rotations = slerp(query)
    matrices = np.zeros((len(query_timestamps_ns), 4, 4), dtype=np.float64)
    matrices[:, :3, :3] = rotations.as_matrix()
    matrices[:, :3, 3] = positions
    matrices[:, 3, 3] = 1.0
    return matrices


def test_motion_compensation_uses_pose_sensor_times_for_coverage() -> None:
    """A previous alignment grid cannot shift the physical pose support interval."""
    trajectory = _straight_line_trajectory()
    points = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    timestamps = np.array([500_000_000], dtype=np.int64)
    kwargs = {
        "lidar_to_rig": _rig_edge("lidar_native"),
        "trajectory_to_rig": _rig_edge("imu_body"),
        "reference_timestamp_ns": 1_000_000_000,
    }
    expected = motion_compensate_lidar_points(points, timestamps, trajectory=trajectory, **kwargs)
    aligned = attrs.evolve(trajectory, align_timestamps_ns=trajectory.align_timestamps_ns + 2_000_000_000)
    actual = motion_compensate_lidar_points(points, timestamps, trajectory=aligned, **kwargs)
    np.testing.assert_array_equal(actual, expected)


def test_motion_compensate_lidar_points_round_trips_a_synthetic_static_scene() -> None:
    """Recover known reference-frame positions from a simulated stationary scene."""
    trajectory = _straight_line_trajectory()
    lidar_to_rig = np.array(
        [
            [1.0, 0.0, 0.0, 1.5],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    ins_to_rig = np.array(
        [
            [1.0, 0.0, 0.0, -0.5],
            [0.0, 1.0, 0.0, 0.3],
            [0.0, 0.0, 1.0, 0.1],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    rng = np.random.default_rng(0)
    n_points = 2_000
    world_points_static = rng.uniform(-50.0, 50.0, size=(n_points, 3))
    query_timestamps_ns = rng.integers(0, 2_000_000_000, size=n_points, dtype=np.int64)

    ins_from_rig = np.linalg.inv(ins_to_rig)
    ins_from_lidar = ins_from_rig @ lidar_to_rig
    world_from_ins_per_point = _reference_world_from_ins(trajectory, query_timestamps_ns)
    world_from_lidar_per_point = world_from_ins_per_point @ ins_from_lidar

    # Express each stationary world point in the LiDAR frame at its query time.
    lidar_from_world_per_point = np.linalg.inv(world_from_lidar_per_point)
    homogeneous = np.concatenate([world_points_static, np.ones((n_points, 1))], axis=1)
    lidar_points = np.einsum("nij,nj->ni", lidar_from_world_per_point, homogeneous)[:, :3].astype(np.float32)

    reference_timestamp_ns = 0
    kwargs = {
        "trajectory": trajectory,
        "lidar_to_rig": _rig_edge("lidar_native", lidar_to_rig),
        "trajectory_to_rig": _rig_edge("imu_body", ins_to_rig),
        "reference_timestamp_ns": reference_timestamp_ns,
    }
    compensated = motion_compensate_lidar_points(lidar_points, query_timestamps_ns, **kwargs)

    world_from_ins_ref = _reference_world_from_ins(trajectory, np.array([reference_timestamp_ns], dtype=np.int64))[0]
    world_from_lidar_ref = world_from_ins_ref @ ins_from_lidar
    ref_from_world = np.linalg.inv(world_from_lidar_ref)
    expected = (ref_from_world[:3, :3] @ world_points_static.T).T + ref_from_world[:3, 3]

    # nCore's point-cloud math uses float32 and query times round to microseconds.
    np.testing.assert_allclose(compensated, expected, atol=1e-2)
    parts = [
        motion_compensate_lidar_points(part, times, **kwargs)
        for part, times in zip(np.array_split(lidar_points, 4), np.array_split(query_timestamps_ns, 4), strict=True)
    ]
    np.testing.assert_allclose(np.concatenate(parts), compensated, atol=1e-5)


@pytest.mark.parametrize("writeable", [False, True])
@pytest.mark.parametrize("point_dtype", [np.float32, np.float64])
def test_motion_compensate_lidar_points_is_near_identity_at_the_reference_instant(
    *, writeable: bool, point_dtype: type[np.float32] | type[np.float64]
) -> None:
    """The compensation transform is approximately identity at the reference time."""
    trajectory = _straight_line_trajectory()
    identity = np.eye(4)
    identity.flags.writeable = writeable
    points = np.array([[10.0, 0.0, 0.0], [0.0, 5.0, 0.0]], dtype=point_dtype)
    timestamps_ns = np.array([500_000_000, 500_000_000], dtype=np.int64)

    compensated = motion_compensate_lidar_points(
        points,
        timestamps_ns,
        trajectory=trajectory,
        lidar_to_rig=_rig_edge("lidar_native", identity),
        trajectory_to_rig=_rig_edge("imu_body", identity),
        reference_timestamp_ns=500_000_000,
    )

    assert compensated.dtype == np.float32
    np.testing.assert_allclose(compensated, points, atol=1e-2)
    np.testing.assert_array_equal(identity, np.eye(4))
    assert identity.flags.writeable is writeable


def test_motion_compensate_lidar_points_rejects_mismatched_lengths() -> None:
    """Points and timestamps of different lengths must raise, not silently misalign."""
    trajectory = _straight_line_trajectory()
    points = np.zeros((3, 3), dtype=np.float32)
    timestamps_ns = np.zeros(2, dtype=np.int64)

    with pytest.raises(ValueError, match="same length"):
        motion_compensate_lidar_points(
            points,
            timestamps_ns,
            trajectory=trajectory,
            lidar_to_rig=_rig_edge("lidar_native"),
            trajectory_to_rig=_rig_edge("imu_body"),
            reference_timestamp_ns=0,
        )


@pytest.mark.parametrize("edge_name", ["lidar_to_rig", "trajectory_to_rig"])
@pytest.mark.parametrize(
    ("matrix", "timestamps_us", "match"),
    [
        pytest.param(np.diag([2.0, 1.0, 1.0, 1.0]), None, "finite rigid transforms", id="scaled"),
        pytest.param(
            np.repeat(np.eye(4)[None], 2, axis=0), np.array([0, 1], dtype=np.uint64), "must be static", id="dynamic"
        ),
    ],
)
@pytest.mark.parametrize("point_count", [0, 1])
def test_motion_compensate_lidar_points_rejects_invalid_edges(
    edge_name: str, matrix: np.ndarray, timestamps_us: np.ndarray | None, match: str, point_count: int
) -> None:
    """Both inputs must be static rigid edges, including for empty clouds."""
    edges = {"lidar_to_rig": _rig_edge("lidar_native"), "trajectory_to_rig": _rig_edge("imu_body")}
    edges[edge_name] = PoseGraphInterpolator.Edge(
        edges[edge_name].source_node, "vehicle_rig", matrix, timestamps_us=timestamps_us
    )
    with pytest.raises(ValueError, match=match):
        motion_compensate_lidar_points(
            np.zeros((point_count, 3), dtype=np.float32),
            np.zeros(point_count, dtype=np.int64),
            trajectory=_straight_line_trajectory(),
            reference_timestamp_ns=0,
            **edges,
        )


@pytest.mark.parametrize("point_dtype", [np.float32, np.float64])
def test_motion_compensate_lidar_points_handles_empty_input(point_dtype: type[np.float32] | type[np.float64]) -> None:
    """An empty point cloud returns an empty float32 result."""
    trajectory = _straight_line_trajectory()
    points = np.zeros((0, 3), dtype=point_dtype)
    timestamps_ns = np.zeros(0, dtype=np.int64)

    result = motion_compensate_lidar_points(
        points,
        timestamps_ns,
        trajectory=trajectory,
        lidar_to_rig=_rig_edge("lidar_native"),
        trajectory_to_rig=_rig_edge("imu_body"),
        reference_timestamp_ns=0,
    )

    assert result.shape == (0, 3)
    assert result.dtype == np.float32


def test_motion_compensate_lidar_points_rejects_insufficient_valid_poses() -> None:
    """Fewer than two valid ego-trajectory poses must raise a clear error, not crash inside interpolation."""
    pose_valid = np.zeros(201, dtype=np.bool_)
    pose_valid[0] = True  # only one valid pose in the whole trajectory
    trajectory = _straight_line_trajectory(pose_valid=pose_valid)
    points = np.zeros((1, 3), dtype=np.float32)
    timestamps_ns = np.array([0], dtype=np.int64)

    with pytest.raises(ValueError, match="at least 2 valid"):
        motion_compensate_lidar_points(
            points,
            timestamps_ns,
            trajectory=trajectory,
            lidar_to_rig=_rig_edge("lidar_native"),
            trajectory_to_rig=_rig_edge("imu_body"),
            reference_timestamp_ns=0,
        )


def test_motion_compensate_lidar_points_excludes_invalid_poses_from_interpolation() -> None:
    """An invalid pose in the middle of the trajectory must not corrupt interpolation around it.

    Marks the trajectory's midpoint invalid (its real position/orientation would
    otherwise flatten to a zero/identity placeholder) and checks compensation near
    that instant still lands close to the two straddling *valid* samples' trend,
    not warped toward the placeholder's zero position.
    """
    pose_valid = np.ones(201, dtype=np.bool_)
    pose_valid[100] = False  # the t=1.0s sample
    trajectory = _straight_line_trajectory(pose_valid=pose_valid)
    # A point between the straddling valid samples, not matching reference_timestamp_ns, so
    # compensation must actually interpolate rather than collapsing to a same-time frame
    # change that could still pass even if the excluded sample leaked into the pose graph.
    points = np.array([[5.0, 0.0, 0.0]], dtype=np.float32)
    timestamps_ns = np.array([1_010_000_000], dtype=np.int64)

    compensated = motion_compensate_lidar_points(
        points,
        timestamps_ns,
        trajectory=trajectory,
        lidar_to_rig=_rig_edge("lidar_native"),
        trajectory_to_rig=_rig_edge("imu_body"),
        reference_timestamp_ns=1_000_000_000,
    )

    # Ground truth from the valid-only trajectory -- not the raw one, since the excluded
    # sample's own timestamp (1_000_000_000) is an exact interpolation knot in the raw
    # arrays and would hand back its zeroed placeholder instead of an interpolated pose.
    valid_trajectory = EgoTrajectory(
        align_timestamps_ns=trajectory.align_timestamps_ns[pose_valid],
        sensor_timestamps_ns=trajectory.sensor_timestamps_ns[pose_valid],
        positions_m=trajectory.positions_m[pose_valid],
        orientations_xyzw=trajectory.orientations_xyzw[pose_valid],
        pose_valid=np.ones(int(pose_valid.sum()), dtype=np.bool_),
        frame=trajectory.frame,
        clock="test_clock",
    )
    expected_world_from_ins = _reference_world_from_ins(valid_trajectory, timestamps_ns)[0]
    reference_world_from_ins = _reference_world_from_ins(valid_trajectory, np.array([1_000_000_000], dtype=np.int64))[0]
    expected = (np.linalg.inv(reference_world_from_ins) @ expected_world_from_ins @ np.array([5.0, 0.0, 0.0, 1.0]))[:3]
    np.testing.assert_allclose(compensated[0], expected, atol=1e-2)


def test_motion_compensate_lidar_points_handles_a_trajectory_crossing_zero() -> None:
    """Negative timestamps (e.g. relative to a trigger event) must not corrupt time ordering.

    Casting a negative nanosecond value straight to nCore's unsigned microseconds is
    platform-dependent and silently breaks strictly-increasing order -- reproduced
    against nvidia-ncore==19.8.3 with trajectory poses straddling t=0.
    """
    timestamps_ns = np.array([-1_000_000_000, 1_000_000_000], dtype=np.int64)
    positions = np.array([[-20.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float64)
    orientations = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    trajectory = EgoTrajectory(
        align_timestamps_ns=timestamps_ns,
        sensor_timestamps_ns=timestamps_ns,
        positions_m=positions,
        orientations_xyzw=orientations,
        pose_valid=np.ones(2, dtype=np.bool_),
        frame="world_enu",
        clock="test_clock",
    )
    points = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    point_timestamps_ns = np.array([0], dtype=np.int64)
    reference_timestamp_ns = -1_000_000_000

    compensated = motion_compensate_lidar_points(
        points,
        point_timestamps_ns,
        trajectory=trajectory,
        lidar_to_rig=_rig_edge("lidar_native"),
        trajectory_to_rig=_rig_edge("imu_body"),
        reference_timestamp_ns=reference_timestamp_ns,
    )

    world_from_lidar_point = _reference_world_from_ins(trajectory, point_timestamps_ns)[0]
    world_from_lidar_ref = _reference_world_from_ins(trajectory, np.array([reference_timestamp_ns], dtype=np.int64))[0]
    expected = (np.linalg.inv(world_from_lidar_ref) @ world_from_lidar_point @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]

    np.testing.assert_allclose(compensated[0], expected, atol=1e-2)


def test_motion_compensate_lidar_points_rejects_point_timestamp_outside_trajectory_coverage() -> None:
    """Reject a point time a nanosecond before the first valid pose."""
    trajectory = _straight_line_trajectory()
    points = np.zeros((1, 3), dtype=np.float32)
    timestamps_ns = np.array([-1], dtype=np.int64)  # one ns before the trajectory's first sample (t=0)

    with pytest.raises(ValueError, match="outside"):
        motion_compensate_lidar_points(
            points,
            timestamps_ns,
            trajectory=trajectory,
            lidar_to_rig=_rig_edge("lidar_native"),
            trajectory_to_rig=_rig_edge("imu_body"),
            reference_timestamp_ns=0,
        )


def test_motion_compensate_lidar_points_rejects_reference_timestamp_outside_trajectory_coverage() -> None:
    """Reject a reference time a nanosecond after the last valid pose."""
    trajectory = _straight_line_trajectory()
    points = np.zeros((1, 3), dtype=np.float32)
    timestamps_ns = np.array([0], dtype=np.int64)

    with pytest.raises(ValueError, match="outside"):
        motion_compensate_lidar_points(
            points,
            timestamps_ns,
            trajectory=trajectory,
            lidar_to_rig=_rig_edge("lidar_native"),
            trajectory_to_rig=_rig_edge("imu_body"),
            reference_timestamp_ns=2_000_000_001,
        )


def test_motion_compensate_lidar_points_honors_reference_timestamp_outside_point_cloud_span() -> None:
    """Honor a reference time inside trajectory coverage and outside the batch's point times."""
    trajectory = _straight_line_trajectory()
    # The single point is at 0.5 s, with the reference at 1.5 s on the same trajectory clock.
    points = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    timestamps_ns = np.array([500_000_000], dtype=np.int64)
    reference_timestamp_ns = 1_500_000_000

    compensated = motion_compensate_lidar_points(
        points,
        timestamps_ns,
        trajectory=trajectory,
        lidar_to_rig=_rig_edge("lidar_native"),
        trajectory_to_rig=_rig_edge("imu_body"),
        reference_timestamp_ns=reference_timestamp_ns,
    )

    world_from_lidar_point = _reference_world_from_ins(trajectory, timestamps_ns)[0]  # ins==rig==lidar (identity)
    world_from_lidar_ref = _reference_world_from_ins(trajectory, np.array([reference_timestamp_ns], dtype=np.int64))[0]
    ref_from_world = np.linalg.inv(world_from_lidar_ref)
    expected = (ref_from_world @ world_from_lidar_point @ np.array([0.0, 0.0, 0.0, 1.0]))[:3]

    np.testing.assert_allclose(compensated[0], expected, atol=1e-2)


def test_multiple_lidars_converge_on_fixed_world_and_batching_is_equivalent() -> None:
    """Different sensor-to-rig transforms and per-point times recover one known static scene."""
    trajectory = _straight_line_trajectory()
    transforms = {"imu_body": np.eye(4), "top": np.eye(4), "front": np.eye(4)}
    transforms["imu_body"][:3, 3] = [1, 0.3, 0.7]
    transforms["top"][:3, 3] = [0, 0, 2]
    transforms["front"][:3, :3] = Rotation.from_euler("xyz", [5, -2, 90], degrees=True).as_matrix()
    transforms["front"][:3, 3] = [2, 0.2, 0.5]
    graph = prepare_pose_graph(
        trajectory,
        sensor_edges=(_rig_edge(name, transforms[name]) for name in ("top", "front")),
        trajectory_to_rig=_rig_edge("imu_body", transforms["imu_body"]),
    )
    times = np.array([1_500_000_000, 0, 500_000_000, 2_000_000_000, 1_000_000_000])
    device_offset_ns = 1_000_000_000
    correspondences_ns = trajectory.sensor_timestamps_ns[[0, -1]]
    clock_mapping = ClockMap(
        "lidar_device", trajectory.clock, correspondences_ns + device_offset_ns, correspondences_ns
    )
    mapped_times = clock_mapping.map(times + device_offset_ns)
    world = np.array([[15, 3, 1], [15, 3, 1], [25, -4, 0], [25, -4, 0], [30, 1, 2]], dtype=np.float64)
    for name in ("top", "front"):
        matrices = (
            _reference_world_from_ins(trajectory, times) @ np.linalg.inv(transforms["imu_body"]) @ transforms[name]
        )
        inverse = np.linalg.inv(matrices)
        local = np.einsum("nij,nj->ni", inverse[:, :3, :3], world) + inverse[:, :3, 3]
        kwargs = {
            "source_frame": name,
            "pose_graph": graph,
            "point_clock": clock_mapping.target_clock,
        }
        actual = transform_points_to_world(local, mapped_times, **kwargs)
        np.testing.assert_allclose(actual, world, atol=1e-10)
        split = np.concatenate(
            [
                transform_points_to_world(local[:2], mapped_times[:2], **kwargs),
                transform_points_to_world(local[2:], mapped_times[2:], **kwargs),
            ]
        )
        np.testing.assert_array_equal(actual, split)
        assert actual.dtype == np.float64


def test_world_transform_uses_prepared_graph_clock_and_valid_pose_bounds() -> None:
    """Use valid sensor times to reject out-of-range queries before rounding."""
    pose_valid = np.ones(201, dtype=np.bool_)
    pose_valid[[0, -1]] = False
    trajectory = _straight_line_trajectory(pose_valid=pose_valid)
    trajectory = attrs.evolve(trajectory, align_timestamps_ns=trajectory.sensor_timestamps_ns + 500_000_000)
    graph = prepare_pose_graph(trajectory, sensor_edges=[_rig_edge("sensor")], trajectory_to_rig=_rig_edge("imu_body"))
    start_ns, end_ns = 10_000_000, 1_990_000_000
    assert graph.valid_pose_time_bounds_ns == (start_ns, end_ns)
    assert graph.origin_ns == start_ns
    assert graph.trajectory_clock == trajectory.clock
    assert graph.world_frame == trajectory.frame

    kwargs = {"source_frame": "sensor", "pose_graph": graph}
    points = np.zeros((1, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="clocks must match"):
        transform_points_to_world(points, np.array([start_ns]), point_clock="other", **kwargs)
    for point_time_ns in (start_ns - 1, end_ns + 1):
        with pytest.raises(ValueError, match="valid trajectory coverage"):
            transform_points_to_world(points, np.array([point_time_ns]), point_clock=trajectory.clock, **kwargs)
    empty = transform_points_to_world(points[:0], np.empty(0, dtype=np.int64), point_clock=trajectory.clock, **kwargs)
    assert empty.shape == (0, 3)


@pytest.mark.parametrize(
    ("trajectory_source", "sensor_source", "sensor_target", "match"),
    [
        ("other_imu", "lidar_native", "vehicle_rig", "Trajectory body frame"),
        ("imu_body", "lidar_native", "other_rig", "must target rig frame"),
        ("imu_body", "imu_body", "vehicle_rig", "already used"),
    ],
)
def test_prepare_pose_graph_rejects_inconsistent_frames(
    trajectory_source: str, sensor_source: str, sensor_target: str, match: str
) -> None:
    """Reject static edges whose endpoints would change the meaning of the poses."""
    sensor = PoseGraphInterpolator.Edge(sensor_source, sensor_target, np.eye(4), timestamps_us=None)
    with pytest.raises(ValueError, match=match):
        prepare_pose_graph(
            _straight_line_trajectory(), sensor_edges=[sensor], trajectory_to_rig=_rig_edge(trajectory_source)
        )


def test_prepared_graph_snapshots_static_edge_matrices() -> None:
    """The reusable graph keeps its original calibration when caller arrays change."""
    trajectory = _straight_line_trajectory()
    matrix = np.eye(4, dtype=np.float32)
    matrix[0, 3] = 3.0
    prepared = prepare_pose_graph(
        trajectory, sensor_edges=[_rig_edge("lidar_native", matrix)], trajectory_to_rig=_rig_edge("imu_body")
    )
    matrix[0, 3] = 7.0

    points = transform_points_to_world(
        np.zeros((1, 3)),
        np.array([0], dtype=np.int64),
        source_frame="lidar_native",
        pose_graph=prepared,
        point_clock=trajectory.clock,
    )
    np.testing.assert_array_equal(points, [[3.0, 0.0, 0.0]])
