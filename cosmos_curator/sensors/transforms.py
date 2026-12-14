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

"""Prepare nCore pose graphs and transform LiDAR points.

Output points use a fixed world frame or the LiDAR frame at a chosen
reference time. Static sensor-to-rig transforms map sensor coordinates into the
rig frame. Explicitly map the decoder's device-derived per-point
``points_timestamps_ns`` to the trajectory clock before transforming points.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from ncore.impl.common.transformations import MotionCompensator, PoseGraphInterpolator, transform_point_cloud

from cosmos_curator.sensors.calibration.pose import validate_static_edge
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory

_NS_PER_US = 1_000
_MIN_VALID_POSES = 2
_HALF_US_NS = _NS_PER_US // 2


@dataclass(frozen=True)
class PreparedPoseGraph:
    """An nCore pose graph with its world frame, trajectory clock, and nanosecond bounds."""

    graph: PoseGraphInterpolator
    world_frame: str
    origin_ns: int
    valid_pose_time_bounds_ns: tuple[int, int]
    trajectory_clock: str


def _validate_rig_edges(
    trajectory: EgoTrajectory,
    sensor_edges: Sequence[PoseGraphInterpolator.Edge],
    trajectory_to_rig: PoseGraphInterpolator.Edge,
) -> None:
    if not sensor_edges:
        msg = "Pose graph needs at least one sensor-to-rig edge"
        raise ValueError(msg)
    for edge in (trajectory_to_rig, *sensor_edges):
        if validate_static_edge(edge) is None:
            msg = "Pose graph requires native nCore static edges"
            raise TypeError(msg)

    body_frame = trajectory_to_rig.source_node
    rig_frame = trajectory_to_rig.target_node
    world_frame = trajectory.frame
    if trajectory.body_frame is not None and trajectory.body_frame != body_frame:
        msg = f"Trajectory body frame {trajectory.body_frame!r} does not match edge source {body_frame!r}"
        raise ValueError(msg)
    if world_frame in (body_frame, rig_frame):
        msg = f"Trajectory world frame {world_frame!r} must differ from the body and rig frames"
        raise ValueError(msg)

    used_frames = {body_frame, world_frame}
    for edge in sensor_edges:
        if edge.target_node != rig_frame:
            msg = f"Sensor edge {edge.source_node!r} must target rig frame {rig_frame!r}, got {edge.target_node!r}"
            raise ValueError(msg)
        if edge.source_node in used_frames:
            msg = f"Sensor edge source frame {edge.source_node!r} is already used in the pose graph"
            raise ValueError(msg)
        used_frames.add(edge.source_node)


def prepare_pose_graph(
    trajectory: EgoTrajectory,
    *,
    sensor_edges: Iterable[PoseGraphInterpolator.Edge],
    trajectory_to_rig: PoseGraphInterpolator.Edge,
) -> PreparedPoseGraph:
    """Build a pose graph from native static edges that target the same rig frame.

    Connect the source frame of `trajectory_to_rig` to `trajectory.frame` using
    valid, unsampled poses at `sensor_timestamps_ns`. The first and last valid
    times define the inclusive `valid_pose_time_bounds_ns` in `trajectory.clock`.
    """
    sensors = tuple(sensor_edges)
    _validate_rig_edges(trajectory, sensors, trajectory_to_rig)
    pose_times_ns = trajectory.sensor_timestamps_ns[trajectory.pose_valid]
    if len(pose_times_ns) < _MIN_VALID_POSES:
        msg = f"Pose graph needs at least {_MIN_VALID_POSES} valid ego-trajectory poses, got {len(pose_times_ns)}"
        raise ValueError(msg)
    origin_ns = int(pose_times_ns[0])
    pose_times_us = ns_to_us(pose_times_ns, origin_ns)
    if np.any(pose_times_us[1:] <= pose_times_us[:-1]):
        msg = "trajectory pose times must remain strictly increasing at nCore microsecond precision"
        raise ValueError(msg)
    # nCore retains its edges. Snapshot the calibration when preparing a reusable graph.
    edges = [
        PoseGraphInterpolator.Edge(
            edge.source_node, edge.target_node, np.array(edge.T_source_target, dtype=np.float64), timestamps_us=None
        )
        for edge in (trajectory_to_rig, *sensors)
    ]
    edges.append(
        PoseGraphInterpolator.Edge(
            trajectory_to_rig.source_node,
            trajectory.frame,
            trajectory.as_homogeneous_matrices()[trajectory.pose_valid],
            pose_times_us,
        )
    )
    return PreparedPoseGraph(
        graph=PoseGraphInterpolator(edges),
        world_frame=trajectory.frame,
        origin_ns=origin_ns,
        valid_pose_time_bounds_ns=(origin_ns, int(pose_times_ns[-1])),
        trajectory_clock=trajectory.clock,
    )


def ns_to_us(timestamps_ns: npt.NDArray[np.int64], origin_ns: int) -> npt.NDArray[np.uint64]:
    """Convert int64 nanoseconds relative to origin_ns to uint64 microseconds.

    Preserve the input shape and use exact half-even rounding without converting
    absolute times to float. Reject values before origin_ns.
    """
    if timestamps_ns.dtype != np.int64:
        msg = "timestamps_ns must have dtype int64"
        raise ValueError(msg)
    if isinstance(origin_ns, (bool, np.bool_)) or not isinstance(origin_ns, (int, np.integer)):
        msg = "origin_ns must be an integer"
        raise TypeError(msg)
    if not np.iinfo(np.int64).min <= origin_ns <= np.iinfo(np.int64).max:
        msg = "origin_ns must fit signed int64"
        raise ValueError(msg)
    if np.any(timestamps_ns < origin_ns):
        msg = "timestamps_ns precede origin_ns"
        raise ValueError(msg)
    # Unsigned subtraction preserves differences spanning the full signed-int64 range.
    relative_ns = timestamps_ns.astype(np.uint64) - np.asarray(origin_ns, dtype=np.int64).view(np.uint64)
    microseconds, remainder = np.divmod(relative_ns, np.uint64(_NS_PER_US))
    round_up = (remainder > _HALF_US_NS) | ((remainder == _HALF_US_NS) & ((microseconds % 2) == 1))
    return np.asarray(microseconds + round_up, dtype=np.uint64)


def require_pose_coverage(timestamps_ns: npt.NDArray[np.int64], start_ns: int, end_ns: int, field: str) -> None:
    """Check original nanoseconds before rounding can hide an out-of-range query."""
    if timestamps_ns.dtype != np.int64 or np.any((timestamps_ns < start_ns) | (timestamps_ns > end_ns)):
        msg = f"{field} must be int64 values within valid trajectory coverage [{start_ns}, {end_ns}] ns"
        raise ValueError(msg)


def transform_points_to_world(
    points_xyz: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    points_timestamps_ns: npt.NDArray[np.int64],
    *,
    source_frame: str,
    pose_graph: PreparedPoseGraph,
    point_clock: str,
) -> npt.NDArray[np.float64]:
    """Place source XYZ into fixed world coordinates at each point's own time.

    Reuse the prepared pose graph across sensors and batches.
    Map the decoder's device-derived per-point `points_timestamps_ns` into the
    trajectory clock before calling this function. For `LidarData` with a
    `points_validity` mask, apply it to both XYZ and point times before mapping
    so the input XYZ is finite. Declare the mapped clock as `point_clock`.
    The prepared graph supplies the trajectory clock and valid pose time bounds.
    One output row corresponds to each input row, with float64 geometry.
    """
    if not point_clock or point_clock != pose_graph.trajectory_clock:
        msg = "point and trajectory clocks must match explicitly before world transformation"
        raise ValueError(msg)
    if (
        points_xyz.shape != (points_timestamps_ns.size, 3)
        or not np.issubdtype(points_xyz.dtype, np.floating)
        or not np.all(np.isfinite(points_xyz))
    ):
        msg = "points_xyz must be a finite floating (N, 3) array"
        raise ValueError(msg)
    if points_timestamps_ns.shape != (len(points_xyz),):
        msg = "point timestamps must have shape (N,) matching XYZ"
        raise ValueError(msg)
    require_pose_coverage(points_timestamps_ns, *pose_graph.valid_pose_time_bounds_ns, "points_timestamps_ns")
    query_us = ns_to_us(points_timestamps_ns, pose_graph.origin_ns)
    if not len(points_xyz):
        return np.empty((0, 3), dtype=np.float64)
    unique_us, inverse = np.unique(query_us, return_inverse=True)
    matrices = pose_graph.graph.evaluate_poses(source_frame, pose_graph.world_frame, unique_us)
    return np.asarray(transform_point_cloud(points_xyz[:, None, :], matrices[inverse]).squeeze(1), dtype=np.float64)


def motion_compensate_lidar_points(  # noqa: PLR0913 -- each parameter is a distinct, necessary input
    points_xyz: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    points_timestamps_ns: npt.NDArray[np.int64],
    *,
    trajectory: EgoTrajectory,
    lidar_to_rig: PoseGraphInterpolator.Edge,
    trajectory_to_rig: PoseGraphInterpolator.Edge,
    reference_timestamp_ns: int,
) -> npt.NDArray[np.float32]:
    """Reproject LiDAR points into the sensor's pose at ``reference_timestamp_ns``.

    Interpolation uses at least two valid trajectory poses. All point times
    and `reference_timestamp_ns` must fall within the inclusive bounds of the
    valid `trajectory.sensor_timestamps_ns` before rounding to microseconds.

    Args:
        points_xyz: Per-point ``(x, y, z)`` in the LiDAR's own frame, shape ``(N, 3)``, float32 or float64.
        points_timestamps_ns: The decoder's device-derived per-point times, shape ``(N,)``.
            Explicitly map them to ``trajectory.clock`` before calling this function.
        trajectory: Poses of the trajectory body in the world frame.
        lidar_to_rig: Static nCore edge from the decoded LiDAR frame to the rig frame.
        trajectory_to_rig: Static nCore edge from the trajectory body to the same rig frame.
        reference_timestamp_ns: The instant in ``trajectory.clock`` that defines
            the output LiDAR frame, typically the sweep's start or midpoint.

    Returns:
        Compensated points in the reference-time LiDAR frame, shape ``(N, 3)``, float32.

    Raises:
        ValueError: on invalid static edges, mismatched point/timestamp lengths, fewer
            than two valid ego-trajectory poses, or a point/reference timestamp outside
            the valid poses' covered time span.

    """
    if len(points_xyz) != len(points_timestamps_ns):
        msg = (
            f"points_xyz and points_timestamps_ns must have the same length: "
            f"{len(points_xyz)} != {len(points_timestamps_ns)}"
        )
        raise ValueError(msg)
    if len(points_xyz) == 0:
        _validate_rig_edges(trajectory, (lidar_to_rig,), trajectory_to_rig)
        return points_xyz.astype(np.float32, copy=False)

    pose_graph = prepare_pose_graph(trajectory, sensor_edges=(lidar_to_rig,), trajectory_to_rig=trajectory_to_rig)
    coverage_start_ns, coverage_end_ns = pose_graph.valid_pose_time_bounds_ns
    out_of_range = (points_timestamps_ns < coverage_start_ns) | (points_timestamps_ns > coverage_end_ns)
    if out_of_range.any():
        msg = (
            f"{int(out_of_range.sum())} of {len(points_timestamps_ns)} point timestamps fall outside "
            f"the ego trajectory's valid-pose coverage [{coverage_start_ns}, {coverage_end_ns}] ns"
        )
        raise ValueError(msg)
    if not coverage_start_ns <= reference_timestamp_ns <= coverage_end_ns:
        msg = (
            f"reference_timestamp_ns={reference_timestamp_ns} falls outside the ego trajectory's "
            f"valid-pose coverage [{coverage_start_ns}, {coverage_end_ns}] ns"
        )
        raise ValueError(msg)

    compensator = MotionCompensator(pose_graph.graph)

    origin_ns = pose_graph.origin_ns
    points_timestamps_us = ns_to_us(points_timestamps_ns, origin_ns)
    reference_timestamp_us = int(ns_to_us(np.array([reference_timestamp_ns], dtype=np.int64), origin_ns)[0])
    # nCore requires the reference to lie inside the frame bounds, even when it
    # falls outside this batch's point times.
    frame_start_us = min(int(points_timestamps_us.min()), reference_timestamp_us)
    frame_end_us = max(int(points_timestamps_us.max()), reference_timestamp_us)

    result = compensator.motion_compensate_points(
        lidar_to_rig.source_node,
        points_xyz,
        points_timestamps_us,
        frame_start_us,
        frame_end_us,
        reference_timestamp_us=reference_timestamp_us,
        anchor_frame_id=pose_graph.world_frame,
    )
    return result.xyz_e_reftime.astype(np.float32)
