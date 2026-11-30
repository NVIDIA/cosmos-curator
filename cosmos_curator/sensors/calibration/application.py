# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply mountings to decoded measurements with explicit frame semantics."""

import attrs
import numpy as np
import numpy.typing as npt
from ncore.impl.common.transformations import se3_inverse
from scipy.spatial.transform import Rotation

from cosmos_curator.sensors.calibration.pose import NCoreEdge, same_static_mounting, validate_static_edge
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.imu import ImuData

_AXIS_ROUNDING_TOLERANCE = 1e-12


def _application_mounting(
    edge: NCoreEdge | None,
    attached: NCoreEdge | None,
    represented_frame: str | None,
    source_frame: str | None,
) -> NCoreEdge:
    selected = attached if edge is None or edge is attached else validate_static_edge(edge)
    if selected is None:
        msg = "Extrinsics application requires a static mounting"
        raise ValueError(msg)
    if edge is not None and attached is not None:
        if not same_static_mounting(attached, selected):
            msg = "Explicit mounting differs from the mounting attached to the batch"
            raise ValueError(msg)
        selected = attached
    if source_frame is not None and represented_frame not in (None, source_frame):
        msg = f"Declared source frame {source_frame!r} does not match current frame {represented_frame!r}"
        raise ValueError(msg)
    frame = represented_frame if represented_frame is not None else source_frame
    if frame is None:
        msg = "Extrinsics application requires a measurement frame or an explicit source_frame"
        raise ValueError(msg)
    if frame != selected.source_node:
        msg = f"Mounting source {selected.source_node!r} does not match current frame {frame!r}"
        raise ValueError(msg)
    return selected


def rebase_trajectory(
    batch: EgoTrajectory,
    edge: NCoreEdge | None = None,
    *,
    source_frame: str | None = None,
) -> EgoTrajectory:
    """Describe the target body in the same world frame, retaining invalid placeholders.

    Supply `source_frame` to declare the current body frame of an unlabeled batch.
    """
    mounting = _application_mounting(edge, batch.extrinsics, batch.body_frame, source_frame)
    positions = batch.positions_m.copy()
    orientations = batch.orientations_xyzw.copy()
    valid = batch.pose_valid
    if np.any(valid):
        body_in_world = Rotation.from_quat(batch.orientations_xyzw[valid])
        target_in_body = se3_inverse(np.asarray(mounting.T_source_target, dtype=np.float64))
        positions[valid] += body_in_world.apply(target_in_body[:3, 3])
        orientations[valid] = (body_in_world * Rotation.from_matrix(target_in_body[:3, :3])).as_quat()
    return attrs.evolve(
        batch,
        positions_m=positions,
        orientations_xyzw=orientations,
        body_frame=mounting.target_node,
        extrinsics=mounting,
    )


def _rotate_imu_vector(
    values: npt.NDArray[np.float64],
    valid: npt.NDArray[np.bool_] | None,
    rotation: npt.NDArray[np.float64],
    uses_axis: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_] | None]:
    if valid is None:
        return values @ rotation.T, None
    output_valid = np.all(valid[:, None, :] | ~uses_axis, axis=2)
    result = np.where(valid, values, 0.0) @ rotation.T
    return np.where(output_valid, result, np.nan), output_valid


def rotate_imu(
    batch: ImuData,
    edge: NCoreEdge | None = None,
    *,
    source_frame: str | None = None,
    orientation_world_from_sensor: bool = False,
) -> ImuData:
    """Express IMU measurements in target axes at the original measurement origin.

    Supply `source_frame` to declare the current axes of an unlabeled batch.
    Optional orientations require an explicit world-from-sensor convention.
    Their covariance, when supplied, must describe local sensor-axis errors.
    For validity masks, a rotation within float32 rounding of a signed axis
    permutation uses only the corresponding input axis for each output axis.
    """
    mounting = _application_mounting(edge, batch.extrinsics, batch.axes_frame, source_frame)
    if (batch.orientation_quat_xyzw is not None or batch.orientation_covariance is not None) and (
        not orientation_world_from_sensor
    ):
        msg = "IMU orientation requires an explicit world-from-sensor convention and local-axis covariance"
        raise ValueError(msg)
    rotation = np.asarray(mounting.T_source_target[:3, :3], dtype=np.float64)
    absolute_rotation = np.abs(rotation)
    axis_permutation = np.rint(absolute_rotation).astype(np.bool_)
    # ITAR can preserve float32 rounding residue even after promoting the matrix.
    if np.allclose(absolute_rotation, axis_permutation, rtol=0, atol=np.finfo(np.float32).eps):
        uses_axis = axis_permutation
    else:
        uses_axis = absolute_rotation > _AXIS_ROUNDING_TOLERANCE
    angular_velocity, angular_valid = _rotate_imu_vector(
        batch.angular_velocity_rad_s, batch.angular_velocity_valid, rotation, uses_axis
    )
    acceleration, acceleration_valid = _rotate_imu_vector(
        batch.linear_acceleration_m_s2, batch.linear_acceleration_valid, rotation, uses_axis
    )

    def bias(
        values: npt.NDArray[np.float64] | None, valid: npt.NDArray[np.bool_] | None
    ) -> tuple[npt.NDArray[np.float64] | None, npt.NDArray[np.bool_] | None]:
        return (None, None) if values is None else _rotate_imu_vector(values, valid, rotation, uses_axis)

    angular_bias, angular_bias_valid = bias(batch.angular_velocity_bias_rad_s, batch.angular_velocity_bias_valid)
    acceleration_bias, acceleration_bias_valid = bias(
        batch.linear_acceleration_bias_m_s2, batch.linear_acceleration_bias_valid
    )

    def covariance(values: npt.NDArray[np.float64] | None) -> npt.NDArray[np.float64] | None:
        if values is None:
            return None
        # Use the same triangle as the positive semidefinite check.
        row, col = np.triu_indices(3, k=1)
        symmetric = values.copy()
        symmetric[:, row, col] = values[:, col, row]
        rotated = rotation @ symmetric @ rotation.T
        rotated[:, row, col] = rotated[:, col, row]
        return rotated

    orientations = None
    if batch.orientation_quat_xyzw is not None:
        orientations = batch.orientation_quat_xyzw.copy()
        rows = slice(None) if batch.orientation_valid is None else batch.orientation_valid
        selected = orientations[rows]
        if len(selected):
            orientations[rows] = (Rotation.from_quat(selected) * Rotation.from_matrix(rotation.T)).as_quat()
    return attrs.evolve(
        batch,
        angular_velocity_rad_s=angular_velocity,
        angular_velocity_valid=angular_valid,
        linear_acceleration_m_s2=acceleration,
        linear_acceleration_valid=acceleration_valid,
        angular_velocity_bias_rad_s=angular_bias,
        angular_velocity_bias_valid=angular_bias_valid,
        linear_acceleration_bias_m_s2=acceleration_bias,
        linear_acceleration_bias_valid=acceleration_bias_valid,
        angular_velocity_covariance=covariance(batch.angular_velocity_covariance),
        linear_acceleration_covariance=covariance(batch.linear_acceleration_covariance),
        orientation_covariance=covariance(batch.orientation_covariance),
        orientation_quat_xyzw=orientations,
        axes_frame=mounting.target_node,
        extrinsics=mounting,
    )
