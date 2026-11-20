# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapped pose observations and trajectory batch construction."""

from dataclasses import dataclass

import numpy as np

from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory

DEFAULT_FRAME = "world_enu"


_POSITION_COMPONENTS = 3


_QUATERNION_COMPONENTS = 4


REQUIRED_EGO_TRAJECTORY_MAPPING_FIELDS = frozenset(
    {"sensor_timestamp_ns", "position_m", "orientation_xyzw", "pose_valid"}
)


PositionVector = tuple[float, float, float]


QuaternionXyzw = tuple[float, float, float, float]


@dataclass(frozen=True)
class DecodedEgoTrajectorySample:
    """Decoded ego-trajectory protobuf fields normalized for ``EgoTrajectory``."""

    sensor_timestamp_ns: int
    align_timestamp_ns: int
    position_m: PositionVector
    orientation_xyzw: QuaternionXyzw
    pose_valid: bool = True
    host_timestamp_ns: int | None = None
    sequence_counter: int | None = None


def _ego_trajectory_from_samples(
    samples: list[DecodedEgoTrajectorySample],
    *,
    frame: str,
    host: bool,
    sequence: bool,
) -> EgoTrajectory:
    """Build an ``EgoTrajectory`` batch from decoded samples."""
    align = np.array([sample.align_timestamp_ns for sample in samples], dtype=np.int64)
    seq_values = [sample.sequence_counter for sample in samples]
    if sequence and any(v is None or int(v) < 0 or int(v) > int(np.iinfo(np.uint64).max) for v in seq_values):
        msg = "sequence_counter values must be present and fit uint64"
        raise ValueError(msg)
    host_values = [sample.host_timestamp_ns for sample in samples]
    if host and any(v is None for v in host_values):
        msg = "host_timestamp_ns must be present for every ego-trajectory sample"
        raise ValueError(msg)
    return EgoTrajectory(
        align_timestamps_ns=align,
        sensor_timestamps_ns=np.array([sample.sensor_timestamp_ns for sample in samples], dtype=np.int64),
        positions_m=np.asarray([sample.position_m for sample in samples], dtype=np.float64),
        orientations_xyzw=np.asarray([sample.orientation_xyzw for sample in samples], dtype=np.float64),
        pose_valid=np.array([sample.pose_valid for sample in samples], dtype=np.bool_),
        host_timestamps_ns=np.array(host_values, dtype=np.int64) if host else None,
        sequence_counter=np.array(seq_values, dtype=np.uint64) if sequence else None,
        frame=frame,
    )


def _empty_ego_trajectory(
    *,
    frame: str,
    host: bool,
    sequence: bool,
) -> EgoTrajectory:
    """Build an empty ego-trajectory sample batch."""
    empty_ts = np.empty(0, dtype=np.int64)
    return EgoTrajectory(
        align_timestamps_ns=empty_ts,
        sensor_timestamps_ns=empty_ts,
        positions_m=np.empty((0, _POSITION_COMPONENTS), dtype=np.float64),
        orientations_xyzw=np.empty((0, _QUATERNION_COMPONENTS), dtype=np.float64),
        pose_valid=np.empty(0, dtype=np.bool_),
        host_timestamps_ns=np.empty(0, dtype=np.int64) if host else None,
        sequence_counter=np.empty(0, dtype=np.uint64) if sequence else None,
        frame=frame,
    )
