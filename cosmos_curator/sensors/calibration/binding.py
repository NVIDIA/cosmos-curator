# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attach selected calibration without applying it to measurements."""

from copy import copy

from cosmos_curator.sensors.calibration.pose import NCoreEdge, same_static_mounting
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.data.lidar import LidarData

_CALIBRATED_BATCH_TYPES = (CameraData, GpsData, ImuData, EgoTrajectory, LidarData)


def batch_extrinsics(batch: object) -> NCoreEdge | None:
    """Get mounting metadata from a supported decoded batch."""
    return batch.extrinsics if isinstance(batch, _CALIBRATED_BATCH_TYPES) else None


def bind_extrinsics[BatchT](batch: BatchT, edge: NCoreEdge | None) -> BatchT:
    """Attach a validated mounting to supported measurements.

    Array batches receive new shells over their already validated measurements.
    Camera batches retain their iterator and consumption state.
    An equal mounting reuses the batch, and a conflicting mounting raises.
    """
    if edge is None:
        return batch
    if not isinstance(batch, _CALIBRATED_BATCH_TYPES):
        msg = f"Extrinsics binding is unsupported for batch type {type(batch).__name__!r}"
        raise TypeError(msg)
    if batch.extrinsics is not None:
        if not same_static_mounting(batch.extrinsics, edge):
            msg = "Mounting conflicts with extrinsics already attached to the batch"
            raise ValueError(msg)
        return batch
    bound = batch if isinstance(batch, CameraData) else copy(batch)
    object.__setattr__(bound, "extrinsics", edge)
    return bound
