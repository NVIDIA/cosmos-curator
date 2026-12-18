# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serialize sensor batches as Foxglove Protobuf messages.

Payloads carry the supplied sensor timestamps. Callers apply any clock
mapping upstream, supply MCAP log and publish times separately, and keep
the batch arrays unchanged until iteration finishes.
"""

from collections.abc import Iterator
from typing import cast

import numpy as np
from google.protobuf.descriptor import FileDescriptor
from google.protobuf.descriptor_pb2 import FileDescriptorSet
from google.protobuf.message import Message

from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData

__all__ = ["encode_location_fix_batch", "encode_pose_in_frame_batch", "protobuf_schema"]

_NS_PER_SECOND = 1_000_000_000
_MAX_LATITUDE_DEG = 90
_MAX_LONGITUDE_DEG = 180


def protobuf_schema(message_type: type[Message]) -> tuple[str, str, bytes]:
    """Return ``(name, encoding, data)`` for ``writer.register_schema(*protobuf_schema(...))``.

    The name is the message's full name, the encoding is ``"protobuf"``, and the descriptor set
    includes the schema file and its dependencies.
    """
    descriptor = message_type.DESCRIPTOR
    descriptor_set = FileDescriptorSet()
    included: set[str] = set()

    def add_file(file: FileDescriptor) -> None:
        if file.name in included:
            return
        for dependency in file.dependencies:
            add_file(dependency)
        file.CopyToProto(descriptor_set.file.add())
        included.add(file.name)

    add_file(descriptor.file)
    return descriptor.full_name, "protobuf", descriptor_set.SerializeToString()


def encode_location_fix_batch(batch: GpsData, *, frame_id: str) -> Iterator[bytes]:
    """Return one LocationFix per row in input order.

    Supply the GNSS sensor frame. All rows must be usable WGS-84 fixes with
    ellipsoidal heights. Invalid input fails on call.
    """
    if not frame_id.strip():
        msg = "Foxglove LocationFix requires a nonempty sensor frame_id"
        raise ValueError(msg)
    if batch.altitude_reference != "wgs84_ellipsoidal":
        msg = "Foxglove LocationFix requires WGS-84 ellipsoidal altitude"
        raise ValueError(msg)
    if not (
        batch.position_valid.all()
        and (np.abs(batch.latitude_deg) <= _MAX_LATITUDE_DEG).all()
        and (np.abs(batch.longitude_deg) <= _MAX_LONGITUDE_DEG).all()
        and np.isfinite(batch.altitude_m).all()
    ):
        msg = "Foxglove LocationFix requires valid finite coordinates within WGS-84 bounds for every row"
        raise ValueError(msg)
    return _iter_location_fixes(batch, frame_id)


def _iter_location_fixes(batch: GpsData, frame_id: str) -> Iterator[bytes]:
    from foxglove_schemas_protobuf.LocationFix_pb2 import LocationFix  # noqa: PLC0415 -- Only for Foxglove GPS.

    satellites_used, satellites_used_valid = batch.satellites_used, batch.satellites_used_valid
    for row, timestamp_ns in enumerate(batch.sensor_timestamps_ns):
        sample = LocationFix(
            frame_id=frame_id,
            latitude=float(batch.latitude_deg[row]),
            longitude=float(batch.longitude_deg[row]),
            altitude=float(batch.altitude_m[row]),
        )
        sample.timestamp.seconds, sample.timestamp.nanos = divmod(int(timestamp_ns), _NS_PER_SECOND)
        if satellites_used is not None and satellites_used_valid is not None and satellites_used_valid[row]:
            sample.metadata.add(key="satellites_used", value=str(int(satellites_used[row])))
        yield cast("bytes", sample.SerializeToString())


def encode_pose_in_frame_batch(batch: EgoTrajectory) -> Iterator[bytes]:
    """Return one PoseInFrame per row in the batch's parent frame.

    The batch coordinates and quaternion order are preserved. Any invalid
    pose fails on call.
    """
    if not batch.pose_valid.all():
        msg = "Foxglove PoseInFrame requires a valid pose in every row"
        raise ValueError(msg)
    return _iter_poses_in_frame(batch)


def _iter_poses_in_frame(batch: EgoTrajectory) -> Iterator[bytes]:
    from foxglove_schemas_protobuf.PoseInFrame_pb2 import PoseInFrame  # noqa: PLC0415 -- Only for Foxglove poses.

    for row, timestamp_ns in enumerate(batch.sensor_timestamps_ns):
        sample = PoseInFrame(frame_id=batch.frame)
        sample.timestamp.seconds, sample.timestamp.nanos = divmod(int(timestamp_ns), _NS_PER_SECOND)
        position = sample.pose.position
        position.x, position.y, position.z = map(float, batch.positions_m[row])
        orientation = sample.pose.orientation
        orientation.x, orientation.y, orientation.z, orientation.w = map(float, batch.orientations_xyzw[row])
        yield cast("bytes", sample.SerializeToString())
