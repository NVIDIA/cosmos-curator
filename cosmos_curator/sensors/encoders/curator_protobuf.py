# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serialize sensor measurements using the Curator Protobuf schemas.

The payload carries sensor timestamps on the batch's declared clock. The
caller conveys that clock and any frame or altitude reference separately
and supplies the MCAP log and publish times when writing a recording.
Keep the batch's backing arrays unchanged until iteration finishes.
"""

import math
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
from google.protobuf.descriptor_pb2 import FileDescriptorSet

from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.schemas.egotrajectory_pb2 import EgotrajectorySample
from cosmos_curator.sensors.schemas.gps_pb2 import GpsSample
from cosmos_curator.sensors.schemas.imu_pb2 import ImuSample

_DEGREES_PER_TURN = 360.0


def protobuf_schema(message_type: type[GpsSample | ImuSample | EgotrajectorySample]) -> tuple[str, str, bytes]:
    """Return ``(name, encoding, data)`` for ``writer.register_schema(*protobuf_schema(...))``.

    The name is the message's full name, the encoding is ``"protobuf"``, and the data is
    a serialized descriptor set for the message's schema file.
    """
    descriptor = message_type.DESCRIPTOR
    descriptor_set = FileDescriptorSet()
    descriptor.file.CopyToProto(descriptor_set.file.add())
    return descriptor.full_name, "protobuf", descriptor_set.SerializeToString()


def _validate_timestamps(timestamps_ns: npt.NDArray[np.int64]) -> None:
    if np.any(timestamps_ns < 0):
        msg = "sensor_timestamps_ns must be nonnegative for the Protobuf uint64 sensor_timestamp_ns field"
        raise ValueError(msg)


def encode_gps_batch(batch: GpsData) -> Iterator[bytes]:
    """Return one GpsSample per row with position, velocity, supported quality fields, and validity.

    ENU velocity maps to course (degrees clockwise from north), horizontal speed, and climb.
    Speed requires valid horizontal components and a finite result. Course also
    requires nonzero horizontal motion. Climb requires a valid, finite up component.
    Timestamps are validated on call, before any payload is produced.
    """
    _validate_timestamps(batch.sensor_timestamps_ns)
    return _iter_gps(batch)


def _iter_gps(batch: GpsData) -> Iterator[bytes]:
    for row, timestamp_ns in enumerate(batch.sensor_timestamps_ns):
        latitude_valid, longitude_valid, altitude_valid = map(bool, batch.position_valid[row])
        sample = GpsSample(
            sensor_timestamp_ns=int(timestamp_ns),
            latitude_deg=float(batch.latitude_deg[row]),
            longitude_deg=float(batch.longitude_deg[row]),
            altitude_m=float(batch.altitude_m[row]),
            latitude_valid=latitude_valid,
            longitude_valid=longitude_valid,
            altitude_valid=altitude_valid,
        )
        if batch.satellites_used is not None and batch.satellites_used_valid is not None:
            sample.satellites_used = int(batch.satellites_used[row])
            sample.satellites_used_valid = bool(batch.satellites_used_valid[row])
        for field in ("horizontal_accuracy_m", "vertical_accuracy_m", "hdop", "vdop", "pdop"):
            values = getattr(batch, field)
            valid = getattr(batch, f"{field}_valid")
            if values is not None and valid is not None:
                setattr(sample, field, float(values[row]))
                setattr(sample, f"{field}_valid", bool(valid[row]))
        if batch.velocity_enu_m_s is not None and batch.velocity_valid is not None:
            east, north, up = map(float, batch.velocity_enu_m_s[row])
            east_valid, north_valid, up_valid = map(bool, batch.velocity_valid[row])
            sample.speed_m_s = math.hypot(east, north)
            sample.climb_m_s = up
            finite_speed = math.isfinite(sample.speed_m_s)
            has_course = finite_speed and sample.speed_m_s > 0.0
            sample.speed_valid = east_valid and north_valid and finite_speed
            sample.course_valid = sample.speed_valid and has_course
            if has_course:
                course_deg = math.degrees(math.atan2(east, north)) % _DEGREES_PER_TURN
                # A tiny negative bearing can round up to 360 during normalization.
                sample.course_deg = 0.0 if course_deg == _DEGREES_PER_TURN else course_deg
            sample.climb_valid = up_valid and math.isfinite(up)
        yield sample.SerializeToString()


def encode_imu_batch(batch: ImuData) -> Iterator[bytes]:
    """Return one ImuSample per row with motion measurements and supported optional fields.

    Timestamps are validated on call, before any payload is produced.
    """
    _validate_timestamps(batch.sensor_timestamps_ns)
    return _iter_imu(batch)


def _iter_imu(batch: ImuData) -> Iterator[bytes]:
    vectors = [
        ("angular_velocity", "rad_s", batch.angular_velocity_rad_s, batch.angular_velocity_valid),
        ("linear_acceleration", "m_s2", batch.linear_acceleration_m_s2, batch.linear_acceleration_valid),
        ("angular_velocity_bias", "rad_s", batch.angular_velocity_bias_rad_s, batch.angular_velocity_bias_valid),
        ("linear_acceleration_bias", "m_s2", batch.linear_acceleration_bias_m_s2, batch.linear_acceleration_bias_valid),
    ]
    for row, timestamp_ns in enumerate(batch.sensor_timestamps_ns):
        sample = ImuSample(sensor_timestamp_ns=int(timestamp_ns))
        for measurement, unit, values, valid in vectors:
            if values is None:
                continue
            for axis, name in enumerate("xyz"):
                setattr(sample, f"{measurement}_{name}_{unit}", float(values[row, axis]))
                setattr(sample, f"{measurement}_{name}_valid", valid is None or bool(valid[row, axis]))
        if batch.temperature_c is not None:
            sample.temperature_c = float(batch.temperature_c[row])
            sample.temperature_valid = batch.temperature_valid is None or bool(batch.temperature_valid[row])
        if batch.sequence_counter is not None:
            sample.sequence_counter = int(batch.sequence_counter[row])
        yield sample.SerializeToString()


def encode_ego_trajectory_batch(
    batch: EgoTrajectory,
    *,
    enu_world_frame: str = "world_enu",
    sensor_body_frame: str | None = None,
) -> Iterator[bytes]:
    """Return one EgotrajectorySample per row, retaining invalid pose placeholders.

    Sensor timestamps are serialized unchanged on the batch's declared clock.
    Readers interpret their epoch and counting rules using source context. Apply
    an explicit clock mapping upstream when a consumer needs another timeline.
    The v1 schema requires sensor-body poses in clip-local ENU; the batch's frame
    must match the declared ``enu_world_frame``.

    A batch that names its ``body_frame`` must match the declared ``sensor_body_frame``,
    so poses of another body (such as the vehicle) are not written as sensor poses.
    An unlabeled batch is encoded as given; the caller vouches that it holds sensor poses.
    """
    _validate_timestamps(batch.sensor_timestamps_ns)
    if batch.frame != enu_world_frame:
        msg = f"expected trajectory ENU world frame {enu_world_frame!r}, got {batch.frame!r}"
        raise ValueError(msg)
    if batch.body_frame is not None and batch.body_frame != sensor_body_frame:
        msg = (
            f"expected trajectory sensor body frame {sensor_body_frame!r}, got {batch.body_frame!r}; "
            "declare sensor_body_frame or rebase the poses onto the sensor before encoding"
        )
        raise ValueError(msg)
    return _iter_ego_trajectory(batch)


def _iter_ego_trajectory(batch: EgoTrajectory) -> Iterator[bytes]:
    for row, timestamp_ns in enumerate(batch.sensor_timestamps_ns):
        sample = EgotrajectorySample(
            sensor_timestamp_ns=int(timestamp_ns),
            position_m=map(float, batch.positions_m[row]),
            orientation_xyzw=map(float, batch.orientations_xyzw[row]),
            pose_valid=bool(batch.pose_valid[row]),
        )
        if batch.sequence_counter is not None:
            sample.sequence_counter = int(batch.sequence_counter[row])
        yield sample.SerializeToString()
