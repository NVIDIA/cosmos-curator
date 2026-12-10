# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode embedded-schema protobuf messages using explicit field mappings."""

from collections.abc import Generator, Iterator, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from google.protobuf.message import DecodeError, Message

from cosmos_curator.sensors.contracts import Observation, Packet, StreamMetadata, TimeAxis, _time_axis_clocks
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsAltitudeReference, GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.ego_trajectory import (
    DEFAULT_FRAME,
    REQUIRED_EGO_TRAJECTORY_MAPPING_FIELDS,
    DecodedEgoTrajectorySample,
    _ego_trajectory_from_samples,
    _empty_ego_trajectory,
)
from cosmos_curator.sensors.decoders.gps import (
    REQUIRED_GPS_MAPPING_FIELDS,
    DecodedGpsSample,
    _empty_gps_data,
    _gps_data_from_samples,
)
from cosmos_curator.sensors.decoders.imu import (
    REQUIRED_IMU_MAPPING_FIELDS,
    DecodedImuSample,
    _empty_imu_data,
    _imu_data_from_samples,
)
from cosmos_curator.sensors.decoders.protobuf_mapper import ProtobufRowMapper, load_spec

type _DecodedSample = DecodedGpsSample | DecodedImuSample | DecodedEgoTrajectorySample


def protobuf_message_class(metadata: StreamMetadata) -> type[Message]:
    """Resolve a protobuf class from a stream's embedded descriptor set, validating its encodings."""
    if metadata.encoding != "protobuf" or metadata.schema_encoding != "protobuf":
        msg = f"stream {metadata.name!r} requires protobuf payload and schema encodings"
        raise ValueError(msg)
    descriptor_set = descriptor_pb2.FileDescriptorSet()
    try:
        descriptor_set.ParseFromString(metadata.schema_data)
        pool = descriptor_pool.DescriptorPool()
        message_factory.GetMessages(descriptor_set.file, pool=pool)
        descriptor = pool.FindMessageTypeByName(metadata.schema_name)
        return cast("type[Message]", message_factory.GetMessageClass(descriptor))
    except (DecodeError, KeyError, TypeError, ValueError) as error:
        msg = f"invalid protobuf schema {metadata.schema_name!r} for stream {metadata.name!r}"
        raise ValueError(msg) from error


def _gps_altitude_reference(mapping_spec: Mapping[str, Any], data_type: type) -> GpsAltitudeReference:
    if "altitude_reference" in mapping_spec and data_type is not GpsData:
        msg = "altitude_reference applies only to GPS mappings"
        raise ValueError(msg)
    if data_type is GpsData and (unknown_keys := mapping_spec.keys() - {"root", "fields", "altitude_reference"}):
        msg = f"unknown top-level GPS mapping keys: {', '.join(sorted(map(str, unknown_keys)))}"
        raise ValueError(msg)
    altitude_reference = mapping_spec.get("altitude_reference", "wgs84_ellipsoidal")
    if altitude_reference not in ("wgs84_ellipsoidal", "mean_sea_level"):
        msg = "altitude_reference must be wgs84_ellipsoidal or mean_sea_level"
        raise ValueError(msg)
    return cast("GpsAltitudeReference", altitude_reference)


class ProtobufDecoder[DataT: GpsData | ImuData | EgoTrajectory]:
    """Map protobuf observations into a supported sensor data type."""

    def __init__(
        self,
        mapping: str | Path | Mapping[str, Any],
        *,
        data_type: type[DataT],
        time_axes: Sequence[TimeAxis],
        frame: str = DEFAULT_FRAME,
    ) -> None:
        """Bind a field mapping, output type, clock declarations, and optional pose frame."""
        target: type[DecodedGpsSample | DecodedImuSample | DecodedEgoTrajectorySample]
        if data_type is GpsData:
            target, required = DecodedGpsSample, REQUIRED_GPS_MAPPING_FIELDS
        elif data_type is ImuData:
            target, required = DecodedImuSample, REQUIRED_IMU_MAPPING_FIELDS
        elif data_type is EgoTrajectory:
            if not frame:
                msg = "pose frame must be nonempty"
                raise ValueError(msg)
            target, required = DecodedEgoTrajectorySample, REQUIRED_EGO_TRAJECTORY_MAPPING_FIELDS
        else:
            msg = f"unsupported protobuf output data type: {data_type!r}"
            raise TypeError(msg)
        self._data_type: type[DataT] = data_type
        self._frame = frame
        mapping_spec = load_spec(mapping)
        self._altitude_reference = _gps_altitude_reference(mapping_spec, data_type)
        self._mapper: ProtobufRowMapper[_DecodedSample] = ProtobufRowMapper(mapping_spec, target_cls=target)
        self._fields = self._mapper.mapped_target_names
        if missing := required - self._fields:
            msg = f"mapping is missing required fields: {', '.join(sorted(missing))}"
            raise ValueError(msg)
        self._time_axes = MappingProxyType(_time_axis_clocks(time_axes))
        self._message_classes: dict[StreamMetadata, type[Message]] = {}
        if data_type is ImuData:
            for validity, value in (
                ("temperature_valid", "temperature_c"),
                ("angular_velocity_bias_valid", "angular_velocity_bias_rad_s"),
                ("linear_acceleration_bias_valid", "linear_acceleration_bias_m_s2"),
            ):
                if validity in self._fields and value not in self._fields:
                    msg = f"mapping {validity!r} requires {value!r}"
                    raise ValueError(msg)

    @property
    def time_axes(self) -> Mapping[str, str]:
        """Declared clocks for decoded and envelope timestamps."""
        return self._time_axes

    def decode(self, packets: Iterator[Packet]) -> Generator[Observation[_DecodedSample]]:
        """Parse mapped observations in source order using each stream's embedded schema."""
        for packet in packets:
            if packet.metadata not in self._message_classes:
                self._message_classes[packet.metadata] = protobuf_message_class(packet.metadata)
            message = self._message_classes[packet.metadata]()
            try:
                message.ParseFromString(packet.data)
            except DecodeError as error:
                msg = f"invalid protobuf payload on stream {packet.metadata.name!r}"
                raise ValueError(msg) from error
            sample = self._mapper(message, mcap_logtime_ns=packet.timestamps_ns.get("log_time_ns"))
            timestamps = {
                **packet.timestamps_ns,
                "sensor_timestamp_ns": sample.sensor_timestamp_ns,
                "align_timestamp_ns": sample.align_timestamp_ns,
            }
            if sample.host_timestamp_ns is not None:
                timestamps["host_timestamp_ns"] = sample.host_timestamp_ns
            yield Observation(sample, MappingProxyType(timestamps))

    def batch(self, observations: Sequence[Observation[_DecodedSample]], *, time_axis: TimeAxis) -> DataT:
        """Assemble mapped observations with existing validity and field-presence rules."""
        if self._time_axes.get(time_axis.field) != time_axis.clock:
            msg = "protobuf batch axis disagrees with decoder clock declarations"
            raise ValueError(msg)
        sensor_clock = self._time_axes.get("sensor_timestamp_ns")
        alignment_clock = (
            self._time_axes.get("align_timestamp_ns") if "align_timestamp_ns" in self._fields else sensor_clock
        )
        if sensor_clock is None or alignment_clock is None:
            msg = "Measurement timestamp fields require explicit clock declarations"
            raise ValueError(msg)
        if sensor_clock != alignment_clock or sensor_clock != time_axis.clock:
            msg = "Measurement timestamp fields must share one clock; convert clocks explicitly"
            raise ValueError(msg)
        samples = [row.value for row in observations]
        if self._data_type is GpsData:
            return cast(
                "DataT",
                _gps_data_from_samples(
                    cast("list[DecodedGpsSample]", samples),
                    self._fields,
                    time_axis.clock,
                    altitude_reference=self._altitude_reference,
                )
                if samples
                else _empty_gps_data(
                    clock=time_axis.clock,
                    mapped_optional_scalar_names=self._fields,
                    altitude_reference=self._altitude_reference,
                ),
            )
        if self._data_type is ImuData:
            options = {
                "sequence": "sequence_counter" in self._fields,
                "temperature": "temperature_c" in self._fields,
                "angular_velocity_bias": "angular_velocity_bias_rad_s" in self._fields,
                "linear_acceleration_bias": "linear_acceleration_bias_m_s2" in self._fields,
            }
            return cast(
                "DataT",
                _imu_data_from_samples(cast("list[DecodedImuSample]", samples), clock=time_axis.clock, **options)
                if samples
                else _empty_imu_data(clock=time_axis.clock, **options),
            )
        return cast(
            "DataT",
            _ego_trajectory_from_samples(
                cast("list[DecodedEgoTrajectorySample]", samples),
                frame=self._frame,
                clock=time_axis.clock,
                sequence="sequence_counter" in self._fields,
            )
            if samples
            else _empty_ego_trajectory(
                frame=self._frame,
                clock=time_axis.clock,
                sequence="sequence_counter" in self._fields,
            ),
        )
