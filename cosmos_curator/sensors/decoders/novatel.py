# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NovAtel OEM7 decoding through EDIE, with strict packet boundaries."""

import math
import threading
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from functools import lru_cache
from types import MappingProxyType
from typing import Literal, cast

import numpy as np
from novatel_edie import (  # type: ignore[import-untyped]  # SDK wheel omits py.typed.
    DATA_TYPE,
    FIELD_TYPE,
    ArrayFieldDefinition,
    FieldDefinition,
    MessageDatabase,
    MessageDefinition,
    NovatelEdieException,
    calculate_crc,
)
from novatel_edie.oem import Decoder as EdieDecoder  # type: ignore[import-untyped]
from novatel_edie.oem import Header, Message, MetaData, get_builtin_database  # type: ignore[import-untyped]

from cosmos_curator.sensors.contracts import Observation, Packet, TimeAxis, _time_axis_clocks, _timestamp_ns
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory, EnuOrigin
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.data.novatel import (
    _DEFAULT_INS_STATUSES,
    _DEFAULT_POSITION_TYPES,
    NovatelBestposData,
    NovatelInspvaxData,
    NovatelInspvaxGeodeticPose,
    NovatelRawimusxData,
    NovatelTimeData,
    _accepted_uint32_codes,
    _column_dtype,
    _require_frame_id,
)

INSPVAX_MESSAGE_ID = 1465
BESTPOS_MESSAGE_ID = 42
TIME_MESSAGE_ID = 101
RAWIMUSX_MESSAGE_ID = 1462
SYNC = b"\xaa\x44\x12"
SHORT_SYNC = b"\xaa\x44\x13"
NS_PER_WEEK = 604_800_000_000_000
_MS_PER_WEEK = 604_800_000
_SECONDS_PER_WEEK = 604_800
_MAX_GPS_WEEK = 65535
_LONG_HEADER_SIZE = 28
_SHORT_HEADER_SIZE = 12
_CRC_SIZE = 4
_SDK_STATE = threading.local()


class NovatelCRCError(ValueError):
    """A NovAtel packet failed CRC validation; decoding stops without resynchronizing."""


@lru_cache(maxsize=1)
def _protocol_database() -> MessageDatabase:
    """Retain protocol integers and byte arrays using isolated EDIE field definitions."""
    source = get_builtin_database()
    database = source.fork()
    for name in ("BESTPOS", "INSPVAX", "TIME"):
        definition = source.get_msg_def(name)
        schemas = {}
        for crc, columns in definition.fields.items():
            preserved = []
            for column in columns:
                preserved_column = column
                if column.type == FIELD_TYPE.ENUM:
                    # EDIE's named enums replace unrecognized codes with EDIE_UNKNOWN.
                    preserved_column = FieldDefinition(column.name, FIELD_TYPE.SIMPLE, "%u", DATA_TYPE.UINT)
                elif column.name == "base_id":
                    # %s truncates at NUL; %u retains the vendor-defined four UCHARs.
                    preserved_column = ArrayFieldDefinition(
                        column.name, column.type, "%u", column.data_type, column.array_length
                    )
                preserved.append(preserved_column)
            schemas[crc] = preserved
        database.append_messages(
            [
                MessageDefinition(
                    definition.id,
                    definition.log_id,
                    definition.name,
                    definition.description,
                    definition.latest_message_crc,
                    schemas,
                )
            ]
        )
    database.lock()
    return database


def _edie() -> EdieDecoder:
    # Packet helpers and independently composed decoders reuse one SDK decoder per thread.
    decoder = getattr(_SDK_STATE, "decoder", None)
    if decoder is None:
        decoder = EdieDecoder(_protocol_database())
        _SDK_STATE.decoder = decoder
    return cast("EdieDecoder", decoder)


def crc32_novatel(data: bytes | bytearray | memoryview) -> int:
    """Calculate the OEM7 CRC through EDIE."""
    return cast("int", calculate_crc(bytes(data)))


def gps_reference_ns(week: int, milliseconds: int) -> int:
    """Normalize GPS-reference week/milliseconds to ns since GPS week zero, without clock correction."""
    if not 0 <= week <= _MAX_GPS_WEEK or not 0 <= milliseconds < _MS_PER_WEEK:
        msg = "Invalid NovAtel GPS-reference week/milliseconds"
        raise ValueError(msg)
    return _timestamp_ns("GPS-reference timestamp", week * NS_PER_WEEK + milliseconds * 1_000_000)


def _decode_header(data: bytes) -> tuple[Header, MetaData]:
    if not (
        (data[:3] == SYNC and len(data) >= _LONG_HEADER_SIZE and data[3] >= _LONG_HEADER_SIZE)
        or (data[:3] == SHORT_SYNC and len(data) >= _SHORT_HEADER_SIZE)
    ):
        msg = "Invalid or incomplete NovAtel binary header"
        raise ValueError(msg)
    metadata = MetaData()
    try:
        header = _edie().decode_header(data, metadata)
    except NovatelEdieException as exc:
        msg = "Invalid NovAtel binary header"
        raise ValueError(msg) from exc
    if data[:3] == SYNC:
        # EDIE normalizes this to 28; retain the declared size, including extension bytes.
        metadata.header_length = data[3]
    return header, metadata


def packet_layout(header: bytes) -> tuple[int, int]:
    """Return header and total packet lengths from a complete minimum header, without body decoding."""
    _, metadata = _decode_header(header)
    return metadata.header_length, metadata.header_length + metadata.binary_msg_length + _CRC_SIZE


@dataclass(frozen=True)
class NovatelPacket:
    """Native packet header fields and body, after exact framing and CRC validation."""

    message_id: int
    gps_week: int
    gps_milliseconds: int
    time_status: int | None
    body: bytes

    @property
    def sensor_timestamp_ns(self) -> int:
        """Receiver GPS-reference clock, ns since GPS week zero."""
        return gps_reference_ns(self.gps_week, self.gps_milliseconds)


def _validated_packet(data: bytes) -> tuple[NovatelPacket, Header, MetaData]:
    header, metadata = _decode_header(data)
    expected_size = metadata.header_length + metadata.binary_msg_length + _CRC_SIZE
    if len(data) != expected_size:
        msg = f"NovAtel packet length mismatch: expected {expected_size}, got {len(data)}"
        raise ValueError(msg)
    if calculate_crc(data[:-_CRC_SIZE]) != int.from_bytes(data[-_CRC_SIZE:], "little"):
        msg = "Invalid NovAtel packet CRC"
        raise NovatelCRCError(msg)
    milliseconds = int(header.milliseconds)
    gps_reference_ns(header.week, milliseconds)
    return (
        NovatelPacket(
            header.message_id,
            header.week,
            milliseconds,
            int(header.time_status) if data[:3] == SYNC else None,
            data[metadata.header_length : -_CRC_SIZE],
        ),
        header,
        metadata,
    )


def decode_packet(data: bytes) -> NovatelPacket:
    """Validate exactly one packet and expose its header/body bytes without decoding measurements."""
    return _validated_packet(data)[0]


# Map EDIE field names into the established NumPy batch columns; values are not transformed here.
_FIELD_NAMES: dict[type, dict[str, str]] = {
    NovatelBestposData: {
        "latitude_deg": "latitude",
        "longitude_deg": "longitude",
        "height_msl_m": "orthometric_height",
        "undulation_m": "undulation",
        "latitude_std_m": "latitude_std_dev",
        "longitude_std_m": "longitude_std_dev",
        "height_std_m": "height_std_dev",
        "diff_age_s": "diff_age",
        "sol_age_s": "solution_age",
        "satellites_tracked": "num_svs",
        "satellites_used": "num_soln_svs",
        "satellites_l1_used": "num_soln_L1_svs",
        "satellites_multi_used": "num_soln_multi_svs",
        "reserved": "extended_solution_status2",
        "ext_sol_status": "ext_sol_stat",
        "galileo_beidou_signal_mask": "gal_and_bds_mask",
        "gps_glonass_signal_mask": "gps_and_glo_mask",
    },
    NovatelInspvaxData: {
        "ins_status": "ins_solution_status",
        "latitude_deg": "latitude",
        "longitude_deg": "longitude",
        "height_msl_m": "orthometric_height",
        "undulation_m": "undulation",
        "north_velocity_m_s": "north_vel",
        "east_velocity_m_s": "east_vel",
        "up_velocity_m_s": "up_vel",
        "roll_deg": "roll",
        "pitch_deg": "pitch",
        "azimuth_deg": "azimuth",
        "latitude_std_m": "latitude_std_dev",
        "longitude_std_m": "longitude_std_dev",
        "height_std_m": "height_std_dev",
        "north_velocity_std_m_s": "north_vel_std_dev",
        "east_velocity_std_m_s": "east_vel_std_dev",
        "up_velocity_std_m_s": "up_vel_std_dev",
        "roll_std_deg": "roll_std_dev",
        "pitch_std_deg": "pitch_std_dev",
        "azimuth_std_deg": "azimuth_std_dev",
        "ext_sol_status": "extended_sol_stat",
        "time_since_update_s": "time_since_update",
    },
    NovatelTimeData: {
        "clock_status": "clock_model_status",
        "receiver_clock_offset_s": "offset",
        "receiver_clock_offset_std_s": "offset_std",
        "utc_offset_s": "utc_offset",
        "utc_status": "utc_time_status",
    },
    NovatelRawimusxData: {
        "imu_info": "imu_status_info",
        "body_gps_week": "gps_week",
        "body_gps_seconds": "gps_seconds",
        "z_accel_count": "accel_z",
        "negative_y_accel_count": "accel_y",
        "x_accel_count": "accel_x",
        "z_gyro_count": "gyro_z",
        "negative_y_gyro_count": "gyro_y",
        "x_gyro_count": "gyro_x",
    },
}
_MESSAGES = {
    NovatelBestposData: (BESTPOS_MESSAGE_ID, 72, "BESTPOS"),
    NovatelInspvaxData: (INSPVAX_MESSAGE_ID, 126, "INSPVAX"),
    NovatelTimeData: (TIME_MESSAGE_ID, 44, "TIME"),
    NovatelRawimusxData: (RAWIMUSX_MESSAGE_ID, 40, "RAWIMUSX"),
}


@dataclass(frozen=True)
class NativeNovatelSample:
    """Validated source packet and an EDIE-decoded body used to construct array batches."""

    header: NovatelPacket
    body: Message


class NovatelEdieDecoder[BatchT: NovatelInspvaxData | NovatelTimeData | NovatelBestposData | NovatelRawimusxData]:
    """Decode selected NovAtel observations through EDIE into typed array batches.

    Supports INSPVAX, TIME, BESTPOS and RAWIMUSX. Packet validation and batch
    construction preserve receiver fields and GPS-reference sensor_timestamp_ns;
    clock mapping and coordinate transforms belong to explicit downstream steps.
    """

    def __init__(
        self,
        *,
        data_type: type[BatchT],
        time_axes: Sequence[TimeAxis],
        sensor_timestamp_source: Literal["message_body", "message_header"] | None = None,
    ) -> None:
        """Declare the clock and select the recorded field used as measurement time.

        Omission selects message_body for RAWIMUSX and message_header otherwise.
        Body week/seconds identify RAWIMUSX measurement applicability; header
        selection is explicit. Other supported messages require message_header.
        Both original time representations remain accessible in protocol batches.
        """
        if data_type not in (NovatelInspvaxData, NovatelTimeData, NovatelBestposData, NovatelRawimusxData):
            msg = "NovAtel decoding supports INSPVAX, TIME, BESTPOS or RAWIMUSX batches"
            raise TypeError(msg)
        if sensor_timestamp_source is None:
            sensor_timestamp_source = "message_body" if data_type is NovatelRawimusxData else "message_header"
        if sensor_timestamp_source not in {"message_body", "message_header"}:
            msg = "sensor_timestamp_source must be message_body or message_header"
            raise ValueError(msg)
        if sensor_timestamp_source == "message_body" and data_type is not NovatelRawimusxData:
            msg = "message_body timestamp selection is supported only for RAWIMUSX"
            raise ValueError(msg)
        self._sensor_timestamp_source = sensor_timestamp_source
        self._type = data_type
        self._axes = MappingProxyType(_time_axis_clocks(time_axes))
        if set(self._axes) != {"sensor_timestamp_ns"}:
            msg = "NovAtel measurement decoding requires exactly sensor_timestamp_ns"
            raise ValueError(msg)

    @property
    def data_type(self) -> type[BatchT]:
        """Selected protocol batch type."""
        return self._type

    @property
    def sensor_timestamp_source(self) -> Literal["message_body", "message_header"]:
        """Effective recorded time source, including the resolved message-specific default."""
        return self._sensor_timestamp_source

    @property
    def time_axes(self) -> Mapping[str, str]:
        """Declared receiver GPS-reference measurement clock."""
        return self._axes

    def _sensor_timestamp_ns(self, sample: NativeNovatelSample) -> int:
        """Normalize only the selected recorded time source without fallback or clock conversion."""
        if self._sensor_timestamp_source == "message_body":
            return body_gps_reference_ns(sample.body.gps_week, sample.body.gps_seconds)
        return sample.header.sensor_timestamp_ns

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[NativeNovatelSample]]:
        """Preserve source order and device status, rejecting malformed selected bodies."""
        message_id, body_size, name = _MESSAGES[self._type]
        for packet in packets:
            header, edie_header, metadata = _validated_packet(packet.data)
            if header.message_id != message_id:
                continue
            if len(header.body) != body_size:
                msg = f"{name} body must be {body_size} bytes, got {len(header.body)}"
                raise ValueError(msg)
            try:
                body = _edie().decode_payload(packet.data[metadata.header_length :], edie_header, metadata)
            except NovatelEdieException as exc:
                msg = f"Invalid {name} message body"
                raise ValueError(msg) from exc
            if not isinstance(body, Message):
                msg = f"EDIE has no supported definition for {name}"
                raise ValueError(msg)  # noqa: TRY004 -- Missing schema is an input-data error, not a caller type error.
            sample = NativeNovatelSample(header, body)
            timestamps = {"sensor_timestamp_ns": self._sensor_timestamp_ns(sample)}
            yield Observation(sample, MappingProxyType(timestamps))

    def batch(  # noqa: C901 -- Explicit header/body fields, fixed-byte columns and the nested INSPVAX pose.
        self, observations: Sequence[Observation[NativeNovatelSample]], *, time_axis: TimeAxis
    ) -> BatchT:
        """Build native read-only arrays; never substitute recorder arrival time for device time."""
        if self._axes.get(time_axis.field) != time_axis.clock:
            msg = "NovAtel batch axis disagrees with decoder clock declarations"
            raise ValueError(msg)
        columns: dict[str, object] = {"clock": time_axis.clock}
        column_fields = list(fields(self._type))
        if self._type is NovatelInspvaxData:
            column_fields.extend(fields(NovatelInspvaxGeodeticPose))
        for field in column_fields:
            name = field.name
            if name in {"clock", "pose"}:
                continue
            if name == "reference_station_id":
                identifiers = [bytes(row.value.body.base_id) for row in observations]
                columns[name] = np.frombuffer(b"".join(identifiers), dtype=np.uint8).reshape(-1, 4)
                continue
            values: list[int | float] = []
            for row in observations:
                header, body = row.value.header, row.value.body
                if name == "align_timestamps_ns":
                    value = row.timestamps_ns[time_axis.field]
                elif name == "sensor_timestamps_ns":
                    value = self._sensor_timestamp_ns(row.value)
                elif name == "header_time_status":
                    value = header.time_status if header.time_status is not None else -1
                elif name in {"gps_week", "gps_milliseconds"}:
                    value = getattr(header, name)
                else:
                    value = getattr(body, _FIELD_NAMES[self._type].get(name, name))
                    value = getattr(value, "value", value)
                values.append(value)
            dtype = _column_dtype(field.type)
            columns[name] = np.array(values, dtype=dtype)
        if self._type is NovatelInspvaxData:
            pose_columns = {field.name: columns.pop(field.name) for field in fields(NovatelInspvaxGeodeticPose)}
            columns["pose"] = NovatelInspvaxGeodeticPose(**pose_columns)  # type: ignore[arg-type]
        return cast("BatchT", self._type(**columns))  # type: ignore[arg-type]


def body_gps_reference_ns(week: int, seconds: float) -> int:
    """Normalize RAWIMUSX body week/seconds, retaining the receiver GPS-reference clock."""
    if not 0 <= week <= _MAX_GPS_WEEK or not math.isfinite(seconds) or not 0 <= seconds < _SECONDS_PER_WEEK:
        msg = "Invalid native RAWIMUSX body GPS week/seconds"
        raise ValueError(msg)
    return _timestamp_ns("RAWIMUSX body GPS-reference timestamp", week * NS_PER_WEEK + round(seconds * 1_000_000_000))


class NovatelGpsDecoder:
    """Decode BESTPOS into generic GPS measurements using the public adapter semantics."""

    def __init__(
        self,
        *,
        time_axes: Sequence[TimeAxis],
        accepted_position_types: Collection[int] = _DEFAULT_POSITION_TYPES,
    ) -> None:
        """Declare GPS-reference time and snapshot the position-qualification policy.

        Defaults match NovatelBestposData.position_validity; callers can pass
        integer codes or EDIE SolType members. Rejected solutions remain as rows
        with invalid positions, and receiver details remain available through
        NovatelEdieDecoder(data_type=NovatelBestposData).
        """
        self._accepted_position_types = _accepted_uint32_codes(accepted_position_types, name="accepted_position_types")
        self._source = NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=time_axes)

    @property
    def accepted_position_types(self) -> frozenset[int]:
        """Effective position-type qualification policy captured at construction."""
        return self._accepted_position_types

    @property
    def sensor_timestamp_source(self) -> Literal["message_body", "message_header"]:
        """Recorded time source used for observations and batches."""
        return self._source.sensor_timestamp_source

    @property
    def time_axes(self) -> Mapping[str, str]:
        """Declared measurement clock."""
        return self._source.time_axes

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[NativeNovatelSample]]:
        """Decode the existing native observation representation."""
        return self._source.decode(packets)

    def batch(self, observations: Sequence[Observation[NativeNovatelSample]], *, time_axis: TimeAxis) -> GpsData:
        """Apply the current datum, altitude and validity conventions."""
        if time_axis.field != "sensor_timestamp_ns":
            msg = "Generic GPS measurements require the GPS-reference sensor_timestamp_ns axis"
            raise ValueError(msg)
        measurements = self._source.batch(observations, time_axis=time_axis)
        qualified = measurements.position_validity(accepted_position_types=self._accepted_position_types)
        return measurements.to_gps(position_valid=qualified)


class NovatelTrajectoryDecoder:
    """Decode INSPVAX into qualified generic poses in one caller-defined fixed ENU frame."""

    def __init__(  # noqa: PLR0913 -- Explicit fixed frame, origin, clock and qualification policy.
        self,
        *,
        time_axes: Sequence[TimeAxis],
        origin: EnuOrigin,
        world_frame: str,
        body_frame: str,
        accepted_ins_statuses: Collection[int] = _DEFAULT_INS_STATUSES,
        accepted_position_types: Collection[int] = _DEFAULT_POSITION_TYPES,
    ) -> None:
        """Snapshot policy and require a resolved origin before any source reads.

        Frame identifiers describe T_world_frame_from_body_frame; labels alone
        apply no spatial transform. Automatic origin resolution belongs to callers,
        which can use NovatelInspvaxData.first_enu_origin across bounded batches.
        """
        origin_value: object = origin
        if not isinstance(origin_value, EnuOrigin):
            msg = "origin must be a concrete EnuOrigin"
            raise TypeError(msg)
        for name, value in (("world_frame", world_frame), ("body_frame", body_frame)):
            if not isinstance(value, str) or not value:
                msg = f"{name} must be a non-empty string"
                raise ValueError(msg)
        self._origin, self._world_frame, self._body_frame = origin, world_frame, body_frame
        self._accepted_ins_statuses = _accepted_uint32_codes(accepted_ins_statuses, name="accepted_ins_statuses")
        self._accepted_position_types = _accepted_uint32_codes(accepted_position_types, name="accepted_position_types")
        self._source = NovatelEdieDecoder(data_type=NovatelInspvaxData, time_axes=time_axes)

    @property
    def origin(self) -> EnuOrigin:
        """Fixed geographic origin of the output ENU frame."""
        return self._origin

    @property
    def world_frame(self) -> str:
        """Identifier of the fixed ENU frame containing output poses."""
        return self._world_frame

    @property
    def body_frame(self) -> str:
        """Identifier of the moving frame whose pose is represented."""
        return self._body_frame

    @property
    def accepted_ins_statuses(self) -> frozenset[int]:
        """Effective INS-status qualification policy captured at construction."""
        return self._accepted_ins_statuses

    @property
    def accepted_position_types(self) -> frozenset[int]:
        """Effective position-type qualification policy captured at construction."""
        return self._accepted_position_types

    @property
    def sensor_timestamp_source(self) -> Literal["message_body", "message_header"]:
        """Recorded time source used for observations and batches."""
        return self._source.sensor_timestamp_source

    @property
    def time_axes(self) -> Mapping[str, str]:
        """Declared receiver GPS-reference measurement clock."""
        return self._source.time_axes

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[NativeNovatelSample]]:
        """Select INSPVAX observations without excluding receiver-quality states."""
        return self._source.decode(packets)

    def batch(self, observations: Sequence[Observation[NativeNovatelSample]], *, time_axis: TimeAxis) -> EgoTrajectory:
        """Qualify and convert each pose while preserving every selected observation and timestamp."""
        measurements = self._source.batch(observations, time_axis=time_axis)
        qualified = measurements.pose_validity(
            accepted_ins_statuses=self._accepted_ins_statuses, accepted_position_types=self._accepted_position_types
        )
        enu = measurements.to_enu(origin=self._origin, world_frame=self._world_frame, body_frame=self._body_frame)
        return enu.to_trajectory(pose_valid=qualified)


class NovatelImuDecoder:
    """Decode RAWIMUSX into generic IMU measurements using a caller-selected event-time field."""

    def __init__(
        self,
        *,
        time_axes: Sequence[TimeAxis],
        axes_frame: str,
        sensor_timestamp_source: Literal["message_body", "message_header"] = "message_body",
        measurement_origin: str | None = None,
    ) -> None:
        """Declare the existing IMU basis and select measurement time before observation selection.

        axes_frame labels the recorded XYZ basis; measurement_origin optionally
        identifies the physical measurement location. Neither applies a spatial
        transform. Body week/seconds is the default timestamp source.
        """
        _require_frame_id(axes_frame, name="axes_frame")
        if measurement_origin is not None:
            _require_frame_id(measurement_origin, name="measurement_origin")
        self._axes_frame = axes_frame
        self._measurement_origin = measurement_origin
        if sensor_timestamp_source not in {"message_body", "message_header"}:
            msg = "sensor_timestamp_source must be message_body or message_header"
            raise ValueError(msg)
        self._source = NovatelEdieDecoder(
            data_type=NovatelRawimusxData, time_axes=time_axes, sensor_timestamp_source=sensor_timestamp_source
        )

    @property
    def axes_frame(self) -> str:
        """Identifier of the existing IMU XYZ basis."""
        return self._axes_frame

    @property
    def measurement_origin(self) -> str | None:
        """Frame identifying the physical measurement location, when supplied."""
        return self._measurement_origin

    @property
    def sensor_timestamp_source(self) -> Literal["message_body", "message_header"]:
        """Effective recorded time source used before observation selection."""
        return self._source.sensor_timestamp_source

    @property
    def time_axes(self) -> Mapping[str, str]:
        """Declared GPS-reference measurement clock."""
        return self._source.time_axes

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[NativeNovatelSample]]:
        """Delegate the selected event timeline before interval or mapping coverage checks."""
        return self._source.decode(packets)

    def batch(self, observations: Sequence[Observation[NativeNovatelSample]], *, time_axis: TimeAxis) -> ImuData:
        """Scale model counts while preserving both timestamp arrays from the protocol batch."""
        if time_axis.field != "sensor_timestamp_ns":
            msg = "Generic IMU measurements require the GPS-reference sensor_timestamp_ns axis"
            raise ValueError(msg)
        measurements = self._source.batch(observations, time_axis=time_axis)
        quality = measurements.imu_validity()
        return measurements.to_imu(
            axes_frame=self._axes_frame,
            linear_acceleration_valid=quality.linear_acceleration_valid,
            angular_velocity_valid=quality.angular_velocity_valid,
            temperature_valid=quality.temperature_valid,
            measurement_origin=self._measurement_origin,
        )
