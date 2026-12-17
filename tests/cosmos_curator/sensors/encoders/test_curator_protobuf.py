# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify Curator Protobuf payloads and MCAP readback."""

from collections.abc import Callable, Iterator
from contextlib import closing
from io import BytesIO
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from attrs import evolve
from google.protobuf.descriptor_pb2 import FileDescriptorSet
from mcap.writer import Writer

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.encoders.curator_protobuf import (
    encode_ego_trajectory_batch,
    encode_gps_batch,
    encode_imu_batch,
    protobuf_schema,
)
from cosmos_curator.sensors.schemas.egotrajectory_pb2 import EgotrajectorySample
from cosmos_curator.sensors.schemas.gps_pb2 import GpsSample
from cosmos_curator.sensors.schemas.imu_pb2 import ImuSample

_EXAMPLES = Path(__file__).parents[4] / "cosmos_curator/sensors/examples"
_AXIS = TimeAxis("sensor_timestamp_ns", "device")
_TRAJECTORY_AXIS = TimeAxis("sensor_timestamp_ns", "utc")
_MAX_TIMESTAMP = np.iinfo(np.int64).max

type Batch = GpsData | ImuData | EgoTrajectory
type Encoder = Callable[[Batch], Iterator[bytes]]
type MessageType = type[GpsSample | ImuSample | EgotrajectorySample]

_CASES = [
    ("gps", encode_gps_batch, GpsSample),
    ("imu", encode_imu_batch, ImuSample),
    ("egotrajectory", encode_ego_trajectory_batch, EgotrajectorySample),
]


def _batch(kind: str, timestamps: list[int], *, optional: bool) -> Batch:
    count = len(timestamps)
    common = {
        "clock": _TRAJECTORY_AXIS.clock if kind == "egotrajectory" else _AXIS.clock,
        "sensor_timestamps_ns": np.array(timestamps, dtype=np.int64),
        "align_timestamps_ns": np.arange(100, 100 + count, dtype=np.int64),
    }
    varied = np.arange(count, dtype=np.float64)
    valid = np.arange(count) % 2 == 0
    axes_valid = np.column_stack((valid, ~valid, valid))
    if kind == "gps":
        extras = {}
        if optional:
            extras = {
                "satellites_used": np.arange(count, dtype=np.uint32) + 5,
                "satellites_used_valid": valid,
            }
            for offset, field in enumerate(("hdop", "vdop", "pdop", "horizontal_accuracy_m", "vertical_accuracy_m"), 1):
                extras[field] = varied + offset
                extras[f"{field}_valid"] = valid
            extras["velocity_enu_m_s"] = np.column_stack((varied + 3, varied + 4, varied - 1))
            extras["velocity_valid"] = axes_valid
        return GpsData(
            **common,
            latitude_deg=varied + 30,
            longitude_deg=varied + 40,
            altitude_m=np.where(valid, varied + 50, np.nan),
            position_valid=axes_valid,
            **extras,
        )
    if kind == "imu":
        extras = {}
        if optional:
            extras = {
                "sequence_counter": np.arange(count, dtype=np.uint64) + np.uint64(2**63),
                "temperature_c": np.where(valid, varied + 20, np.nan),
                "temperature_valid": valid,
                "angular_velocity_bias_rad_s": np.column_stack((varied + 1, varied + 2, varied + 3)),
                "linear_acceleration_bias_m_s2": np.column_stack((varied + 4, varied + 5, varied + 6)),
                "linear_acceleration_bias_valid": axes_valid,
                "linear_acceleration_valid": axes_valid,
            }
        return ImuData(
            **common,
            angular_velocity_rad_s=np.where(axes_valid, np.column_stack((varied, varied + 1, varied + 2)), np.nan),
            angular_velocity_valid=axes_valid,
            linear_acceleration_m_s2=np.column_stack((varied + 3, varied + 4, varied + 5)),
            **extras,
        )
    return EgoTrajectory(
        **common,
        positions_m=np.where(valid[:, None], np.array([1.0, 2.0, 3.0]), 0.0),
        orientations_xyzw=np.where(valid[:, None], np.array([0.0, 0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])),
        pose_valid=valid,
        frame="world_enu",
        sequence_counter=np.arange(count, dtype=np.uint64) + 10 if optional else None,
    )


def _assert_gps_velocity(batch: GpsData, messages: list[GpsSample]) -> None:
    if batch.velocity_enu_m_s is None or batch.velocity_valid is None:
        assert not any(m.course_valid or m.speed_valid or m.climb_valid for m in messages)
        return
    east, north, up = batch.velocity_enu_m_s.T
    np.testing.assert_allclose([m.course_deg for m in messages], np.degrees(np.arctan2(east, north)) % 360)
    np.testing.assert_allclose([m.speed_m_s for m in messages], np.hypot(east, north))
    np.testing.assert_array_equal([m.climb_m_s for m in messages], up)
    horizontal_valid = batch.velocity_valid[:, 0] & batch.velocity_valid[:, 1]
    np.testing.assert_array_equal([m.course_valid for m in messages], horizontal_valid)
    np.testing.assert_array_equal([m.speed_valid for m in messages], horizontal_valid)
    np.testing.assert_array_equal([m.climb_valid for m in messages], batch.velocity_valid[:, 2])


@pytest.mark.parametrize(("kind", "encoder"), [(kind, encoder) for kind, encoder, _ in _CASES])
def test_empty_and_negative_timestamps(kind: str, encoder: object) -> None:
    """Reject a negative sensor timestamp before emitting any payloads."""
    encode = cast("Encoder", encoder)
    assert list(encode(_batch(kind, [], optional=False))) == []
    batch = _batch(kind, [1, -1], optional=False)
    with pytest.raises(ValueError, match="sensor_timestamps_ns must be nonnegative"):
        encode(batch)


@pytest.mark.parametrize(
    ("kind", "encode", "message_type", "axis"),
    [
        (kind, encode, message_type, _TRAJECTORY_AXIS if kind == "egotrajectory" else _AXIS)
        for kind, encode, message_type in _CASES
    ]
    + [
        (
            "egotrajectory",
            encode_ego_trajectory_batch,
            EgotrajectorySample,
            TimeAxis("sensor_timestamp_ns", "novatel_gps_reference"),
        )
    ],
)
@pytest.mark.parametrize("optional", [False, True])
def test_mcap_readback(kind: str, encode: object, message_type: MessageType, axis: TimeAxis, *, optional: bool) -> None:
    """Read serialized measurements through generated bindings and the existing decoder."""
    # Use decreasing sensor times and a distinct recorder timeline to expose accidental reordering.
    timestamps = [_MAX_TIMESTAMP, 0] if optional else [0]
    batch = evolve(_batch(kind, timestamps, optional=optional), clock=axis.clock)
    payloads = list(cast("Encoder", encode)(batch))
    messages = [message_type.FromString(data) for data in payloads]
    assert [message.sensor_timestamp_ns for message in messages] == timestamps

    name, encoding, schema_data = protobuf_schema(message_type)
    assert encoding == "protobuf"
    schema = FileDescriptorSet.FromString(schema_data)
    descriptor = schema.file[0].message_type[0]
    assert name == f"cosmos_curator.sensors.{kind}.v1.{message_type.__name__}"
    assert list(descriptor.reserved_name) == ["host_timestamp_ns"]
    assert [(r.start, r.end) for r in descriptor.reserved_range] == [(2, 3)]

    decoder = ProtobufDecoder(_EXAMPLES / f"{kind}_protobuf_mapping.yaml", data_type=type(batch), time_axes=[axis])
    with BytesIO() as stream:
        writer = Writer(stream)
        writer.start()
        schema_id = writer.register_schema(*protobuf_schema(message_type))
        channel_id = writer.register_channel(kind, "protobuf", schema_id)
        for row, data in enumerate(payloads):
            writer.add_message(channel_id, log_time=100 + row, publish_time=90 + row, data=data)
        writer.finish()
        stream.seek(0)
        with McapContainer(stream) as container, closing(container.packets(channel_id=channel_id).scan()) as packets:
            observations = list(decoder.decode(packets))
    decoded = decoder.batch(observations, time_axis=axis)
    np.testing.assert_array_equal(decoded.sensor_timestamps_ns, timestamps)
    np.testing.assert_array_equal(decoded.align_timestamps_ns, timestamps)
    assert decoded.clock == batch.clock
    assert observations[0].timestamps_ns["log_time_ns"] == 100
    assert observations[0].timestamps_ns["publish_time_ns"] == 90

    if kind == "gps":
        fields = ("latitude_deg", "longitude_deg", "altitude_m", "position_valid")
        optional_fields = ("satellites_used", "horizontal_accuracy_m", "vertical_accuracy_m", "hdop", "vdop", "pdop")
        optional_fields += tuple(f"{field}_valid" for field in optional_fields)
        _assert_gps_velocity(cast("GpsData", batch), cast("list[GpsSample]", messages))
    elif kind == "imu":
        fields = ("angular_velocity_rad_s", "linear_acceleration_m_s2", "angular_velocity_valid")
        optional_fields = (
            "sequence_counter",
            "temperature_c",
            "temperature_valid",
            "angular_velocity_bias_rad_s",
            "angular_velocity_bias_valid",
            "linear_acceleration_bias_m_s2",
            "linear_acceleration_bias_valid",
        )
        expected_validity = batch.linear_acceleration_valid
        if expected_validity is None:
            expected_validity = np.ones((len(timestamps), 3), dtype=bool)
        np.testing.assert_array_equal(decoded.linear_acceleration_valid, expected_validity)
    else:
        fields = ("positions_m", "orientations_xyzw", "pose_valid")
        optional_fields = ("sequence_counter",)
    for field in fields:
        np.testing.assert_array_equal(getattr(decoded, field), getattr(batch, field), err_msg=field)
    for field in optional_fields:
        actual, expected = getattr(decoded, field), getattr(batch, field)
        if optional and field == "angular_velocity_bias_valid":
            expected = np.ones((len(timestamps), 3), dtype=bool)
        np.testing.assert_array_equal(actual, np.zeros_like(actual) if expected is None else expected, err_msg=field)


@pytest.mark.parametrize(
    ("east", "north", "course"),
    [
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 90.0),
        (0.0, -1.0, 180.0),
        (-1.0, 0.0, 270.0),
        (-1.0, 1.0, 315.0),
        (-1e-16, 1.0, 0.0),
        (0.0, 0.0, None),
        (0.0, -0.0, None),
        (float("nan"), 1.0, None),
    ],
)
def test_gps_course_convention(east: float, north: float, course: float | None) -> None:
    """Encode a finite course in [0, 360) only when the horizontal motion defines one."""
    batch = GpsData(
        clock=_AXIS.clock,
        sensor_timestamps_ns=np.array([0], dtype=np.int64),
        align_timestamps_ns=np.array([0], dtype=np.int64),
        latitude_deg=np.array([0.0]),
        longitude_deg=np.array([0.0]),
        altitude_m=np.array([0.0]),
        position_valid=np.ones((1, 3), dtype=bool),
        velocity_enu_m_s=np.array([[east, north, 0.5]]),
        velocity_valid=np.ones((1, 3), dtype=bool),
    )
    (message,) = [GpsSample.FromString(data) for data in encode_gps_batch(batch)]
    assert message.course_deg == pytest.approx(0.0 if course is None else course)
    np.testing.assert_allclose(message.speed_m_s, np.hypot(east, north))
    assert message.climb_m_s == 0.5
    assert message.course_valid is (course is not None)
    assert message.speed_valid is bool(np.isfinite(np.hypot(east, north)))
    assert message.climb_valid


def test_trajectory_requires_declared_enu_world_frame() -> None:
    """Require callers to identify the v1 representations before writing payloads."""
    batch = cast("EgoTrajectory", _batch("egotrajectory", [1], optional=False))
    with pytest.raises(ValueError, match=r"expected trajectory ENU world frame.*world_ned"):
        encode_ego_trajectory_batch(evolve(batch, frame="world_ned"))
    labeled = evolve(batch, frame="clip_enu")
    (payload,) = encode_ego_trajectory_batch(labeled, enu_world_frame="clip_enu")
    assert EgotrajectorySample.FromString(payload).sensor_timestamp_ns == 1


def test_trajectory_requires_declared_sensor_body_frame() -> None:
    """Reject labeled non-sensor bodies; encode unlabeled or matching sensor bodies."""
    batch = cast("EgoTrajectory", _batch("egotrajectory", [1], optional=False))
    assert batch.body_frame is None
    assert len(list(encode_ego_trajectory_batch(batch))) == 1
    vehicle = evolve(batch, body_frame="vehicle")
    with pytest.raises(ValueError, match=r"expected trajectory sensor body frame None, got 'vehicle'"):
        encode_ego_trajectory_batch(vehicle)
    with pytest.raises(ValueError, match=r"expected trajectory sensor body frame 'gnss', got 'vehicle'"):
        encode_ego_trajectory_batch(vehicle, sensor_body_frame="gnss")
    gnss = evolve(batch, body_frame="gnss")
    assert len(list(encode_ego_trajectory_batch(gnss, sensor_body_frame="gnss"))) == 1


@pytest.mark.parametrize(
    ("mapping_name", "expected_validity"),
    [("imu_protobuf_mapping.yaml", False), ("imu_minimal_protobuf_mapping.yaml", True)],
)
def test_absent_imu_temperature_validity_depends_on_mapping(mapping_name: str, *, expected_validity: bool) -> None:
    """Only a mapping that reads validity preserves an absent temperature's false flag."""
    batch = evolve(
        cast("ImuData", _batch("imu", [1], optional=False)),
        angular_velocity_rad_s=np.array([[1.0, 2.0, 3.0]]),
        angular_velocity_valid=np.ones((1, 3), dtype=bool),
    )
    with BytesIO() as stream:
        writer = Writer(stream)
        writer.start()
        schema_id = writer.register_schema(*protobuf_schema(ImuSample))
        channel_id = writer.register_channel("imu", "protobuf", schema_id)
        (payload,) = encode_imu_batch(batch)
        writer.add_message(channel_id, log_time=100, publish_time=90, data=payload)
        writer.finish()
        stream.seek(0)
        decoder = ProtobufDecoder(_EXAMPLES / mapping_name, data_type=ImuData, time_axes=[_AXIS])
        with McapContainer(stream) as container, closing(container.packets(channel_id=channel_id).scan()) as packets:
            observations = list(decoder.decode(packets))
    decoded = decoder.batch(observations, time_axis=_AXIS)
    np.testing.assert_array_equal(decoded.temperature_c, [0.0])
    np.testing.assert_array_equal(decoded.temperature_valid, [expected_validity])
