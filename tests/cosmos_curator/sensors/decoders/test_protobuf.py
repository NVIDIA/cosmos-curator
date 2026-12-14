# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embedded schemas and YAML mappings drive typed protobuf decoding."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from google.protobuf import descriptor_pb2

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from tests.cosmos_curator.sensors.helpers import protobuf_message_class
from tests.cosmos_curator.sensors.test_sensor import _AXIS, _EPOCH, _SENSORS, _TIME_AXES, _recording


@pytest.mark.parametrize(("name", "data_type"), [("gps", GpsData), ("imu", ImuData), ("egotrajectory", EgoTrajectory)])
def test_empty_batches_keep_optional_fields(name: str, data_type: type) -> None:
    """Mapped optional arrays remain present with their typed empty shapes."""
    decoder = ProtobufDecoder(
        _SENSORS / f"examples/{name}_protobuf_mapping.yaml", data_type=data_type, time_axes=_TIME_AXES
    )
    batch = decoder.batch([], time_axis=_AXIS)
    assert isinstance(batch, data_type)
    assert batch.sensor_timestamps_ns.shape == (0,)
    assert batch.align_timestamps_ns.shape == (0,)
    assert batch.clock == _AXIS.clock
    assert not hasattr(batch, "host_timestamps_ns")
    if name == "imu":
        assert batch.angular_velocity_rad_s.shape == (0, 3)
        assert batch.angular_velocity_valid.shape == (0, 3)
    elif name == "egotrajectory":
        assert batch.positions_m.shape == (0, 3)
        assert batch.orientations_xyzw.shape == (0, 4)


@pytest.mark.parametrize(("name", "data_type"), [("gps", GpsData), ("imu", ImuData), ("egotrajectory", EgoTrajectory)])
@pytest.mark.parametrize("legacy_host_field", [False, True])
def test_measurement_batches_reject_recorder_alignment(name: str, data_type: type, *, legacy_host_field: bool) -> None:
    """Read both schema generations and keep recorder times separate from the batch clock."""
    decoder = ProtobufDecoder(
        _SENSORS / f"examples/{name}_protobuf_mapping.yaml", data_type=data_type, time_axes=_TIME_AXES
    )
    source, channels = _recording(indexed=False, legacy_host_field=legacy_host_field)
    with (
        source,
        McapContainer(source) as container,
        closing(container.packets(channel_id=channels[name]).scan()) as packets,
    ):
        observations = list(decoder.decode(packets))
    batch = decoder.batch(observations, time_axis=_AXIS)
    assert batch.clock == _AXIS.clock
    np.testing.assert_array_equal(batch.align_timestamps_ns, batch.sensor_timestamps_ns)
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, _EPOCH + np.array([10, 20, 30, 40]))
    assert not hasattr(observations[0].value, "host_timestamp_ns")
    assert "host_timestamp_ns" not in observations[0].timestamps_ns
    assert observations[0].timestamps_ns["log_time_ns"] == _EPOCH + 1000
    assert observations[0].timestamps_ns["publish_time_ns"] == _EPOCH + 900
    assert not hasattr(batch, "host_timestamps_ns")
    with pytest.raises(ValueError, match="share one clock"):
        decoder.batch(observations, time_axis=TimeAxis("log_time_ns", "recorder"))


def test_log_time_selection_does_not_replace_measurement_fields() -> None:
    """Selecting log_time in the same clock leaves decoded measurement fields unchanged."""
    axes = [_AXIS, TimeAxis("log_time_ns", _AXIS.clock)]
    decoder = ProtobufDecoder(_SENSORS / "examples/gps_protobuf_mapping.yaml", data_type=GpsData, time_axes=axes)
    source, channels = _recording(indexed=False)
    with (
        source,
        McapContainer(source) as container,
        closing(container.packets(channel_id=channels["gps"]).scan()) as packets,
    ):
        observations = list(decoder.decode(packets))
    batch = decoder.batch(observations, time_axis=axes[1])
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, [row.value.sensor_timestamp_ns for row in observations])
    np.testing.assert_array_equal(batch.align_timestamps_ns, batch.sensor_timestamps_ns)
    observations = [
        replace(row, timestamps_ns={**row.timestamps_ns, "log_time_ns": row.value.sensor_timestamp_ns})
        for row in observations
    ]
    batch = decoder.batch(observations, time_axis=axes[1])
    np.testing.assert_array_equal(batch.align_timestamps_ns, batch.sensor_timestamps_ns)
    assert batch.clock == _AXIS.clock


@pytest.mark.parametrize("source_field", ["does_not_exist", "latitude_valid"])
def test_mapping_is_validated_against_embedded_descriptor(source_field: str) -> None:
    """Reject missing fields and boolean sources for numeric measurement values."""
    mapping = yaml.safe_load((_SENSORS / "examples/gps_protobuf_mapping.yaml").read_text())
    mapping["fields"]["latitude_deg"]["from"] = source_field
    decoder = ProtobufDecoder(mapping, data_type=GpsData, time_axes=_TIME_AXES)
    source, channels = _recording(indexed=True)
    with (
        source,
        McapContainer(source) as container,
        closing(container.packets(channel_id=channels["gps"]).scan()) as packets,
        pytest.raises(ValueError, match=r"fields\.latitude_deg"),
    ):
        list(decoder.decode(packets))


def test_channel_specific_schema_is_not_reused_for_another_channel() -> None:
    """Equal protobuf names can carry different field layouts on different streams."""
    source, channels = _recording(indexed=True)
    with (
        source,
        McapContainer(source) as container,
        closing(container.packets(channel_id=channels["gps"]).scan()) as packets,
    ):
        packet = next(packets)
    schema = descriptor_pb2.FileDescriptorSet.FromString(packet.metadata.schema_data)
    for file in schema.file:
        for message in file.message_type:
            for field in message.field:
                if field.name == "latitude_deg":
                    field.number += 1000
    message_type = protobuf_message_class(schema, packet.metadata.schema_name)
    message = message_type.FromString(packet.data)
    message.latitude_deg = 45.0
    alternate = replace(
        packet,
        data=message.SerializeToString(),
        metadata=replace(packet.metadata, stream_id=99, schema_data=schema.SerializeToString()),
    )
    decoder = ProtobufDecoder(_SENSORS / "examples/gps_protobuf_mapping.yaml", data_type=GpsData, time_axes=_TIME_AXES)
    observations = list(decoder.decode(iter([packet, alternate, packet])))
    np.testing.assert_array_equal([observation.value.latitude_deg for observation in observations], [37.0, 45.0, 37.0])


@pytest.mark.parametrize(
    "axes",
    [
        ["sensor_timestamp_ns"],
        [_AXIS, _AXIS],
        [_AXIS, TimeAxis(_AXIS.field, "other_clock")],
    ],
)
def test_invalid_axis_declarations_are_rejected(axes: list[TimeAxis]) -> None:
    """Reject untyped declarations and ambiguous clocks before decoding any messages."""
    with pytest.raises((TypeError, ValueError), match=r"TimeAxis|duplicate time axis"):
        ProtobufDecoder(_SENSORS / "examples/gps_protobuf_mapping.yaml", data_type=GpsData, time_axes=axes)


def test_gps_mapping_declares_batch_altitude_reference(tmp_path: Path) -> None:
    """A YAML setting labels GPS heights without changing the values."""
    mapping = _SENSORS / "examples/gps_protobuf_mapping.yaml"
    configured_mapping = tmp_path / "gps_msl.yaml"
    configured_mapping.write_text("altitude_reference: mean_sea_level\n" + mapping.read_text())
    source, channels = _recording(indexed=False)
    with source, McapContainer(source) as container:
        for path, reference in ((mapping, "wgs84_ellipsoidal"), (configured_mapping, "mean_sea_level")):
            decoder = ProtobufDecoder(path, data_type=GpsData, time_axes=_TIME_AXES)
            with closing(container.packets(channel_id=channels["gps"]).scan()) as packets:
                batch = decoder.batch(list(decoder.decode(packets)), time_axis=_AXIS)
            assert batch.altitude_reference == reference
            assert decoder.batch([], time_axis=_AXIS).altitude_reference == reference
            np.testing.assert_array_equal(batch.altitude_m, [10, 20, 30, 40])


def test_gps_mapping_rejects_invalid_altitude_reference_value() -> None:
    """Fail when binding a decoder with an unsupported reference."""
    mapping = yaml.safe_load((_SENSORS / "examples/gps_protobuf_mapping.yaml").read_text())
    mapping["altitude_reference"] = "unknown"
    with pytest.raises(ValueError, match="altitude_reference must be wgs84_ellipsoidal or mean_sea_level"):
        ProtobufDecoder(mapping, data_type=GpsData, time_axes=_TIME_AXES)


def test_gps_mapping_rejects_misspelled_altitude_reference_key() -> None:
    """An unrecognized key cannot silently select the default altitude reference."""
    mapping_spec = yaml.safe_load((_SENSORS / "examples/gps_protobuf_mapping.yaml").read_text())
    mapping_spec["altitude_refernece"] = "mean_sea_level"
    with pytest.raises(ValueError, match="unknown top-level GPS mapping keys: altitude_refernece"):
        ProtobufDecoder(mapping_spec, data_type=GpsData, time_axes=_TIME_AXES)
