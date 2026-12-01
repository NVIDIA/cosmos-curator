# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise composable sensor reads against real in-memory MCAP recordings."""

import io
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from mcap.reader import make_reader
from mcap.writer import CompressionType, IndexType, Writer

from cosmos_curator.sensors.calibration.pose import NCoreEdge
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import Observation, TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sampling.ego_trajectory import EgoTrajectorySampler
from cosmos_curator.sensors.sampling.gps import GpsSampler
from cosmos_curator.sensors.sampling.policy import GpsInterpolationPolicy, NearestTimestampPolicy, NoSamplingPolicy
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.helpers import (
    one_window_spec,
    protobuf_descriptor_set_from_proto,
    protobuf_message_class,
)

_SENSORS = Path(__file__).parents[3] / "cosmos_curator/sensors"
_EPOCH = 1_700_000_000_123_456_789
_AXIS = TimeAxis("sensor_timestamp_ns", "session")
_CLOCKS = {"sensor_timestamp_ns": "session", "host_timestamp_ns": "recorder", "log_time_ns": "recorder"}
_TIME_AXES = tuple(TimeAxis(field, clock) for field, clock in _CLOCKS.items())
_SCHEMAS = {
    "gps": "cosmos_curator.sensors.gps.v1.GpsSample",
    "imu": "cosmos_curator.sensors.imu.v1.ImuSample",
    "egotrajectory": "cosmos_curator.sensors.egotrajectory.v1.EgotrajectorySample",
}


def _recording(
    *,
    indexed: bool,
    times: tuple[int, ...] = (10, 20, 30, 40),
    log_times: tuple[int, ...] | None = None,
    compression: CompressionType = CompressionType.ZSTD,
    chunk_size: int = 256,
    repeat_metadata: bool = True,
) -> tuple[io.BytesIO, dict[str, int]]:
    source = io.BytesIO()
    writer = Writer(
        source,
        compression=compression,
        chunk_size=chunk_size,
        index_types=IndexType.ALL if indexed else IndexType.NONE,
        use_chunking=indexed,
        repeat_channels=indexed and repeat_metadata,
        repeat_schemas=indexed and repeat_metadata,
        use_statistics=indexed,
        use_summary_offsets=indexed,
    )
    writer.start()
    channels = {}
    classes = {}
    for modality, name in _SCHEMAS.items():
        descriptor_set = protobuf_descriptor_set_from_proto(_SENSORS / "schemas" / f"{modality}.proto")
        classes[modality] = protobuf_message_class(descriptor_set, name)
        schema_id = writer.register_schema(name, "protobuf", descriptor_set.SerializeToString())
        # Channel IDs, rather than topic names, must distinguish these streams.
        channels[modality] = writer.register_channel("/measurements", "protobuf", schema_id)
    for sequence, timestamp in enumerate(times):
        for modality in _SCHEMAS:
            message = classes[modality]()
            message.sensor_timestamp_ns = _EPOCH + timestamp
            message.host_timestamp_ns = _EPOCH + 500 + sequence
            if modality == "gps":
                message.latitude_deg = 37.0
                message.longitude_deg = -122.0
                message.altitude_m = timestamp
                message.latitude_valid = message.longitude_valid = message.altitude_valid = True
            elif modality == "imu":
                message.angular_velocity_x_rad_s = timestamp
                message.linear_acceleration_z_m_s2 = 9.81
            else:
                message.position_m.extend((timestamp, 0, 0))
                message.orientation_xyzw.extend((0, 0, 0, 1))
                message.pose_valid = True
            writer.add_message(
                channels[modality],
                _EPOCH + (log_times[sequence] if log_times is not None else 1000 + sequence),
                message.SerializeToString(),
                _EPOCH + 900 + sequence,
            )
    writer.finish()
    source.seek(0)
    assert (make_reader(source).get_summary() is not None) == indexed
    source.seek(0)
    return source, channels


@pytest.fixture(params=[True, False], ids=["indexed-compressed", "unindexed-uncompressed"])
def recording(request: pytest.FixtureRequest) -> Iterator[tuple[io.BytesIO, dict[str, int]]]:
    """Provide equivalent recordings with and without MCAP indexes and compression."""
    source, channels = _recording(indexed=request.param)
    with source:
        yield source, channels


def _sensor(
    container: McapContainer,
    channels: dict[str, int],
    modality: str,
    *,
    extrinsics: NCoreEdge | None = None,
) -> Sensor:
    mapping = _SENSORS / "examples" / f"{modality}_protobuf_mapping.yaml"
    if modality == "gps":
        decoder = ProtobufDecoder(mapping, time_axes=_TIME_AXES, data_type=GpsData)
        sampler = GpsSampler()
    elif modality == "imu":
        decoder = ProtobufDecoder(mapping, time_axes=_TIME_AXES, data_type=ImuData)
        sampler = None
    else:
        decoder = ProtobufDecoder(mapping, time_axes=_TIME_AXES, data_type=EgoTrajectory)
        sampler = EgoTrajectorySampler()
    return Sensor(
        packets=container.packets(channel_id=channels[modality]),
        decoder=decoder,
        time_axis=_AXIS,
        sampler=sampler,
        extrinsics=extrinsics,
    )


@pytest.mark.parametrize("modality", _SCHEMAS)
def test_read_selects_payload_time_and_preserves_fields(
    recording: tuple[io.BytesIO, dict[str, int]], modality: str
) -> None:
    """Each modality retains payload values and its measurement clock."""
    source, channels = recording
    with McapContainer(source) as container:
        sensor = _sensor(container, channels, modality)
        (batch,) = sensor.read(_EPOCH + 20, _EPOCH + 40)
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, [_EPOCH + 20, _EPOCH + 30])
        np.testing.assert_array_equal(batch.align_timestamps_ns, batch.sensor_timestamps_ns)
        np.testing.assert_array_equal(batch.host_timestamps_ns, [_EPOCH + 501, _EPOCH + 502])
        assert (sensor.start_ns, sensor.end_ns) == (_EPOCH + 10, _EPOCH + 40)
        if modality == "gps":
            np.testing.assert_array_equal(batch.altitude_m, [20, 30])
        elif modality == "imu":
            np.testing.assert_array_equal(batch.angular_velocity_rad_s[:, 0], [20, 30])
        else:
            np.testing.assert_array_equal(batch.positions_m[:, 0], [20, 30])
    assert not source.closed


@pytest.mark.parametrize("modality", _SCHEMAS)
@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [(20, 30, [20]), (25, 26, []), (0, 10, []), (40, 41, [40]), (20, 20, []), (0, 50, [10, 20, 30, 40])],
)
def test_half_open_source_intervals(
    recording: tuple[io.BytesIO, dict[str, int]], modality: str, start: int, end: int, expected: list[int]
) -> None:
    """Keep interval endpoints and empty selections consistent across modalities."""
    source, channels = recording
    with McapContainer(source) as container:
        sensor = _sensor(container, channels, modality)
        batches = list(sensor.read(_EPOCH + start, _EPOCH + end))
        if expected:
            assert len(batches) == 1
            np.testing.assert_array_equal(batches[0].sensor_timestamps_ns, [_EPOCH + t for t in expected])
        else:
            assert batches == []


def test_packet_cursors_interleave_without_closing_borrowed_source(
    recording: tuple[io.BytesIO, dict[str, int]],
) -> None:
    """Independent channel scans survive interleaving and another scan closing."""
    source, channels = recording
    container = McapContainer(source)
    first = container.packets(channel_id=channels["gps"]).scan()
    second = container.packets(channel_id=channels["imu"]).scan()
    with closing(first), closing(second):
        for offset in range(2):
            assert next(first).timestamps_ns["log_time_ns"] == _EPOCH + 1000 + offset
            assert next(second).timestamps_ns["log_time_ns"] == _EPOCH + 1000 + offset
        first.close()
        assert next(second).timestamps_ns["log_time_ns"] == _EPOCH + 1002
        container.close()
        with pytest.raises(ValueError, match="container is closed"):
            next(second)
    assert not source.closed


@pytest.mark.parametrize(
    ("policy", "expected_altitude"), [(GpsInterpolationPolicy(), 25), (NearestTimestampPolicy(), 20)]
)
def test_sampling_uses_measurements_outside_reference_window(
    recording: tuple[io.BytesIO, dict[str, int]],
    policy: GpsInterpolationPolicy | NearestTimestampPolicy,
    expected_altitude: int,
) -> None:
    """GPS and pose sampling use source candidates outside the requested interval."""
    source, channels = recording
    with McapContainer(source) as container:
        spec = one_window_spec(_EPOCH + 25, _EPOCH + 26)
        (gps,) = _sensor(container, channels, "gps").sample(spec, policy=policy)
        np.testing.assert_array_equal(gps.align_timestamps_ns, [_EPOCH + 25])
        assert gps.altitude_m[0] == pytest.approx(expected_altitude, abs=1e-6)
        assert gps.position_valid.all()
        (ego,) = _sensor(container, channels, "egotrajectory").sample(spec, policy=NearestTimestampPolicy())
        np.testing.assert_array_equal(ego.sensor_timestamps_ns, [_EPOCH + 20])
        np.testing.assert_array_equal(ego.positions_m, [[20, 0, 0]])


def test_clock_and_unsupported_policy_are_rejected_before_reading() -> None:
    """Invalid clock declarations and policies fail before touching the source."""
    packets = Mock()
    decoder = ProtobufDecoder(_SENSORS / "examples/gps_protobuf_mapping.yaml", time_axes=_TIME_AXES, data_type=GpsData)
    with pytest.raises(ValueError, match="does not declare time axis"):
        Sensor(packets=packets, decoder=decoder, time_axis=TimeAxis("sensor_timestamp_ns", "different_clock"))
    sensor = Sensor(packets=packets, decoder=decoder, time_axis=_AXIS, sampler=GpsSampler())
    with pytest.raises(TypeError, match="does not support sampling policy"):
        list(sensor.sample(one_window_spec(10, 20), policy=NoSamplingPolicy()))
    packets.scan.assert_not_called()


def test_source_reads_retain_backward_jumps_and_interpolation_rejects_them() -> None:
    """Source reads expose ordering defects; interpolation requires ordered support times."""
    source, channels = _recording(indexed=True, times=(30, 10, 20))
    with source, McapContainer(source) as container:
        sensor = _sensor(container, channels, "gps")
        timestamps = np.concatenate(list(sensor.stream_timestamps(batch_size=2)))
        np.testing.assert_array_equal(timestamps, [_EPOCH + 30, _EPOCH + 10, _EPOCH + 20])
        (batch,) = sensor.read(_EPOCH, _EPOCH + 100)
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, timestamps)
        with pytest.raises(ValueError, match=r"source\.align_timestamps_ns"):
            list(sensor.sample(one_window_spec(_EPOCH + 15, _EPOCH + 16), policy=GpsInterpolationPolicy()))


@pytest.mark.parametrize("invalid_schema", [False, True], ids=["payload", "schema"])
def test_invalid_protobuf_is_not_silently_dropped(
    recording: tuple[io.BytesIO, dict[str, int]], *, invalid_schema: bool
) -> None:
    """Malformed schemas and payloads retain an attributable failure cause."""
    source, channels = recording
    with McapContainer(source) as container:
        with closing(container.packets(channel_id=channels["gps"]).scan()) as packets:
            packet = next(packets)
        if invalid_schema:
            packet = replace(packet, metadata=replace(packet.metadata, schema_data=b"\xff"))
        else:
            packet = replace(packet, data=b"\xff")
        decoder = ProtobufDecoder(
            _SENSORS / "examples/gps_protobuf_mapping.yaml", time_axes=_TIME_AXES, data_type=GpsData
        )
        with pytest.raises(ValueError, match="invalid protobuf") as raised:
            list(decoder.decode(iter([packet])))
        assert raised.value.__cause__ is not None


@pytest.mark.parametrize("value", [True, 1.5, 2**63])
def test_read_rejects_invalid_timestamp_bounds(value: object) -> None:
    """Reject lossy or out-of-range interval bounds before starting a scan."""
    packets = Mock()
    decoder = ProtobufDecoder(_SENSORS / "examples/gps_protobuf_mapping.yaml", time_axes=_TIME_AXES, data_type=GpsData)
    sensor = Sensor(packets=packets, decoder=decoder, time_axis=_AXIS)
    with pytest.raises((TypeError, ValueError), match=r"timestamp|int64"):
        list(sensor.read(value, 2**63 - 1))
    packets.scan.assert_not_called()


def test_failed_observation_closes_decoder_before_packet_source() -> None:
    """An invalid decoded observation deterministically releases both iterators."""
    events: list[str] = []

    def packet_iterator() -> Iterator[object]:
        try:
            yield object()
        finally:
            events.append("packets")

    def decoded_iterator(packets: Iterator[object]) -> Iterator[Observation[object]]:
        next(packets)
        try:
            yield Observation(object(), {})
        finally:
            events.append("decoder")

    packets = Mock()
    packets.scan.side_effect = packet_iterator
    decoder = Mock()
    decoder.time_axes = _CLOCKS
    decoder.decode.side_effect = decoded_iterator
    sensor = Sensor(packets=packets, decoder=decoder, time_axis=_AXIS)
    with pytest.raises(ValueError, match="has no 'sensor_timestamp_ns'"):
        list(sensor.read(10, 20))
    assert events == ["decoder", "packets"]


def test_decoder_setup_failure_closes_open_packet_source() -> None:
    """Release an acquired packet iterator if decoder construction fails eagerly."""
    packets = Mock()
    packet_iterator = Mock()
    packets.scan.return_value = packet_iterator
    decoder = Mock()
    decoder.time_axes = _CLOCKS
    decoder.decode.side_effect = ValueError("decoder setup failed")
    sensor = Sensor(packets=packets, decoder=decoder, time_axis=_AXIS)
    with pytest.raises(ValueError, match="decoder setup failed"):
        list(sensor.read(10, 20))
    packet_iterator.close.assert_called_once_with()
