# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise composable sensor reads against real in-memory MCAP recordings."""

import io
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from google.protobuf import descriptor_pb2
from mcap.reader import make_reader
from mcap.writer import CompressionType, IndexType, Writer

from cosmos_curator.sensors.calibration.pose import NCoreEdge
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import (
    IndexedDecoder,
    IndexedPacketProducer,
    Observation,
    PacketProducer,
    TimeAxis,
)
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.sensors.group import SensorGroup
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
_CLOCKS = {"sensor_timestamp_ns": "session", "log_time_ns": "recorder"}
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
    legacy_host_field: bool = False,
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
        if legacy_host_field:
            # Recreate the old wire layout. The fixture parser reads field declarations only.
            descriptor_set.file[0].message_type[0].field.add(
                name="host_timestamp_ns",
                number=2,
                type=descriptor_pb2.FieldDescriptorProto.TYPE_UINT64,
                label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
            )
        classes[modality] = protobuf_message_class(descriptor_set, name)
        schema_id = writer.register_schema(name, "protobuf", descriptor_set.SerializeToString())
        # Channel IDs, rather than topic names, must distinguish these streams.
        channels[modality] = writer.register_channel("/measurements", "protobuf", schema_id)
    for sequence, timestamp in enumerate(times):
        for modality in _SCHEMAS:
            message = classes[modality]()
            message.sensor_timestamp_ns = _EPOCH + timestamp
            if legacy_host_field:
                message.host_timestamp_ns = _EPOCH + 500 + sequence
            if modality == "gps":
                message.latitude_deg = 37.0
                message.longitude_deg = -122.0
                message.altitude_m = timestamp
                message.latitude_valid = message.longitude_valid = message.altitude_valid = True
            elif modality == "imu":
                message.angular_velocity_x_rad_s = timestamp
                message.linear_acceleration_z_m_s2 = 9.81
                message.sequence_counter = sequence
            else:
                message.position_m.extend((timestamp, 0, 0))
                message.orientation_xyzw.extend((0, 0, 0, 1))
                message.pose_valid = True
                message.sequence_counter = sequence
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
        assert not hasattr(batch, "host_timestamps_ns")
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
        with pytest.raises(ValueError, match=r"source\.sensor_timestamps_ns"):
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


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2, 3, 8])
def test_iter_batches_preserves_measurements_and_tail(batch_size: int, *, indexed: bool) -> None:
    """Sequential batch sizes preserve source rows and all decoded point fields."""
    source, channels = _recording(indexed=indexed)
    with source, McapContainer(source) as container:
        sensor = _sensor(container, channels, "gps")
        batches = list(sensor.iter_batches(batch_size=batch_size))
        assert [len(batch.align_timestamps_ns) for batch in batches] == [
            min(batch_size, 4 - start) for start in range(0, 4, batch_size)
        ]
        np.testing.assert_array_equal(
            np.concatenate([batch.sensor_timestamps_ns for batch in batches]), _EPOCH + np.array([10, 20, 30, 40])
        )
        np.testing.assert_array_equal(np.concatenate([batch.altitude_m for batch in batches]), [10, 20, 30, 40])
        assert all(row.clock == _AXIS.clock for row in batches)


@pytest.mark.parametrize("fail_batch", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
def test_iter_batches_yields_before_eof_and_closes_active_iterators(*, fail_batch: bool, indexed: bool) -> None:
    """A streaming consumer needs neither EOF nor garbage collection for cleanup."""
    events: list[str] = []
    consumed: list[int] = []

    def packets() -> Iterator[int]:
        try:
            for value in range(10):
                consumed.append(value)
                yield value
        finally:
            events.append("packets")

    def decode(source: Iterator[int]) -> Iterator[Observation[int]]:
        try:
            for value in source:
                yield Observation(value, {"sensor_timestamp_ns": value})
        finally:
            events.append("decoder")

    producer = Mock()
    producer.scan = Mock(side_effect=packets)
    if indexed:
        producer.index = SimpleNamespace(time_axes=_CLOCKS, timestamps_ns=lambda _: np.arange(10, dtype=np.int64))
        producer.read = Mock(side_effect=lambda _: packets())
    decoder = Mock()
    decoder.time_axes = _CLOCKS
    decoder.decode.side_effect = decode
    decoder.batch.side_effect = lambda observations, **_: np.array([item.value for item in observations])
    if fail_batch:
        decoder.batch.side_effect = ValueError("cannot build batch")
    sensor = Sensor(packets=producer, decoder=decoder, time_axis=_AXIS)
    with closing(sensor.iter_batches(batch_size=2)) as batches:
        if fail_batch:
            with pytest.raises(ValueError, match="cannot build batch"):
                next(batches)
        else:
            np.testing.assert_array_equal(next(batches), [0, 1])
            assert events == []
        assert consumed == [0, 1]
    assert consumed == [0, 1]
    assert events == ["decoder", "packets"]
    if indexed:
        producer.scan.assert_not_called()
        producer.read.assert_called_once()


def test_indexed_decoder_rejects_scan_only_packets() -> None:
    """Binding an indexed decoder requires a stream index before any packet reads."""
    packets = Mock(spec=PacketProducer)
    with pytest.raises(TypeError, match="indexed decoding requires a stream index"):
        Sensor(packets=packets, decoder=Mock(spec=IndexedDecoder), time_axis=_AXIS)
    packets.scan.assert_not_called()


def test_iter_batches_supports_indexed_decoders_incrementally() -> None:
    """Lazy decoders select bounded index positions instead of scanning source media."""
    reads: list[list[int]] = []

    class Producer:
        index = SimpleNamespace(time_axes=_CLOCKS, timestamps_ns=lambda _: np.arange(5, dtype=np.int64))

        def scan(self) -> Iterator[object]:
            msg = "unexpected scan"
            raise AssertionError(msg)

        def read(self, positions: np.ndarray) -> Iterator[object]:
            reads.append(positions.tolist())
            return iter(())

    class Decoder:
        time_axes = _CLOCKS

        def decode_indexed(self, _packets: object, **kwargs: object) -> object:
            return kwargs["positions"]

    sensor = Sensor(packets=Producer(), decoder=Decoder(), time_axis=_AXIS)
    with closing(sensor.iter_batches(batch_size=2)) as batches:
        np.testing.assert_array_equal(next(batches), [0, 1])
        assert reads == [[0, 1]]
        assert [batch.tolist() for batch in batches] == [[2, 3], [4]]
    assert reads == [[0, 1], [2, 3], [4]]


@pytest.mark.parametrize("value", [True, 1.5, 0, -1])
def test_iter_batches_validates_size_before_io(value: object) -> None:
    """Invalid buffering settings cannot start a source scan."""
    producer, decoder = Mock(), Mock()
    decoder.time_axes = _CLOCKS
    sensor = Sensor(packets=producer, decoder=decoder, time_axis=_AXIS)
    with pytest.raises((TypeError, ValueError), match="batch_size"):
        list(sensor.iter_batches(batch_size=value))  # type: ignore[arg-type]
    producer.scan.assert_not_called()


def test_iter_batches_keeps_backward_timestamp_jumps() -> None:
    """Batch boundaries must not conceal source ordering defects."""
    source, channels = _recording(indexed=False, times=(30, 10, 20))
    with source, McapContainer(source) as container:
        batches = list(_sensor(container, channels, "gps").iter_batches(batch_size=2))
        np.testing.assert_array_equal(
            np.concatenate([batch.sensor_timestamps_ns for batch in batches]), _EPOCH + np.array([30, 10, 20])
        )


def test_group_attributes_gps_interpolation_failure_for_msl_mapping() -> None:
    """A configured GPS sensor ID identifies a batch incompatible with interpolation."""
    mapping = "altitude_reference: mean_sea_level\n" + (_SENSORS / "examples/gps_protobuf_mapping.yaml").read_text()
    decoder = ProtobufDecoder(mapping, data_type=GpsData, time_axes=_TIME_AXES)
    source, channels = _recording(indexed=False)
    with source, McapContainer(source) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["gps"]),
            decoder=decoder,
            time_axis=_AXIS,
            sampler=GpsSampler(),
        )
        group = SensorGroup({"roof_gps": sensor})
        spec = one_window_spec(_EPOCH + 25, _EPOCH + 26)
        with pytest.raises(AlignmentError) as caught:
            next(group.sample(spec, policies={"roof_gps": GpsInterpolationPolicy()}))
    assert caught.value.reason is AlignmentFailureReason.GPS_INCOMPATIBLE_ALTITUDE_REFERENCE
    assert caught.value.sensor_id == "roof_gps"
    np.testing.assert_array_equal(caught.value.align_timestamps_ns, [_EPOCH + 25])


def test_index_exposes_the_producer_index_or_none(recording: tuple[io.BytesIO, dict[str, int]]) -> None:
    """An indexed producer's index is reachable from the sensor; a scan-only producer has none."""
    source, channels = recording
    with McapContainer(source) as container:
        packets = container.packets(channel_id=channels["gps"])
        sensor = _sensor(container, channels, "gps")
        if isinstance(packets, IndexedPacketProducer):
            assert sensor.index is not None
            assert sensor.index.time_axes == packets.index.time_axes
        else:
            assert sensor.index is None
