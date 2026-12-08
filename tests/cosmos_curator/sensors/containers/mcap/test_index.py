# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measurement-time MCAP indexes select payloads without rescanning recordings."""

import io
import weakref
from contextlib import closing
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from mcap.stream_reader import CRCValidationError, get_chunk_data_stream
from mcap.writer import CompressionType, Writer

from cosmos_curator.sensors.containers.mcap import container as mcap
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.index import McapIndex, McapMessageLocation, McapStreamIndex
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index
from cosmos_curator.sensors.contracts import Observation, StreamMetadata, TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.packets import PacketDecoder
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sampling.policy import GpsInterpolationPolicy, NearestTimestampPolicy
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.helpers import identity_mounting, one_window_spec
from tests.cosmos_curator.sensors.test_sensor import _AXIS, _EPOCH, _SENSORS, _TIME_AXES, _recording, _sensor


class _CountingSource(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.reads: list[tuple[int, int]] = []

    def read(self, size: int = -1) -> bytes:
        self.reads.append((self.tell(), size))
        return super().read(size)


def _build(source: io.BytesIO, channels: dict[str, int]) -> McapIndex:
    return build_mcap_index(
        source,
        decoders={
            channels["gps"]: ProtobufDecoder(
                _SENSORS / "examples/gps_protobuf_mapping.yaml", time_axes=_TIME_AXES, data_type=GpsData
            ),
            channels["imu"]: ProtobufDecoder(
                _SENSORS / "examples/imu_protobuf_mapping.yaml", time_axes=_TIME_AXES, data_type=ImuData
            ),
            channels["egotrajectory"]: ProtobufDecoder(
                _SENSORS / "examples/egotrajectory_protobuf_mapping.yaml", time_axes=_TIME_AXES, data_type=EgoTrajectory
            ),
        },
    )


@pytest.mark.parametrize("indexed", [False, True])
def test_expose_recording_profile_and_channel_metadata(*, indexed: bool) -> None:
    """Read file and channel headers from a borrowed MCAP with or without an index."""
    with io.BytesIO() as source:
        writer = Writer(source)
        writer.start(profile="example")
        channel = writer.register_channel("sensor", "raw", 0, {"unit": "example"})
        writer.add_message(channel, log_time=111, publish_time=222, data=b"packet")
        writer.finish()
        index = build_mcap_index(source, decoders={}) if indexed else None
        with McapContainer(source, index=index) as container:
            producer = container.packets(channel_id=channel)
            (packet,) = producer.scan()
            assert packet.data == b"packet"
            assert container.profile == "example"
            metadata = container.channel_metadata(channel)
            assert metadata == {"unit": "example"}
            with pytest.raises(TypeError):
                metadata["unit"] = "changed"  # type: ignore[index]
            assert list(producer.scan()) == [packet]
        assert not source.closed


@pytest.mark.parametrize("repeat_channels", [False, True])
def test_channel_metadata_recovers_definition_missing_from_index(*, repeat_channels: bool) -> None:
    """A channel ID selects its metadata even when another channel shares the topic."""
    with io.BytesIO() as source:
        writer = Writer(source, use_chunking=False, repeat_channels=repeat_channels, use_statistics=False)
        writer.start()
        first = writer.register_channel("/imu", "raw", 0, {"unit": "first"})
        second = writer.register_channel("/imu", "raw", 0, {"unit": "second"})
        writer.add_message(first, log_time=10, publish_time=10, data=b"first")
        writer.add_message(second, log_time=20, publish_time=20, data=b"second")
        writer.finish()
        axis = TimeAxis("log_time_ns", "recorder")
        index = build_mcap_index(source, decoders={second: PacketDecoder(time_axes=[axis])})
        partial = replace(index, channels={first: index.channels[first]})
        with McapContainer(source, index=partial) as container:
            with patch.object(source, "read", side_effect=AssertionError("unexpected metadata read")):
                assert container.channel_metadata(first) == {"unit": "first"}
            metadata = container.channel_metadata(second)
            assert metadata == {"unit": "second"}
            with pytest.raises(TypeError):
                metadata["unit"] = "changed"  # type: ignore[index]
            with patch.object(source, "read", side_effect=AssertionError("unexpected metadata reread")):
                assert container.channel_metadata(second) == metadata
            (packet,) = container.packets(channel_id=second).scan()
            assert packet.data == b"second"
        assert not source.closed


@pytest.mark.parametrize("packet_batches", [False, True])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("chunk_size", [512, 1024 * 1024])
def test_incremental_batches_load_each_chunk_once(batch_size: int, chunk_size: int, *, packet_batches: bool) -> None:
    """Sequential output batches share their indexed reader and decompressed chunk."""
    source, channels = _recording(indexed=True, times=tuple(range(10)), chunk_size=chunk_size)
    with source:
        index = _build(source, channels)
        with McapContainer(source, index=index) as container:
            packets = container.packets(channel_id=channels["imu"])
            if packet_batches:
                axis = TimeAxis("log_time_ns", "recorder")
                sensor = Sensor(packets=packets, decoder=PacketDecoder(time_axes=[axis]), time_axis=axis)
            else:
                sensor = _sensor(container, channels, "imu")
            with (
                patch.object(type(packets), "scan", side_effect=AssertionError("unexpected scan")),
                patch.object(container, "_read_indexed_chunk", wraps=container._read_indexed_chunk) as load_chunk,
            ):
                batches = list(sensor.iter_batches(batch_size))
            assert [len(batch.data) if packet_batches else len(batch.sensor_timestamps_ns) for batch in batches] == [
                min(batch_size, 10 - start) for start in range(0, 10, batch_size)
            ]
            times = np.concatenate(
                [batch.log_time_ns if packet_batches else batch.sensor_timestamps_ns for batch in batches]
            )
            np.testing.assert_array_equal(times, _EPOCH + np.arange(10) + (1000 if packet_batches else 0))
            locations = index.stream_indexes[channels["imu"]].locations
            assert load_chunk.call_count == len({location.record_offset for location in locations})


def test_stream_index_snapshots_caller_locations() -> None:
    """Reusing a caller's list cannot change indexed message identities or locations."""
    first = McapMessageLocation(8)
    locations = [first]
    stream = McapStreamIndex(
        metadata=StreamMetadata(1, "gps", "protobuf"),
        locations=locations,
        time_axes={_AXIS.field: _AXIS.clock},
        timelines={_AXIS.field: np.array([_EPOCH + 10], dtype=np.int64)},
    )
    np.testing.assert_array_equal(stream.observation_ids, [0])

    locations[0] = McapMessageLocation(100)
    locations.append(McapMessageLocation(200))

    assert tuple(stream.locations) == (first,)
    np.testing.assert_array_equal(stream.observation_ids, [0])
    np.testing.assert_array_equal(stream.timestamps_ns(_AXIS), [_EPOCH + 10])


@pytest.fixture(
    params=[CompressionType.ZSTD, CompressionType.LZ4, CompressionType.NONE, None],
    ids=["chunked-zstd", "chunked-lz4", "chunked-uncompressed", "unchunked"],
)
def indexed_recording(request: pytest.FixtureRequest) -> tuple[bytes, dict[str, int], McapIndex]:
    """Index channels sharing one topic, whose recorder times differ from measurement times."""
    source, channels = _recording(indexed=request.param is not None, compression=request.param or CompressionType.NONE)
    with source:
        index = _build(source, channels)
        assert not source.closed
        return source.getvalue(), channels, index


@pytest.mark.parametrize("modality", ["gps", "imu", "egotrajectory"])
def test_indexed_bounds_reads_and_brackets(
    indexed_recording: tuple[bytes, dict[str, int], McapIndex], modality: str
) -> None:
    """Use the shared Sensor and existing decoders, reading only the selected message records or chunks."""
    data, channels, index = indexed_recording
    mounting = identity_mounting(modality)
    with _CountingSource(data) as source, McapContainer(source, index=index) as container:
        sensor = _sensor(container, channels, modality, extrinsics=mounting)
        assert (sensor.start_ns, sensor.end_ns) == (_EPOCH + 10, _EPOCH + 40)
        np.testing.assert_array_equal(
            np.concatenate(list(sensor.stream_timestamps(batch_size=3))), _EPOCH + np.array([10, 20, 30, 40])
        )
        assert not source.reads
        with patch.object(
            type(container.packets(channel_id=channels[modality])), "scan", side_effect=AssertionError("scan")
        ):
            (batch,) = sensor.read(_EPOCH + 20, _EPOCH + 31)
        assert batch.extrinsics is mounting
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, _EPOCH + np.array([20, 30]))
        assert batch.clock == "session"
        assert not hasattr(batch, "host_timestamps_ns")
        locations = index.stream_indexes[channels[modality]].locations[1:3]
        allowed = []
        for location in locations:
            offset = location.record_offset
            size = int.from_bytes(data[offset + 1 : offset + 9], "little")
            allowed.append((offset, offset + 9 + size))
        assert source.reads
        assert all(
            any(start <= offset and offset + size <= end for start, end in allowed) for offset, size in source.reads
        )


@pytest.mark.parametrize(
    ("modality", "policy"),
    [
        ("gps", NearestTimestampPolicy()),
        ("gps", GpsInterpolationPolicy()),
        ("egotrajectory", NearestTimestampPolicy()),
    ],
)
def test_indexed_sampling_matches_full_scan(
    indexed_recording: tuple[bytes, dict[str, int], McapIndex], modality: str, policy: object
) -> None:
    """Sampling fetches supporting observations outside the tiny reference interval."""
    data, channels, index = indexed_recording
    mounting = identity_mounting(modality)
    spec = one_window_spec(_EPOCH + 25, _EPOCH + 26)
    with io.BytesIO(data) as baseline, McapContainer(baseline) as scanned:
        (expected,) = _sensor(scanned, channels, modality, extrinsics=mounting).sample(spec, policy=policy)
    with _CountingSource(data) as source, McapContainer(source, index=index) as container:
        (observed,) = _sensor(container, channels, modality, extrinsics=mounting).sample(spec, policy=policy)
        assert observed.extrinsics is expected.extrinsics is mounting
        np.testing.assert_array_equal(observed.align_timestamps_ns, expected.align_timestamps_ns)
        np.testing.assert_array_equal(observed.sensor_timestamps_ns, expected.sensor_timestamps_ns)
        value_field = "altitude_m" if modality == "gps" else "positions_m"
        np.testing.assert_array_equal(getattr(observed, value_field), getattr(expected, value_field))
        assert sum(size for _, size in source.reads) < len(data)


def test_index_retains_measurement_order_and_rejects_unsorted_sampling() -> None:
    """Index lookup must not hide source timestamp defects or replace them with log times."""
    source, channels = _recording(indexed=True, times=(30, 10, 20))
    with source:
        index = _build(source, channels)
        with McapContainer(source, index=index) as container:
            sensor = _sensor(container, channels, "gps")
            np.testing.assert_array_equal(
                np.concatenate(list(sensor.stream_timestamps())), _EPOCH + np.array([30, 10, 20])
            )
            (batch,) = sensor.read(_EPOCH + 15, _EPOCH + 35)
            np.testing.assert_array_equal(batch.sensor_timestamps_ns, _EPOCH + np.array([30, 20]))
            with pytest.raises(ValueError, match=r"source\.sensor_timestamps_ns"):
                list(sensor.sample(one_window_spec(_EPOCH + 15, _EPOCH + 16), policy=GpsInterpolationPolicy()))


def test_index_clock_must_match_decoder(indexed_recording: tuple[bytes, dict[str, int], McapIndex]) -> None:
    """Reject conflicting declarations before reading indexed payloads."""
    data, channels, index = indexed_recording
    decoder = ProtobufDecoder(
        _SENSORS / "examples/gps_protobuf_mapping.yaml", time_axes=[TimeAxis(_AXIS.field, "other")], data_type=GpsData
    )
    with _CountingSource(data) as source, McapContainer(source, index=index) as container:
        with pytest.raises(ValueError, match="time axis"):
            Sensor(packets=container.packets(channel_id=channels["gps"]), decoder=decoder, time_axis=_AXIS)
        assert not source.reads


def test_index_source_size_must_match(indexed_recording: tuple[bytes, dict[str, int], McapIndex]) -> None:
    """Reject an index for a differently sized recording before any payload access."""
    data, _, index = indexed_recording
    with _CountingSource(data + b"x") as source, pytest.raises(ValueError, match="source size"):
        McapContainer(source, index=index)
    assert not source.reads


def test_bad_index_location_fails_before_payload_read(
    indexed_recording: tuple[bytes, dict[str, int], McapIndex],
) -> None:
    """Validate file offsets supplied by an index before seeking or allocating a record."""
    data, channels, index = indexed_recording
    stream = index.stream_indexes[channels["gps"]]
    locations = (replace(stream.locations[0], record_offset=len(data) + 1), *stream.locations[1:])
    bad_stream = replace(stream, locations=locations)
    with _CountingSource(data) as source, pytest.raises(ValueError, match="location"):
        replace(index, stream_indexes={**index.stream_indexes, channels["gps"]: bad_stream})
    assert not source.reads


def test_selected_messages_share_one_chunk_read_and_decompression() -> None:
    """Selecting several messages from one chunk loads and decompresses that chunk once."""
    source, channels = _recording(indexed=True, chunk_size=1024 * 1024)
    with source:
        index = _build(source, channels)
        data = source.getvalue()
    with _CountingSource(data) as counted, McapContainer(counted, index=index) as container:
        with patch(
            "cosmos_curator.sensors.containers.mcap.container.get_chunk_data_stream", wraps=get_chunk_data_stream
        ) as decompress:
            (batch,) = _sensor(container, channels, "gps").read(_EPOCH + 15, _EPOCH + 35)
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, _EPOCH + np.array([20, 30]))
        assert decompress.call_count == 1
        assert len(counted.reads) == 2  # One record header and its bounded body, without a backward seek.


def test_indexed_read_validates_selected_chunk_crc() -> None:
    """Chunk validation remains active when bypassing MCAP's log-time lookup."""
    source, channels = _recording(indexed=True)
    with source:
        index = _build(source, channels)
        data = bytearray(source.getvalue())
    location = index.stream_indexes[channels["gps"]].locations[1]
    crc_offset = location.record_offset + 9 + 3 * 8
    crc = int.from_bytes(data[crc_offset : crc_offset + 4], "little")
    data[crc_offset : crc_offset + 4] = (crc ^ 2).to_bytes(4, "little")
    with (
        io.BytesIO(data) as corrupted,
        McapContainer(corrupted, index=index) as container,
        pytest.raises(CRCValidationError),
    ):
        list(_sensor(container, channels, "gps").read(_EPOCH + 20, _EPOCH + 21))


def test_indexed_read_rejects_timestamp_mismatch(indexed_recording: tuple[bytes, dict[str, int], McapIndex]) -> None:
    """An index with incorrect timestamps cannot silently return a different measurement."""
    data, channels, index = indexed_recording
    stream = index.stream_indexes[channels["gps"]]
    wrong_times = np.array(stream.timelines[_AXIS.field], copy=True) + 1
    wrong_stream = replace(stream, timelines={**stream.timelines, _AXIS.field: wrong_times})
    wrong_index = replace(index, stream_indexes={**index.stream_indexes, channels["gps"]: wrong_stream})
    with (
        io.BytesIO(data) as source,
        McapContainer(source, index=wrong_index) as container,
        pytest.raises(ValueError, match="timestamps do not match"),
    ):
        list(_sensor(container, channels, "gps").read(_EPOCH + 21, _EPOCH + 22))


def test_close_stops_cached_chunk_reads_without_draining() -> None:
    """Closing a container also stops messages already available in a decompressed chunk."""
    source, channels = _recording(indexed=True, chunk_size=1024 * 1024)
    with source:
        index = _build(source, channels)
        data = source.getvalue()
    with _CountingSource(data) as counted, McapContainer(counted, index=index) as container:
        packets = container.packets(channel_id=channels["gps"])
        with closing(packets.read(np.array([0, 1, 2], dtype=np.int64))) as messages:
            next(messages)
            reads = list(counted.reads)
            container.close()
            with pytest.raises(ValueError, match="container is closed"):
                next(messages)
        assert counted.reads == reads
        assert not counted.closed


@pytest.mark.parametrize("count", [0, 2])
def test_builder_rejects_unsupported_observation_cardinality(count: int) -> None:
    """Dropping or aggregating measurements requires a richer index identity contract."""
    source, channels = _recording(indexed=True)
    decoder = Mock()
    decoder.time_axes = {_AXIS.field: _AXIS.clock}
    decoder.decode.side_effect = lambda _packets: iter([Observation(None, {_AXIS.field: _EPOCH})] * count)
    with source, pytest.raises(ValueError, match="exactly one observation"):
        build_mcap_index(source, decoders={channels["gps"]: decoder})


def test_unindexed_channels_remain_available(indexed_recording: tuple[bytes, dict[str, int], McapIndex]) -> None:
    """A partial index retains metadata and scan access for the other channels."""
    data, channels, index = indexed_recording
    partial = replace(index, stream_indexes={channels["gps"]: index.stream_indexes[channels["gps"]]})
    with io.BytesIO(data) as source, McapContainer(source, index=partial) as container:
        (imu,) = _sensor(container, channels, "imu").read(_EPOCH + 20, _EPOCH + 21)
        np.testing.assert_array_equal(imu.sensor_timestamps_ns, [_EPOCH + 20])


def test_chunk_buffer_is_released_before_loading_the_next() -> None:
    """Cross-chunk reads retain no previous decompressed chunk while allocating the next."""
    source, channels = _recording(indexed=True)
    with source:
        index = _build(source, channels)
        previous: list[weakref.ReferenceType[io.BytesIO]] = []
        load_chunk = mcap._chunk_source

        def checked_chunk(chunk: object) -> io.BytesIO:
            assert all(reference() is None or reference().closed for reference in previous)
            result = load_chunk(chunk)
            previous.append(weakref.ref(result))
            return result

        with (
            McapContainer(source, index=index) as container,
            patch.object(mcap, "_chunk_source", side_effect=checked_chunk),
        ):
            list(_sensor(container, channels, "gps").read(_EPOCH + 10, _EPOCH + 41))
        assert len(previous) > 1
        assert all(reference() is None or reference().closed for reference in previous)


def test_index_builds_without_summary_channel_definitions() -> None:
    """A statistics-only summary still permits discovering schemas in the data section."""
    source, channels = _recording(indexed=True, repeat_metadata=False)
    with source:
        index = _build(source, channels)
        with McapContainer(source, index=index) as container:
            (gps,) = _sensor(container, channels, "gps").read(_EPOCH + 20, _EPOCH + 21)
            np.testing.assert_array_equal(gps.sensor_timestamps_ns, [_EPOCH + 20])
