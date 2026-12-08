# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packet and mapped measurement streams preserve independent source views."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pytest

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import Packet, StreamMetadata, TimeAxis
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.decoders.packets import PacketDecoder
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.containers.mcap.test_index import _build
from tests.cosmos_curator.sensors.helpers import identity_mounting
from tests.cosmos_curator.sensors.test_sensor import _AXIS, _EPOCH, _SENSORS, _TIME_AXES, _recording


@dataclass
class Packets:
    """Independent cursors over caller-owned packet bytes."""

    data: list[bytes]

    def scan(self) -> Iterator[Packet]:
        """Use duplicate/reset recorder readings deliberately."""
        for i, value in enumerate(self.data):
            yield Packet(value, StreamMetadata(1, "/packets", "bytes"), {"log_time_ns": [10, 10, 5, 20][i]}, i)


def test_packet_bytes_times_and_ownership() -> None:
    """Packet batches need no invented measurement fields or ordered recorder clock."""
    values = [b"a", b"bb", b"ccc"]
    axis = TimeAxis("log_time_ns", "recorder")
    sensor = Sensor(packets=Packets(values), decoder=PacketDecoder(time_axes=[axis]), time_axis=axis)
    batches = list(sensor.iter_batches(2))
    assert [len(batch) for batch in batches] == [2, 1]
    assert all(a is b for a, b in zip([v for batch in batches for v in batch.data], values, strict=True))
    np.testing.assert_array_equal(np.concatenate([batch.log_time_ns for batch in batches]), [10, 10, 5])
    assert all(batch.clock == "recorder" and not batch.log_time_ns.flags.writeable for batch in batches)
    assert not hasattr(batches[0], "sensor_timestamps_ns")
    with pytest.raises(ValueError, match="Packet batches do not support clock mapping"):
        Sensor(
            packets=Packets(values),
            decoder=PacketDecoder(time_axes=[axis]),
            time_axis=axis,
            clock_mapping=ClockMap("recorder", "other", np.array([0, 100]), np.array([10, 110])),
        )


def test_packet_sensor_rejects_extrinsics_at_construction() -> None:
    """Unsupported mounting metadata fails before packet reading begins."""
    axis = TimeAxis("log_time_ns", "recorder")
    with pytest.raises(ValueError, match=r"Packet batches do not support .*extrinsics"):
        Sensor(
            packets=Packets([b"packet"]),
            decoder=PacketDecoder(time_axes=[axis]),
            time_axis=axis,
            extrinsics=identity_mounting("sensor"),
        )


def test_packet_validation_preserves_every_valid_packet() -> None:
    """Every valid packet is emitted; integrity errors still stop iteration."""
    axis = TimeAxis("log_time_ns", "recorder")
    validated = []

    def validate(payload: bytes) -> None:
        validated.append(payload)
        if payload == b"damaged":
            msg = "packet integrity failure"
            raise ValueError(msg)

    sensor = Sensor(
        packets=Packets([b"keep", b"omit", b"damaged"]),
        decoder=PacketDecoder(time_axes=[axis], validate_packet=validate),
        time_axis=axis,
    )
    batches = sensor.iter_batches()
    assert next(batches).data == (b"keep",)
    assert next(batches).data == (b"omit",)
    with pytest.raises(ValueError, match="integrity failure"):
        next(batches)
    assert validated == [b"keep", b"omit", b"damaged"]


@pytest.mark.parametrize("indexed", [False, True])
def test_mapped_gps_preserves_timestamp_order_and_sibling_views(*, indexed: bool) -> None:
    """Conversion preserves measurement order, values and independent source views."""
    source, channels = _recording(indexed=indexed, times=(10, 10, 5, 20))
    mapping = ClockMap(_AXIS.clock, "utc", _EPOCH + np.array([0, 30]), np.array([100, 130]))
    with source, McapContainer(source) as container:
        packets = container.packets(channel_id=channels["gps"])
        decoder = ProtobufDecoder(
            _SENSORS / "examples/gps_protobuf_mapping.yaml", time_axes=_TIME_AXES, data_type=GpsData
        )
        native = Sensor(packets=packets, decoder=decoder, time_axis=_AXIS)
        mapped = Sensor(
            packets=packets, decoder=decoder, time_axis=_AXIS, clock_mapping=mapping, coverage="require_full"
        )
        result = list(mapped.iter_batches(10))
        np.testing.assert_array_equal(np.concatenate([b.sensor_timestamps_ns for b in result]), [110, 110, 105, 120])
        assert all(b.clock == "utc" for b in result)
        original = list(native.iter_batches(10))
        np.testing.assert_array_equal(
            np.concatenate([b.sensor_timestamps_ns for b in original]), _EPOCH + np.array([10, 10, 5, 20])
        )
        assert [len(batch.sensor_timestamps_ns) for batch in result] == [4]


def test_mapping_coverage_is_explicit() -> None:
    """Strict conversion fails; the opt-in bounded view reports every omitted row."""
    source, channels = _recording(indexed=False, times=(10, 20, 30))
    mapping = ClockMap(_AXIS.clock, "utc", _EPOCH + np.array([10, 20]), np.array([100, 110]))
    with source, McapContainer(source) as container:
        for coverage in ("require_full", "supported_interval"):
            sensor = Sensor(
                packets=container.packets(channel_id=channels["gps"]),
                decoder=ProtobufDecoder(
                    _SENSORS / "examples/gps_protobuf_mapping.yaml", time_axes=_TIME_AXES, data_type=GpsData
                ),
                time_axis=_AXIS,
                clock_mapping=mapping,
                coverage=coverage,
            )
            if coverage == "require_full":
                with pytest.raises(ValueError, match="require_full"):
                    list(sensor.iter_batches(10))
            else:
                assert sum(len(b.sensor_timestamps_ns) for b in sensor.iter_batches(10)) == 2
                assert sensor.omitted_observations == 1


@pytest.mark.parametrize("indexed", [False, True])
def test_packet_reads_preserve_every_source_row(*, indexed: bool) -> None:
    """PacketDecoder remains one-to-one for both interval reads and bounded indexed batches."""
    source, channels = _recording(indexed=True, times=(10, 20, 30))
    index = _build(source, channels) if indexed else None
    axis = TimeAxis("log_time_ns", "recorder")
    with source, McapContainer(source, index=index) as container:
        packets = container.packets(channel_id=channels["gps"])
        expected = list(packets.scan())
        sensor = Sensor(packets=packets, decoder=PacketDecoder(time_axes=[axis]), time_axis=axis)
        (batch,) = sensor.read(_EPOCH + 1000, _EPOCH + 1003)
        assert batch.data == tuple(packet.data for packet in expected)
        np.testing.assert_array_equal(batch.log_time_ns, _EPOCH + np.array([1000, 1001, 1002]))
        batches = list(sensor.iter_batches(2))
        assert [len(batch) for batch in batches] == [2, 1]
        assert [data for batch in batches for data in batch.data] == [packet.data for packet in expected]
