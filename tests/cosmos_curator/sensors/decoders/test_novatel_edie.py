# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict sensorlib policy surrounds EDIE's lower-level message decoder."""

import struct
from collections.abc import Iterator
from contextlib import closing
from dataclasses import fields

import numpy as np
import pytest

from cosmos_curator.sensors.contracts import Packet
from cosmos_curator.sensors.data.novatel import NovatelBestposData, NovatelInspvaxData
from cosmos_curator.sensors.decoders.novatel import (
    NovatelCRCError,
    NovatelEdieDecoder,
    crc32_novatel,
    decode_packet,
    packet_layout,
)
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.decoders.novatel_fixtures import build_inspvax_message
from tests.cosmos_curator.sensors.decoders.test_native_novatel import AXIS, METADATA, bestpos_packet, short_packet


def checksum(data: bytes) -> bytes:
    """Refresh only the checksum after deliberately changing a protocol field."""
    return data[:-4] + struct.pack("<I", crc32_novatel(data[:-4]))


def decoded(data: bytes, data_type: type = NovatelBestposData) -> NovatelBestposData | NovatelInspvaxData:
    """Decode through the adapter rather than EDIE's permissive low-level interface."""
    decoder = NovatelEdieDecoder(data_type=data_type, time_axes=[AXIS])
    return decoder.batch(list(decoder.decode(iter([Packet(data, METADATA, {}, 0)]))), time_axis=AXIS)


@pytest.mark.parametrize("size", range(len(bestpos_packet())))
def test_every_truncated_packet_fails_without_recovery(size: int) -> None:
    """Even a complete body with a missing CRC byte must fail."""
    with pytest.raises(ValueError, match=r"header|length mismatch"):
        decoded(bestpos_packet()[:size])


@pytest.mark.parametrize("tail", [b"x", b"\0\0\0\0", bestpos_packet()])
def test_one_packet_cannot_contain_trailing_bytes(tail: bytes) -> None:
    """A second complete packet is not silently consumed or ignored."""
    with pytest.raises(ValueError, match="length mismatch"):
        decoded(bestpos_packet() + tail)


@pytest.mark.parametrize("body", [b"x", bestpos_packet()[12:-4] + b"x"])
def test_selected_body_length_is_exact_even_with_valid_crc(body: bytes) -> None:
    """EDIE accepts oversized bodies, but sensorlib preserves its exact-size contract."""
    with pytest.raises(ValueError, match="BESTPOS body must be 72 bytes"):
        decoded(short_packet(42, body))


def test_crc_is_checked_before_message_selection() -> None:
    """Corruption is an error even if a different message type was requested."""
    packet = bestpos_packet()
    broken = packet[:-1] + bytes([packet[-1] ^ 1])
    with pytest.raises(NovatelCRCError):
        decoded(broken, NovatelInspvaxData)


def test_unselected_body_is_not_decoded_and_unknown_packets_remain_readable() -> None:
    """Packet integrity does not require interpreting an unrelated payload."""
    assert len(decoded(short_packet(1465, b"not an INSPVAX body"))) == 0
    unknown = short_packet(65000, b"unknown extension")
    assert decode_packet(unknown).body == b"unknown extension"
    assert len(decoded(unknown)) == 0


@pytest.mark.parametrize("station_id", [b"A\0B\0", b"\0\0\0\0", b"ABCD", b"\xff\0\x80\0"])
def test_station_id_preserves_all_bytes_without_string_conversion(station_id: bytes) -> None:
    """Embedded NUL and non-UTF8 values survive independently of EDIE's string view."""
    packet = bytearray(bestpos_packet())
    packet[12 + 52 : 12 + 56] = station_id
    packet = checksum(bytes(packet))
    result = decoded(packet)
    assert result.reference_station_id.tobytes() == station_id
    assert decode_packet(packet).body == packet[12:-4]


def test_nonfinite_fields_and_unknown_status_codes_are_preserved() -> None:
    """Native records represent device output rather than performing data-integrity filtering."""
    packet = bytearray(bestpos_packet())
    struct.pack_into("<I", packet, 12, 0xFFFFFFFF)
    struct.pack_into("<d", packet, 12 + 8, np.nan)
    struct.pack_into("<d", packet, 12 + 16, np.inf)
    result = decoded(checksum(bytes(packet)))
    assert result.solution_status[0] == 0xFFFFFFFF
    assert np.isnan(result.latitude_deg[0])
    assert np.isposinf(result.longitude_deg[0])


def test_minimum_headers_determine_length_without_decoding_a_body() -> None:
    """Recording containers can delimit packets using only minimum OEM7 headers."""
    short, long = bestpos_packet(), build_inspvax_message()
    assert packet_layout(short[:12]) == (12, len(short))
    assert packet_layout(long[:28]) == (28, len(long))
    extended = bytearray(long[:28] + b"test" + long[28:])
    extended[3] = 32
    extended = checksum(bytes(extended))
    assert packet_layout(extended[:28]) == (32, len(extended))
    assert decoded(extended, NovatelInspvaxData).pose.latitude_deg[0] == 37.4275


@pytest.mark.parametrize("milliseconds", [604_800_000, 0xFFFFFFFF])
def test_invalid_header_time_is_not_normalized_into_another_week(milliseconds: int) -> None:
    """The packet header's integer week/milliseconds must form a valid event time."""
    with pytest.raises(ValueError, match="GPS-reference"):
        decoded(short_packet(42, bestpos_packet()[12:-4], ms=milliseconds))


def test_unknown_header_status_is_retained_and_short_header_status_is_absent() -> None:
    """A synthesized SDK status must not be presented as a recorded field."""
    packet = bytearray(build_inspvax_message())
    packet[13] = 255
    result = decoded(checksum(bytes(packet)), NovatelInspvaxData)
    assert result.header_time_status[0] == 255
    assert decoded(bestpos_packet()).header_time_status[0] == -1


class Packets:
    """Count source reads while retaining recorder time and measurement order."""

    def __init__(self) -> None:
        """Start a fresh producer read count."""
        self.read_count = 0

    def scan(self) -> Iterator[Packet]:
        """Include duplicate and decreasing measurement times without changing source order."""
        for i, milliseconds in enumerate([3000, 2000, 2000, 1000, 4000]):
            self.read_count += 1
            yield Packet(bestpos_packet(ms=milliseconds), METADATA, {"log_time_ns": i}, i)


def test_sdk_reuse_preserves_earlier_rows_and_bounded_sensor_iteration() -> None:
    """Later SDK calls and differing batch boundaries cannot overwrite or reorder earlier output."""
    packets = Packets()
    decoder = NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=[AXIS])
    sensor = Sensor(packets=packets, decoder=decoder, time_axis=AXIS)
    with closing(sensor.iter_batches(batch_size=2)) as batches:
        first = next(batches)
        assert packets.read_count == 2
        earlier = first.sensor_timestamps_ns.copy()
        rest = list(batches)
    np.testing.assert_array_equal(first.sensor_timestamps_ns, earlier)
    assert [len(batch) for batch in [first, *rest]] == [2, 2, 1]
    full = decoder.batch(list(decoder.decode(Packets().scan())), time_axis=AXIS)
    for field in fields(full):
        if field.name == "clock":
            assert all(batch.clock == full.clock == AXIS.clock for batch in [first, *rest])
            continue
        actual = np.concatenate([getattr(batch, field.name) for batch in [first, *rest]])
        np.testing.assert_array_equal(actual, getattr(full, field.name))
        assert not getattr(first, field.name).flags.writeable


def test_lossless_schema_configuration_does_not_change_edies_default_database() -> None:
    """Our integer/byte-array views must not alter another user's SDK instance."""
    from novatel_edie.oem import Decoder  # noqa: PLC0415 -- Check the independent vendor interface.

    sdk = Decoder()
    before = sdk.decode(bestpos_packet()).base_id
    assert decoded(bestpos_packet()).reference_station_id.tobytes() == b"A\0B\0"
    assert sdk.decode(bestpos_packet()).base_id == before == "A"


def test_generic_imu_decoder_selects_body_time_before_building_measurements() -> None:
    """The header's milliseconds must not replace the IMU body's finer event time."""
    from cosmos_curator.sensors.decoders.novatel import (  # noqa: PLC0415
        NovatelImuDecoder,
        body_gps_reference_ns,
    )
    from tests.cosmos_curator.sensors.decoders.test_native_novatel import rawimusx_packet  # noqa: PLC0415

    payload = bytearray(rawimusx_packet())
    payload[12] = 0
    payload = checksum(bytes(payload))
    decoder = NovatelImuDecoder(axes_frame="imu", time_axes=[AXIS])
    observations = list(decoder.decode(iter([Packet(payload, METADATA, {}, 0)])))
    expected = body_gps_reference_ns(2264, 491674.013699)
    assert observations[0].timestamps_ns["sensor_timestamp_ns"] == expected
    batch = decoder.batch(observations, time_axis=AXIS)
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, [expected])
    np.testing.assert_array_equal(batch.align_timestamps_ns, [expected])
    assert batch.clock == AXIS.clock
