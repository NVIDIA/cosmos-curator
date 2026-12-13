# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native protocol fields survive without scaling, filtering or clock conversion."""

import struct
from dataclasses import fields, replace

import numpy as np
import pytest

from cosmos_curator.sensors.contracts import Packet, StreamMetadata, TimeAxis
from cosmos_curator.sensors.data.novatel import (
    NovatelBestposData,
    NovatelInspvaxData,
    NovatelRawimusxData,
    NovatelTimeData,
)
from cosmos_curator.sensors.decoders.novatel import (
    NovatelEdieDecoder,
    crc32_novatel,
    gps_reference_ns,
)
from tests.cosmos_curator.sensors.decoders.novatel_fixtures import build_inspvax_message

AXIS = TimeAxis("sensor_timestamp_ns", "novatel_gps_reference")
METADATA = StreamMetadata(0, "novatel", "novatel.oem7.binary")


def short_packet(message_id: int, body: bytes, *, ms: int = 123456) -> bytes:
    """Frame public-protocol test bodies independently of any recording format."""
    data = struct.pack("<BBBBHHI", 0xAA, 0x44, 0x13, len(body), message_id, 2265, ms) + body
    return data + struct.pack("<I", crc32_novatel(data))


def bestpos_packet(*, ms: int = 123456, solution_status: int = 0, position_type: int = 16) -> bytes:
    """Make every BESTPOS field distinguishable, including an embedded/trailing NUL station ID."""
    body = struct.pack(
        "<IIdddfIfff4sffBBBBBBBB",
        solution_status,
        position_type,
        37.5,
        -122.25,
        25.0,
        -30.5,
        61,
        0.125,
        0.25,
        0.5,
        b"A\0B\0",
        1.25,
        2.5,
        17,
        13,
        11,
        7,
        0xFF,
        0xA1,
        0xB2,
        0xC3,
    )
    return short_packet(42, body, ms=ms)


def rawimusx_packet(
    *,
    imu_type: int = 41,
    ms: int = 123456,
    imu_info: int = 3,
    body_week: int = 2264,
    body_seconds: float = 491674.013699,
) -> bytes:
    """Body week/seconds deliberately differ from header, with full-range signed counts."""
    body = struct.pack(
        "<BBHdIiiiiii",
        imu_info,
        imu_type,
        body_week,
        body_seconds,
        0xFFFFFFFF,
        -2147483648,
        2147483647,
        -13,
        17,
        -19,
        23,
    )
    return short_packet(1462, body, ms=ms)


def test_bestpos_retains_every_body_field() -> None:
    """Discarded datum, station, satellite and status fields are now accessible natively."""
    decoder = NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=[AXIS])
    rows = decoder.decode(iter([Packet(bestpos_packet(), METADATA, {"log_time_ns": -9000}, 0)]))
    batch = decoder.batch(list(rows), time_axis=AXIS)
    expected = {
        "solution_status": 0,
        "position_type": 16,
        "latitude_deg": 37.5,
        "longitude_deg": -122.25,
        "height_msl_m": 25,
        "undulation_m": -30.5,
        "datum_id": 61,
        "latitude_std_m": 0.125,
        "longitude_std_m": 0.25,
        "height_std_m": 0.5,
        "diff_age_s": 1.25,
        "sol_age_s": 2.5,
        "satellites_tracked": 17,
        "satellites_used": 13,
        "satellites_l1_used": 11,
        "satellites_multi_used": 7,
        "reserved": 255,
        "ext_sol_status": 161,
        "galileo_beidou_signal_mask": 178,
        "gps_glonass_signal_mask": 195,
    }
    for name, value in expected.items():
        np.testing.assert_array_equal(getattr(batch, name), [value])
    assert batch.reference_station_id.tobytes() == b"A\0B\0"
    assert batch.reference_station_id.shape == (1, 4)
    np.testing.assert_array_equal(batch.align_timestamps_ns, batch.sensor_timestamps_ns)
    assert not hasattr(batch, "log_times_ns")
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, [gps_reference_ns(2265, 123456)])
    assert batch.clock == AXIS.clock
    assert all(not getattr(batch, field.name).flags.writeable for field in fields(batch) if field.name != "clock")


@pytest.mark.parametrize("imu_type", [41, 255])
def test_rawimusx_retains_counts_body_time_unknown_model_and_error_flags(imu_type: int) -> None:
    """Native access never depends on supported scaling models or good receiver status."""
    decoder = NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS])
    rows = list(decoder.decode(iter([Packet(rawimusx_packet(imu_type=imu_type), METADATA, {}, 0)])))
    batch = decoder.batch(rows, time_axis=AXIS)
    assert batch.imu_type[0] == imu_type
    assert batch.imu_info[0] == 3
    assert batch.imu_status[0] == 0xFFFFFFFF
    assert batch.body_gps_week[0] == 2264
    assert batch.body_gps_seconds[0] == 491674.013699
    assert batch.gps_week[0] == 2265
    assert batch.gps_milliseconds[0] == 123456
    assert batch.header_time_status[0] == -1
    assert batch.sensor_timestamps_ns[0] == 2264 * 604800 * 10**9 + 491674013699000
    assert not hasattr(batch, "log_times_ns")
    for name, count in zip(
        [
            "z_accel_count",
            "negative_y_accel_count",
            "x_accel_count",
            "z_gyro_count",
            "negative_y_gyro_count",
            "x_gyro_count",
        ],
        [-2147483648, 2147483647, -13, 17, -19, 23],
        strict=True,
    ):
        assert getattr(batch, name)[0] == count
        assert getattr(batch, name).dtype == np.int32


@pytest.mark.parametrize("empty", [False, True])
def test_rawimusx_column_dtypes_match_recorded_widths(*, empty: bool) -> None:
    """Full unsigned flags and signed counts survive with the same dtypes in empty batches."""
    # The full uint16 body week exceeds signed-int64 nanoseconds; retain it using header time.
    decoder = NovatelEdieDecoder(
        data_type=NovatelRawimusxData, time_axes=[AXIS], sensor_timestamp_source="message_header"
    )
    body = struct.pack("<BBHdIiiiiii", 255, 255, 65535, 491674.013699, 0xFFFFFFFF, *([-2147483648, 2147483647] * 3))
    packets = [] if empty else [Packet(short_packet(1462, body), METADATA, {}, 0)]
    batch = decoder.batch(list(decoder.decode(iter(packets))), time_axis=AXIS)
    expected = {
        "align_timestamps_ns": np.int64,
        "sensor_timestamps_ns": np.int64,
        "gps_week": np.uint16,
        "gps_milliseconds": np.uint32,
        "header_time_status": np.int16,
        "imu_info": np.uint8,
        "imu_type": np.uint8,
        "body_gps_week": np.uint16,
        "body_gps_seconds": np.float64,
        "imu_status": np.uint32,
        "z_accel_count": np.int32,
        "negative_y_accel_count": np.int32,
        "x_accel_count": np.int32,
        "z_gyro_count": np.int32,
        "negative_y_gyro_count": np.int32,
        "x_gyro_count": np.int32,
    }
    for name, dtype in expected.items():
        column = getattr(batch, name)
        assert column.dtype == dtype, name
        assert column.shape == (int(not empty),)
        assert not column.flags.writeable
    if not empty:
        assert batch.imu_info[0] == 255
        assert batch.imu_type[0] == 255
        assert batch.body_gps_week[0] == 65535
        assert batch.imu_status[0] == 0xFFFFFFFF
        assert batch.header_time_status[0] == -1
        for name in expected:
            if name.endswith("_count"):
                assert getattr(batch, name)[0] in (-2147483648, 2147483647)


@pytest.mark.parametrize("data_type", [NovatelInspvaxData, NovatelTimeData, NovatelBestposData, NovatelRawimusxData])
def test_native_empty_batches_and_unrelated_packet_selection(data_type: type) -> None:
    """Empty native batches retain typed columns without inventing recorder timestamps."""
    decoder = NovatelEdieDecoder(data_type=data_type, time_axes=[AXIS])
    batch = decoder.batch([], time_axis=AXIS)
    assert len(batch) == 0
    assert not hasattr(batch, "log_times_ns")
    if data_type is not NovatelInspvaxData:
        assert list(decoder.decode(iter([Packet(build_inspvax_message(), METADATA, {}, 0)]))) == []


@pytest.mark.parametrize(
    ("data_type", "packet"),
    [(NovatelBestposData, short_packet(42, b"x")), (NovatelRawimusxData, short_packet(1462, b"x"))],
)
def test_native_selected_body_length_is_strict(data_type: type, packet: bytes) -> None:
    """Valid framing and CRC cannot hide a malformed selected body."""
    decoder = NovatelEdieDecoder(data_type=data_type, time_axes=[AXIS])
    with pytest.raises(ValueError, match="body must be"):
        list(decoder.decode(iter([Packet(packet, METADATA, {}, 0)])))


def test_native_nonfinite_values_and_out_of_order_times_survive() -> None:
    """Native batches represent the source, including records unsuitable for derived views."""
    decoder = NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=[AXIS])
    rows = list(
        decoder.decode(
            iter([Packet(bestpos_packet(ms=2000), METADATA, {}, 0), Packet(bestpos_packet(ms=1000), METADATA, {}, 1)])
        )
    )
    batch = decoder.batch(rows, time_axis=AXIS)
    changed = replace(batch, latitude_deg=np.array([np.nan, np.inf]), solution_status=np.array([9, 10], dtype=np.int64))
    assert len(changed) == 2
    assert np.isnan(changed.latitude_deg[0])
    assert changed.sensor_timestamps_ns[0] > changed.sensor_timestamps_ns[1]
    with pytest.raises(ValueError, match="reference_station_id"):
        replace(batch, reference_station_id=np.zeros((2, 3), dtype=np.uint8))


def test_time_retains_all_recorded_fields_before_clock_interpretation() -> None:
    """TIME body offsets, calendar fields and uncertainty survive native decoding unchanged."""
    from tests.cosmos_curator.sensors.decoders.novatel_fixtures import build_time_message  # noqa: PLC0415

    decoder = NovatelEdieDecoder(data_type=NovatelTimeData, time_axes=[AXIS])
    packet = Packet(build_time_message(), METADATA, {"log_time_ns": -9000}, 0)
    batch = decoder.batch(list(decoder.decode(iter([packet]))), time_axis=AXIS)
    expected = {
        "gps_week": 2265,
        "gps_milliseconds": 123456,
        "header_time_status": 180,
        "clock_status": 0,
        "receiver_clock_offset_s": -2e-9,
        "receiver_clock_offset_std_s": 5e-10,
        "utc_offset_s": -18.000000002,
        "utc_year": 2023,
        "utc_month": 6,
        "utc_day": 4,
        "utc_hour": 0,
        "utc_minute": 1,
        "utc_millisecond": 45456,
        "utc_status": 1,
    }
    for name, value in expected.items():
        np.testing.assert_array_equal(getattr(batch, name), [value])
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, [gps_reference_ns(2265, 123456)])
    assert not hasattr(batch, "log_times_ns")
    assert batch.clock == AXIS.clock
    assert all(not getattr(batch, field.name).flags.writeable for field in fields(batch) if field.name != "clock")
