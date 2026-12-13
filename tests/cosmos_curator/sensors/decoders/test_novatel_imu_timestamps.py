# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RAWIMUSX event-time selection is explicit and consistent before and after batching."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.contracts import Packet
from cosmos_curator.sensors.data.novatel import (
    NovatelBestposData,
    NovatelInspvaxData,
    NovatelRawimusxData,
    NovatelTimeData,
)
from cosmos_curator.sensors.decoders.batch_conversion import BatchConversionDecoder
from cosmos_curator.sensors.decoders.novatel import NovatelEdieDecoder, NovatelImuDecoder
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.decoders.test_native_novatel import AXIS, METADATA, rawimusx_packet
from tests.cosmos_curator.sensors.decoders.test_novatel_views import Packets, qualified_imu

_WEEK_NS = 604800 * 10**9
_BODY_NS = 2265 * _WEEK_NS + 491674013699000
_HEADER_NS = 2265 * _WEEK_NS + 491674014000000


@pytest.mark.parametrize("timestamp_source", ["message_body", "message_header"])
@pytest.mark.parametrize("generic", [False, True])
def test_both_imu_decoders_use_selected_time_in_observations_and_batches(
    timestamp_source: str, *, generic: bool
) -> None:
    """The 301 microsecond distinction remains explicit, while all recorded protocol fields survive."""
    decoder = (
        NovatelImuDecoder(axes_frame="imu", time_axes=[AXIS], sensor_timestamp_source=timestamp_source)
        if generic
        else NovatelEdieDecoder(
            data_type=NovatelRawimusxData, time_axes=[AXIS], sensor_timestamp_source=timestamp_source
        )
    )
    payload = rawimusx_packet(ms=491674014, imu_info=0, body_week=2265)
    observations = list(decoder.decode(iter([Packet(payload, METADATA, {"log_time_ns": 1}, 0)])))
    expected = _BODY_NS if timestamp_source == "message_body" else _HEADER_NS
    assert observations[0].timestamps_ns["sensor_timestamp_ns"] == expected
    batch = decoder.batch(observations, time_axis=AXIS)
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, [expected])
    np.testing.assert_array_equal(batch.align_timestamps_ns, [expected])
    assert batch.clock == AXIS.clock
    if not generic:
        assert batch.gps_week[0] == batch.body_gps_week[0] == 2265
        assert batch.gps_milliseconds[0] == 491674014
        assert batch.body_gps_seconds[0] == 491674.013699


@pytest.mark.parametrize("data_type", [NovatelRawimusxData, NovatelBestposData, NovatelInspvaxData, NovatelTimeData])
def test_decoder_time_defaults_are_message_specific(data_type: type) -> None:
    """Only RAWIMUSX selects body time by default; other messages have no supported body-time selector."""
    decoder = NovatelEdieDecoder(data_type=data_type, time_axes=[AXIS])
    assert decoder.batch([], time_axis=AXIS).sensor_timestamps_ns.shape == (0,)
    if data_type is NovatelRawimusxData:
        observations = list(decoder.decode(Packets([rawimusx_packet(body_week=2265)]).scan()))
        assert observations[0].timestamps_ns["sensor_timestamp_ns"] == _BODY_NS
        generic = NovatelImuDecoder(axes_frame="imu", time_axes=[AXIS])
        generic_rows = list(generic.decode(Packets([rawimusx_packet(body_week=2265)]).scan()))
        assert generic_rows[0].timestamps_ns["sensor_timestamp_ns"] == _BODY_NS
    else:
        with pytest.raises(ValueError, match="message_body"):
            NovatelEdieDecoder(data_type=data_type, time_axes=[AXIS], sensor_timestamp_source="message_body")
        NovatelEdieDecoder(data_type=data_type, time_axes=[AXIS], sensor_timestamp_source="message_header")


@pytest.mark.parametrize("source", ["body", "header", "", 0, True])
def test_invalid_timestamp_source_fails_during_construction(source: object) -> None:
    """Literal annotations are also enforced at runtime before source reads."""
    with pytest.raises(ValueError, match="sensor_timestamp_source"):
        NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS], sensor_timestamp_source=source)
    with pytest.raises(ValueError, match="sensor_timestamp_source"):
        NovatelImuDecoder(axes_frame="imu", time_axes=[AXIS], sensor_timestamp_source=source)


@pytest.mark.parametrize("timestamp_source", ["message_body", "message_header"])
@pytest.mark.parametrize("composed", [False, True])
def test_interval_selection_uses_configured_time_before_conversion(timestamp_source: str, *, composed: bool) -> None:
    """A narrow body-time interval excludes the header time for the identical recorded packet."""
    decoder = (
        BatchConversionDecoder(
            NovatelEdieDecoder(
                data_type=NovatelRawimusxData, time_axes=[AXIS], sensor_timestamp_source=timestamp_source
            ),
            qualified_imu,
        )
        if composed
        else NovatelImuDecoder(axes_frame="imu", time_axes=[AXIS], sensor_timestamp_source=timestamp_source)
    )
    sensor = Sensor(
        packets=Packets([rawimusx_packet(imu_info=0, body_week=2265, ms=491674014)]), decoder=decoder, time_axis=AXIS
    )
    with closing(sensor.read(_BODY_NS - 1000, _BODY_NS + 1000)) as batches:
        rows = list(batches)
    assert sum(len(row.sensor_timestamps_ns) for row in rows) == (1 if timestamp_source == "message_body" else 0)


@pytest.mark.parametrize("timestamp_source", ["message_body", "message_header"])
@pytest.mark.parametrize("composed", [False, True])
def test_clock_map_coverage_uses_selected_time(timestamp_source: str, *, composed: bool) -> None:
    """Configured sources produce equivalent coverage decisions for direct and composed decoders."""
    decoder = (
        BatchConversionDecoder(
            NovatelEdieDecoder(
                data_type=NovatelRawimusxData, time_axes=[AXIS], sensor_timestamp_source=timestamp_source
            ),
            qualified_imu,
        )
        if composed
        else NovatelImuDecoder(axes_frame="imu", time_axes=[AXIS], sensor_timestamp_source=timestamp_source)
    )
    source_times = np.array([_BODY_NS - 1000, _BODY_NS + 1000], dtype=np.int64)
    mapping = ClockMap(AXIS.clock, "shared_clock", source_times, source_times + 100)
    sensor = Sensor(
        packets=Packets([rawimusx_packet(imu_info=0, body_week=2265, ms=491674014)]),
        decoder=decoder,
        time_axis=AXIS,
        clock_mapping=mapping,
    )
    with closing(sensor.iter_batches()) as batches:
        if timestamp_source == "message_header":
            with pytest.raises(ValueError, match="clock mapping support"):
                next(batches)
        else:
            batch = next(batches)
            np.testing.assert_array_equal(batch.sensor_timestamps_ns, [_BODY_NS + 100])
            np.testing.assert_array_equal(batch.align_timestamps_ns, [_BODY_NS + 100])
            assert batch.clock == "shared_clock"


@pytest.mark.parametrize("seconds", [np.nan, np.inf, -0.1, 604800.0])
def test_invalid_body_time_fails_without_fallback_but_header_time_can_retain_it(seconds: float) -> None:
    """Only the selected time source is normalized; invalid evidence does not get silently repaired."""
    packets = Packets([rawimusx_packet(imu_info=0, body_seconds=seconds)])
    body_decoder = NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS])
    with pytest.raises(ValueError, match="body GPS"):
        list(body_decoder.decode(packets.scan()))
    header_decoder = NovatelEdieDecoder(
        data_type=NovatelRawimusxData, time_axes=[AXIS], sensor_timestamp_source="message_header"
    )
    observations = list(header_decoder.decode(packets.scan()))
    batch = header_decoder.batch(observations, time_axis=AXIS)
    np.testing.assert_array_equal(batch.body_gps_seconds, [seconds])
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, [2265 * _WEEK_NS + 123456000000])


def test_body_time_handles_week_boundaries_duplicates_and_source_order() -> None:
    """Integer week arithmetic retains the boundary and finer body-time precision."""
    decoder = NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS])
    packets = Packets(
        [
            rawimusx_packet(body_week=2265, body_seconds=0.0),
            rawimusx_packet(body_week=2264, body_seconds=604799.999999),
            rawimusx_packet(body_week=2264, body_seconds=604799.999999),
        ]
    )
    observations = list(decoder.decode(packets.scan()))
    batch = decoder.batch(observations, time_axis=AXIS)
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, np.array([0, -1000, -1000]) + 2265 * _WEEK_NS)
    assert decoder.batch([], time_axis=AXIS).sensor_timestamps_ns.dtype == np.int64


def test_generic_imu_batch_preserves_existing_alignment_from_source() -> None:
    """The generic decoder must not replace alignment as an incidental part of count scaling."""
    protocol = NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS])
    observations = list(protocol.decode(Packets([rawimusx_packet(imu_info=0)]).scan()))
    source = protocol.batch(observations, time_axis=AXIS)
    source = replace(source, align_timestamps_ns=source.sensor_timestamps_ns + 7)
    decoder = NovatelImuDecoder(axes_frame="imu", time_axes=[AXIS])
    with patch.object(NovatelEdieDecoder, "batch", return_value=source):
        result = decoder.batch(observations, time_axis=AXIS)
    np.testing.assert_array_equal(result.align_timestamps_ns, source.align_timestamps_ns)
    np.testing.assert_array_equal(result.sensor_timestamps_ns, source.sensor_timestamps_ns)


def test_unrepresentable_body_time_has_no_implicit_header_fallback() -> None:
    """Original uint16 fields can remain readable even when they cannot represent selected nanoseconds."""
    packets = Packets([rawimusx_packet(body_week=65535)])
    with pytest.raises(ValueError, match="fit signed int64"):
        list(NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS]).decode(packets.scan()))
    header = NovatelEdieDecoder(
        data_type=NovatelRawimusxData, time_axes=[AXIS], sensor_timestamp_source="message_header"
    )
    retained = header.batch(list(header.decode(packets.scan())), time_axis=AXIS)
    assert retained.body_gps_week[0] == 65535
