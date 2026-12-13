# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NovAtel representation conversions preserve the measurement clock and alignment."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from cosmos_curator.sensors.contracts import Packet, TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EnuOrigin
from cosmos_curator.sensors.data.novatel import (
    NovatelBestposData,
    NovatelInspvaxData,
    NovatelRawimusxData,
    NovatelTimeData,
)
from cosmos_curator.sensors.decoders.batch_conversion import BatchConversionDecoder
from cosmos_curator.sensors.decoders.novatel import (
    NovatelEdieDecoder,
    NovatelGpsDecoder,
    NovatelImuDecoder,
    NovatelTrajectoryDecoder,
)
from cosmos_curator.sensors.decoders.packets import PacketDecoder
from tests.cosmos_curator.sensors.decoders.novatel_fixtures import build_inspvax_message, build_time_message
from tests.cosmos_curator.sensors.decoders.test_native_novatel import METADATA, bestpos_packet, rawimusx_packet

SENSOR_AXIS = TimeAxis("sensor_timestamp_ns", "receiver_gps_reference")
RECORDER_AXIS = TimeAxis("log_time_ns", "recorder")


@pytest.mark.parametrize(
    ("data_type", "payload"),
    [
        (NovatelBestposData, bestpos_packet()),
        (NovatelInspvaxData, build_inspvax_message()),
        (NovatelRawimusxData, rawimusx_packet()),
        (NovatelTimeData, build_time_message()),
    ],
    ids=["gps", "trajectory", "imu", "time"],
)
@pytest.mark.parametrize("empty", [False, True])
def test_protocol_batch_has_sensor_clock_without_recorder_columns(
    data_type: type, payload: bytes, *, empty: bool
) -> None:
    """Even empty batches carry the decoder's clock, never the packet's recorder clock."""
    decoder = NovatelEdieDecoder(data_type=data_type, time_axes=[SENSOR_AXIS])
    packets = [] if empty else [Packet(payload, METADATA, {"log_time_ns": -9000}, 0)]
    batch = decoder.batch(list(decoder.decode(iter(packets))), time_axis=SENSOR_AXIS)
    assert batch.clock == SENSOR_AXIS.clock
    np.testing.assert_array_equal(batch.align_timestamps_ns, batch.sensor_timestamps_ns)
    for name in ("log_times_ns", "log_timestamps_ns", "host_timestamps_ns"):
        assert not hasattr(batch, name)


@pytest.mark.parametrize(
    "decoder_type", [NovatelEdieDecoder, NovatelGpsDecoder, NovatelImuDecoder, NovatelTrajectoryDecoder]
)
def test_measurement_decoders_reject_recorder_axis_declarations(decoder_type: type) -> None:
    """Recorder arrival time cannot become a measurement batch's alignment timeline."""
    options = {"data_type": NovatelBestposData} if decoder_type is NovatelEdieDecoder else {}
    if decoder_type is NovatelImuDecoder:
        options = {"axes_frame": "imu"}
    if decoder_type is NovatelTrajectoryDecoder:
        options = {"origin": EnuOrigin(0.0, 0.0, 0.0), "world_frame": "local_enu", "body_frame": "ins_output"}
    with pytest.raises(ValueError, match="sensor_timestamp_ns"):
        decoder_type(time_axes=[SENSOR_AXIS, RECORDER_AXIS], **options)


def test_measurement_batch_rejects_recorder_axis_selection() -> None:
    """Direct batch construction cannot bypass the selected sensor-clock contract."""
    decoder = NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=[SENSOR_AXIS])
    rows = list(decoder.decode(iter([Packet(bestpos_packet(), METADATA, {"log_time_ns": -9000}, 0)])))
    with pytest.raises(ValueError, match="axis"):
        decoder.batch(rows, time_axis=RECORDER_AXIS)


@pytest.mark.parametrize(
    ("data_type", "payload", "method", "options"),
    [
        (NovatelBestposData, bestpos_packet(), "to_gps", {}),
        (NovatelRawimusxData, rawimusx_packet(imu_info=0), "to_imu", {"axes_frame": "imu"}),
        (
            NovatelInspvaxData,
            build_inspvax_message(),
            "to_enu",
            {"origin": EnuOrigin(37.0, -122.0, 0.0), "body_frame": "ins_output"},
        ),
    ],
    ids=["gps", "imu", "trajectory"],
)
@pytest.mark.parametrize("composed", [False, True])
def test_representation_conversion_preserves_existing_alignment(
    data_type: type, payload: bytes, method: str, options: dict, *, composed: bool
) -> None:
    """An already-aligned row keeps both times through direct and wrapped conversions."""
    decoder = NovatelEdieDecoder(data_type=data_type, time_axes=[SENSOR_AXIS])
    rows = list(decoder.decode(iter([Packet(payload, METADATA, {"log_time_ns": -9000}, 0)])))
    batch = decoder.batch(rows, time_axis=SENSOR_AXIS)
    alignment = batch.sensor_timestamps_ns + 7
    source = replace(batch, align_timestamps_ns=alignment)
    if method == "to_gps":
        options = {**options, "position_valid": source.position_validity()}
    elif method == "to_imu":
        quality = source.imu_validity()
        options = {
            **options,
            "linear_acceleration_valid": quality.linear_acceleration_valid,
            "angular_velocity_valid": quality.angular_velocity_valid,
            "temperature_valid": quality.temperature_valid,
        }

    def convert(value: object) -> object:
        return getattr(value, method)(**options)

    if composed:
        with patch.object(decoder, "batch", return_value=source):
            result = BatchConversionDecoder(decoder, convert).batch(rows, time_axis=SENSOR_AXIS)
    else:
        result = convert(source)
    np.testing.assert_array_equal(result.align_timestamps_ns, alignment)
    np.testing.assert_array_equal(result.sensor_timestamps_ns, source.sensor_timestamps_ns)
    assert result.clock == source.clock == SENSOR_AXIS.clock
    np.testing.assert_array_equal(source.align_timestamps_ns, alignment)
    with pytest.raises(TypeError, match="clock"):
        getattr(source, method)(clock="another_clock", **options)


def test_packet_copy_preserves_payload_and_recorder_time() -> None:
    """Measurement decoding must not remove recorder time needed by packet-copy streams."""
    packet = Packet(bestpos_packet(), METADATA, {"log_time_ns": -9000}, 0)
    measurements = NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=[SENSOR_AXIS])
    list(measurements.decode(iter([packet])))
    copier = PacketDecoder(time_axes=[RECORDER_AXIS])
    copied = copier.batch(list(copier.decode(iter([packet]))), time_axis=RECORDER_AXIS)
    assert copied.data[0] is packet.data
    np.testing.assert_array_equal(copied.log_time_ns, [-9000])
    assert copied.clock == RECORDER_AXIS.clock


@pytest.mark.parametrize("clock", ["", None, 7])
def test_protocol_batch_requires_a_nonempty_clock(clock: object) -> None:
    """Direct batch construction cannot erase the required clock declaration."""
    decoder = NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=[SENSOR_AXIS])
    source = decoder.batch([], time_axis=SENSOR_AXIS)
    with pytest.raises(ValueError, match="clock"):
        replace(source, clock=clock)
