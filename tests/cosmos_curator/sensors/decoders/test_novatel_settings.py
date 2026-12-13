# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Effective NovAtel decoder settings are inspectable without exposing mutable state."""

from dataclasses import FrozenInstanceError

import pytest

from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EnuOrigin
from cosmos_curator.sensors.data.novatel import (
    NovatelBestposData,
    NovatelInspvaxData,
    NovatelRawimusxData,
    NovatelTimeData,
)
from cosmos_curator.sensors.decoders.novatel import (
    NovatelEdieDecoder,
    NovatelGpsDecoder,
    NovatelImuDecoder,
    NovatelTrajectoryDecoder,
)

AXIS = TimeAxis("sensor_timestamp_ns", "receiver_gps_reference")
ORIGIN = EnuOrigin(37.0, -122.0, 5.0)


@pytest.mark.parametrize("data_type", [NovatelBestposData, NovatelInspvaxData, NovatelRawimusxData, NovatelTimeData])
@pytest.mark.parametrize("timestamp_source", [None, "message_header"])
def test_protocol_decoder_exposes_resolved_message_and_timestamp_settings(
    data_type: type, timestamp_source: str | None
) -> None:
    """Omitted timestamp choices report the effective choice rather than None."""
    decoder = NovatelEdieDecoder(data_type=data_type, time_axes=[AXIS], sensor_timestamp_source=timestamp_source)
    assert decoder.data_type is data_type
    expected = "message_body" if data_type is NovatelRawimusxData and timestamp_source is None else "message_header"
    assert decoder.sensor_timestamp_source == expected


@pytest.mark.parametrize("kind", ["protocol", "gps", "imu", "trajectory"])
def test_decoder_settings_are_read_only_snapshots(kind: str) -> None:
    """Callers can inspect settings without changing policy through returned collections."""
    axes = [AXIS]
    positions = {16, 50}
    statuses = {2, 3}
    cases = {
        "protocol": (
            NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=axes),
            {"data_type": NovatelRawimusxData, "sensor_timestamp_source": "message_body"},
        ),
        "gps": (
            NovatelGpsDecoder(time_axes=axes, accepted_position_types=positions),
            {"accepted_position_types": frozenset({16, 50}), "sensor_timestamp_source": "message_header"},
        ),
        "imu": (
            NovatelImuDecoder(
                time_axes=axes,
                axes_frame="imu_front",
                measurement_origin="imu_center",
                sensor_timestamp_source="message_header",
            ),
            {
                "axes_frame": "imu_front",
                "measurement_origin": "imu_center",
                "sensor_timestamp_source": "message_header",
            },
        ),
        "trajectory": (
            NovatelTrajectoryDecoder(
                time_axes=axes,
                origin=ORIGIN,
                world_frame="local_enu",
                body_frame="ins_output",
                accepted_position_types=positions,
                accepted_ins_statuses=statuses,
            ),
            {
                "origin": ORIGIN,
                "world_frame": "local_enu",
                "body_frame": "ins_output",
                "accepted_position_types": frozenset({16, 50}),
                "accepted_ins_statuses": frozenset({2, 3}),
                "sensor_timestamp_source": "message_header",
            },
        ),
    }
    decoder, expected = cases[kind]
    axes.clear()
    positions.clear()
    statuses.clear()
    expected["time_axes"] = {AXIS.field: AXIS.clock}
    for name, value in expected.items():
        assert getattr(decoder, name) == value
        with pytest.raises(AttributeError):
            setattr(decoder, name, None)
    with pytest.raises(TypeError):
        decoder.time_axes[AXIS.field] = "another_clock"
    if kind in {"gps", "trajectory"}:
        assert isinstance(decoder.accepted_position_types, frozenset)
        with pytest.raises(AttributeError):
            decoder.accepted_position_types.add(0)
    if kind == "trajectory":
        assert isinstance(decoder.accepted_ins_statuses, frozenset)
        assert decoder.origin is ORIGIN
        with pytest.raises(FrozenInstanceError):
            decoder.origin.latitude_deg = 0.0


def test_convenience_decoders_expose_default_settings() -> None:
    """Resolved qualification and time defaults are available without duplicating them in a recipe."""
    gps = NovatelGpsDecoder(time_axes=[AXIS])
    trajectory = NovatelTrajectoryDecoder(
        time_axes=[AXIS], origin=ORIGIN, world_frame="local_enu", body_frame="ins_output"
    )
    assert gps.accepted_position_types == trajectory.accepted_position_types
    assert 16 in gps.accepted_position_types
    assert 0xFFFFFFFF not in gps.accepted_position_types
    assert trajectory.accepted_ins_statuses == frozenset({3})
    imu = NovatelImuDecoder(time_axes=[AXIS], axes_frame="imu_front")
    assert imu.sensor_timestamp_source == "message_body"
    assert imu.measurement_origin is None
