# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit navigation views preserve rows, clocks and native observations."""

from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, replace
from unittest.mock import patch

import numpy as np
import pytest

from cosmos_curator.sensors.contracts import Packet
from cosmos_curator.sensors.data.gps import GpsFixType
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.data.novatel import NovatelBestposData, NovatelRawimusxData
from cosmos_curator.sensors.decoders.batch_conversion import BatchConversionDecoder
from cosmos_curator.sensors.decoders.novatel import NovatelEdieDecoder, NovatelImuDecoder
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.decoders.test_native_novatel import (
    AXIS,
    METADATA,
    bestpos_packet,
    rawimusx_packet,
)


def native_imu(*models: int) -> NovatelRawimusxData:
    """Use distinct real wire counts on every axis, with known model IDs."""
    decoder = NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS])
    packets = [
        Packet(rawimusx_packet(imu_type=model, ms=1000 + i * 10, imu_info=1), METADATA, {"log_time_ns": i}, i)
        for i, model in enumerate(models)
    ]
    return decoder.batch(list(decoder.decode(iter(packets))), time_axis=AXIS)


def qualified_imu(source: NovatelRawimusxData) -> ImuData:
    """Compose receiver qualification with explicit count conversion for regression checks."""
    quality = source.imu_validity()
    return source.to_imu(
        axes_frame="imu",
        linear_acceleration_valid=quality.linear_acceleration_valid,
        angular_velocity_valid=quality.angular_velocity_valid,
        temperature_valid=quality.temperature_valid,
    )


def test_imu_conversion_and_decoder_require_an_explicit_axes_frame() -> None:
    """No implied frame identity can accompany otherwise valid numerical measurements."""
    source = native_imu(41)
    quality = source.imu_validity()
    with pytest.raises(TypeError, match="axes_frame"):
        source.to_imu(
            linear_acceleration_valid=quality.linear_acceleration_valid,
            angular_velocity_valid=quality.angular_velocity_valid,
            temperature_valid=quality.temperature_valid,
        )
    with pytest.raises(TypeError, match="axes_frame"):
        NovatelImuDecoder(time_axes=[AXIS])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("axes_frame", ""),
        ("axes_frame", None),
        ("axes_frame", 7),
        ("measurement_origin", ""),
        ("measurement_origin", 7),
    ],
)
def test_imu_frame_identifiers_are_validated_before_reads(field: str, value: object) -> None:
    """Both entry points reject unusable metadata, even for empty measurement batches."""
    options = {"axes_frame": "imu_front", field: value}
    with pytest.raises(ValueError, match=field):
        NovatelImuDecoder(time_axes=[AXIS], **options)
    with pytest.raises(ValueError, match=field):
        native_imu().to_imu(
            **options,
            linear_acceleration_valid=np.empty((0, 3), dtype=np.bool_),
            angular_velocity_valid=np.empty((0, 3), dtype=np.bool_),
            temperature_valid=None,
        )


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("measurement_origin", [None, "imu_measurement_point"])
def test_imu_frame_labels_propagate_without_changing_measurements(
    measurement_origin: str | None, *, empty: bool
) -> None:
    """Changing labels alone preserves scaled values, qualification and the selected timeline."""
    decoder = NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS])
    packets = [] if empty else [Packet(rawimusx_packet(imu_info=0), METADATA, {}, 0)]
    observations = list(decoder.decode(iter(packets)))
    source = decoder.batch(observations, time_axis=AXIS)
    quality = source.imu_validity()
    declarations = {
        "linear_acceleration_valid": quality.linear_acceleration_valid,
        "angular_velocity_valid": quality.angular_velocity_valid,
        "temperature_valid": quality.temperature_valid,
    }
    original = source.to_imu(axes_frame="original_imu", **declarations)
    labelled = source.to_imu(axes_frame="imu_front", measurement_origin=measurement_origin, **declarations)
    generic = NovatelImuDecoder(time_axes=[AXIS], axes_frame="imu_front", measurement_origin=measurement_origin).batch(
        observations, time_axis=AXIS
    )
    assert original.axes_frame == "original_imu"
    assert original.measurement_origin is None
    for result in (labelled, generic):
        assert result.axes_frame == "imu_front"
        assert result.measurement_origin == measurement_origin
        assert result.clock == original.clock
        for name in (
            "linear_acceleration_m_s2",
            "angular_velocity_rad_s",
            "temperature_c",
            "linear_acceleration_valid",
            "angular_velocity_valid",
            "temperature_valid",
            "sensor_timestamps_ns",
            "align_timestamps_ns",
        ):
            np.testing.assert_array_equal(getattr(result, name), getattr(original, name))


def native_gps() -> NovatelBestposData:
    """Retain two original rows for independent native and derived access."""
    decoder = NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=[AXIS])
    packets = [Packet(bestpos_packet(ms=1000 + i * 10), METADATA, {"log_time_ns": i}, i) for i in range(2)]
    return decoder.batch(list(decoder.decode(iter(packets))), time_axis=AXIS)


def test_gps_altitude_and_status_are_explicit_without_inferred_fields() -> None:
    """MSL plus undulation becomes ellipsoidal altitude, and bad solutions remain as invalid rows."""
    source = native_gps()
    changed = replace(source, solution_status=np.array([0, 9], dtype=np.int64))
    result = changed.to_gps(position_valid=changed.position_validity())
    np.testing.assert_array_equal(result.altitude_m, [-5.5, -5.5])
    np.testing.assert_array_equal(result.position_valid, [[True] * 3, [False] * 3])
    np.testing.assert_array_equal(result.latitude_deg, source.latitude_deg)
    np.testing.assert_array_equal(result.sensor_timestamps_ns, source.sensor_timestamps_ns)
    np.testing.assert_array_equal(result.align_timestamps_ns, source.align_timestamps_ns)
    assert not hasattr(result, "host_timestamps_ns")
    assert not hasattr(result, "log_times_ns")
    np.testing.assert_array_equal(result.satellites_used, [13, 13])
    assert result.velocity_enu_m_s is None
    assert result.position_covariance_enu_m2 is None
    np.testing.assert_array_equal(result.fix_type, [GpsFixType.FIX_3D, GpsFixType.FIX_3D])
    assert result.hdop is None
    assert source.height_msl_m[0] == 25


def test_gps_unknown_datum_fails_and_invalid_geometry_is_retained() -> None:
    """Do not relabel other datums as WGS-84 or repair nonfinite coordinates."""
    source = native_gps()
    with pytest.raises(ValueError, match="datum_id=61"):
        replace(source, datum_id=np.array([61, 63], dtype=np.int64)).to_gps(position_valid=source.position_validity())
    changed = replace(source, latitude_deg=np.array([91.0, np.nan]), height_msl_m=np.array([np.inf, 25.0]))
    result = changed.to_gps(position_valid=changed.position_validity())
    np.testing.assert_array_equal(result.position_valid, [[False, True, False], [False, True, True]])
    assert np.isnan(result.latitude_deg[1])
    assert np.isinf(result.altitude_m[0])


def test_imu_scaling_matches_existing_protocol_math_for_every_model_and_axis() -> None:
    """Fixed model-specific scaling vectors detect changes in every axis without a legacy dependency."""
    models = [31, 41, 61]
    source = native_imu(*models)
    result = qualified_imu(source)
    # Fixed reference values keep the array adapter independent of its scaling implementation.
    expected_acceleration = [
        [-0.00024214386940002441, -39999.99998137355, -40000.0],
        [-3.8905776977539066e-07, -64.26886141007249, -64.26886144000001],
        [-7.781155395507812e-07, -128.53772282014498, -128.53772288000002],
    ]
    expected_angular_velocity = [
        [2.6917692658515736e-05, 2.2236354804860824e-05, 1.9895685878033373e-05],
        [4.900216405745798e-08, 4.048004856920442e-08, 3.621899082507764e-08],
        [9.280703608957182e-08, 7.66666819870376e-08, 6.859650493577048e-08],
    ]
    np.testing.assert_allclose(result.linear_acceleration_m_s2, expected_acceleration, rtol=1e-15)
    np.testing.assert_allclose(result.angular_velocity_rad_s, expected_angular_velocity, rtol=1e-15)
    assert result.temperature_c is not None
    np.testing.assert_array_equal(result.temperature_valid, [False] * 3)
    assert np.isnan(result.temperature_c[0])
    assert np.isnan(result.temperature_c[2])
    assert source.negative_y_accel_count[0] == 2147483647
    np.testing.assert_array_equal(result.sensor_timestamps_ns, source.sensor_timestamps_ns)
    np.testing.assert_array_equal(result.align_timestamps_ns, source.align_timestamps_ns)
    assert not hasattr(result, "host_timestamps_ns")


@pytest.mark.parametrize("count", [-2147483648, 2147483647])
def test_imu_signed_count_extremes_are_scaled_before_y_sign_reversal(count: int) -> None:
    """The most negative int32 count must become a positive Y value without integer overflow."""
    counts = np.array([count], dtype=np.int32)
    source = replace(
        native_imu(31),
        z_accel_count=counts,
        negative_y_accel_count=counts,
        x_accel_count=counts,
        z_gyro_count=counts,
        negative_y_gyro_count=counts,
        x_gyro_count=counts,
    )
    result = qualified_imu(source)
    fraction = count / -2147483648
    np.testing.assert_allclose(
        result.linear_acceleration_m_s2, np.array([[-40000, 40000, -40000]]) * fraction, rtol=1e-15
    )
    np.testing.assert_allclose(
        result.angular_velocity_rad_s, np.array([[-800, 800, -800]]) * np.pi * fraction, rtol=1e-15
    )
    assert result.linear_acceleration_m_s2.dtype == np.float64
    assert result.angular_velocity_rad_s.dtype == np.float64
    assert source.negative_y_accel_count[0] == count
    assert source.negative_y_gyro_count[0] == count


@pytest.mark.parametrize("bit", list(range(9, 16)))
def test_g320_axis_freshness_and_temperature_preserve_reference_values(bit: int) -> None:
    """Each individual freshness bit selects the documented measurement axis or temperature."""
    source = native_imu(41)
    status = ((-8594 & 0xFFFF) << 16) | (1 << bit)
    source = replace(source, imu_info=np.array([0], dtype=np.uint8), imu_status=np.array([status], dtype=np.uint32))
    result = qualified_imu(source)
    expected = {
        9: ([False, False, True], [False, False, False], False),
        10: ([False, True, False], [False, False, False], False),
        11: ([True, False, False], [False, False, False], False),
        12: ([False, False, False], [False, False, True], False),
        13: ([False, False, False], [False, True, False], False),
        14: ([False, False, False], [True, False, False], False),
        15: ([False, False, False], [False, False, False], True),
    }
    acceleration_valid, angular_valid, temperature_valid = expected[bit]
    np.testing.assert_array_equal(result.linear_acceleration_valid[0], acceleration_valid)
    np.testing.assert_array_equal(result.angular_velocity_valid[0], angular_valid)
    assert result.temperature_c[0] == 67.57433040000001
    assert result.temperature_valid[0] == temperature_valid


@pytest.mark.parametrize("info", [0, 1])
def test_imu_general_errors_override_each_models_healthy_status(info: int) -> None:
    """The common IMU error flag invalidates otherwise healthy model-specific measurements."""
    source = native_imu(31, 41, 61)
    source = replace(
        source, imu_info=np.full(3, info, dtype=np.uint8), imu_status=np.array([0, 0xFE00, 0xFE00], dtype=np.uint32)
    )
    result = qualified_imu(source)
    expected = [info == 0] * 3
    np.testing.assert_array_equal(result.linear_acceleration_valid, np.repeat(np.array(expected)[:, None], 3, axis=1))
    np.testing.assert_array_equal(result.angular_velocity_valid, result.linear_acceleration_valid)


@pytest.mark.parametrize("model", [31, 41, 61])
@pytest.mark.parametrize("bit", range(32))
def test_imu_model_status_bits_qualify_only_the_documented_measurements(model: int, bit: int) -> None:
    """Exercise every status bit independently, including reserved bits and temperature words."""
    status = (0 if model == 31 else 0xFE00) ^ (1 << bit)
    source = replace(
        native_imu(model), imu_info=np.array([0], dtype=np.uint8), imu_status=np.array([status], dtype=np.uint32)
    )
    result = qualified_imu(source)
    acceleration_valid = [True] * 3
    angular_valid = [True] * 3
    if model == 31:
        # OEM7 manual v16, Table 245: global faults and separate XYZ self-test failures.
        if bit in {0, 3, 4, 5, 6, 7}:
            acceleration_valid = [False] * 3
            angular_valid = [False] * 3
        elif bit in {8, 9, 10}:
            angular_valid[bit - 8] = False
        elif bit in {11, 12, 13}:
            acceleration_valid[bit - 11] = False
    # RAWIMUSX's G320N/G370N tables: shared freshness positions, distinct fault masks.
    elif bit in ({0} if model == 41 else {0, 1, 8}):
        acceleration_valid = [False] * 3
        angular_valid = [False] * 3
    elif bit in {9, 10, 11}:
        acceleration_valid[11 - bit] = False
    elif bit in {12, 13, 14}:
        angular_valid[14 - bit] = False
    np.testing.assert_array_equal(result.linear_acceleration_valid[0], acceleration_valid)
    np.testing.assert_array_equal(result.angular_velocity_valid[0], angular_valid)
    if model == 41:
        np.testing.assert_array_equal(result.temperature_valid, [bit not in {0, 15}])
    else:
        assert result.temperature_c is None
        assert result.temperature_valid is None
    assert source.imu_status[0] == status
    np.testing.assert_array_equal(result.sensor_timestamps_ns, source.sensor_timestamps_ns)
    np.testing.assert_array_equal(result.align_timestamps_ns, source.align_timestamps_ns)
    assert result.clock == source.clock


@pytest.mark.parametrize("composed", [False, True])
def test_mixed_imu_health_preserves_measurements_rows_and_distinct_alignment(*, composed: bool) -> None:
    """Failed rows remain scaled and associated with their original clock and timestamps."""
    source = native_imu(31, 41, 61, 61)
    statuses = np.array([0, 0xFE00, 0xFE02, 0xF600], dtype=np.uint32)
    source = replace(
        source,
        imu_info=np.zeros(4, dtype=np.uint8),
        imu_status=statuses,
        sensor_timestamps_ns=np.array([30, 20, 20, 10], dtype=np.int64),
        align_timestamps_ns=np.array([31, 21, 21, 11], dtype=np.int64),
    )
    if composed:
        decoder = NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS])
        with patch.object(decoder, "batch", return_value=source):
            result = BatchConversionDecoder(decoder, qualified_imu).batch([], time_axis=AXIS)
    else:
        result = qualified_imu(source)
    np.testing.assert_array_equal(
        result.linear_acceleration_valid, [[True] * 3, [True] * 3, [False] * 3, [False, True, True]]
    )
    np.testing.assert_array_equal(result.angular_velocity_valid, [[True] * 3, [True] * 3, [False] * 3, [True] * 3])
    np.testing.assert_array_equal(result.linear_acceleration_m_s2[2], result.linear_acceleration_m_s2[3])
    np.testing.assert_array_equal(result.angular_velocity_rad_s[2], result.angular_velocity_rad_s[3])
    np.testing.assert_array_equal(result.sensor_timestamps_ns, source.sensor_timestamps_ns)
    np.testing.assert_array_equal(result.align_timestamps_ns, source.align_timestamps_ns)
    assert result.clock == source.clock
    assert result.linear_acceleration_m_s2.shape == result.angular_velocity_rad_s.shape == (len(source), 3)
    np.testing.assert_array_equal(source.imu_status, statuses)
    assert not hasattr(result, "imu_status")


def test_unsupported_imu_model_fails_and_source_timestamp_order_is_preserved() -> None:
    """A derived representation cannot silently drop unsupported models or reorder time."""
    with pytest.raises(ValueError, match="native counts remain readable"):
        qualified_imu(native_imu(255))
    source = native_imu(31, 31)
    reverse = source.sensor_timestamps_ns[::-1]
    changed = replace(source, sensor_timestamps_ns=reverse, align_timestamps_ns=reverse)
    assert len(changed) == 2
    result = qualified_imu(changed)
    np.testing.assert_array_equal(result.sensor_timestamps_ns, reverse)
    np.testing.assert_array_equal(result.align_timestamps_ns, reverse)
    np.testing.assert_array_equal(result.linear_acceleration_m_s2, qualified_imu(source).linear_acceleration_m_s2)
    empty_decoder = NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS])
    empty = qualified_imu(empty_decoder.batch([], time_axis=AXIS))
    assert empty.linear_acceleration_m_s2.shape == (0, 3)
    assert empty.temperature_c is None


@dataclass
class Packets:
    """Replay two packets for independently composed sensors."""

    records: list[bytes]

    def scan(self) -> Iterator[Packet]:
        """Yield original packets in source order."""
        for i, data in enumerate(self.records):
            yield Packet(data, METADATA, {}, i)


def test_derived_sensors_compose_with_bounded_batch_reads() -> None:
    """Changing representation needs no new sensor class, container or clock transform."""
    gps = Sensor(
        packets=Packets([bestpos_packet(ms=1000), bestpos_packet(ms=1010)]),
        decoder=BatchConversionDecoder(
            NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=[AXIS]),
            lambda batch: batch.to_gps(position_valid=batch.position_validity()),
        ),
        time_axis=AXIS,
    )
    imu = Sensor(
        packets=Packets([rawimusx_packet(ms=1000, imu_info=1), rawimusx_packet(ms=1010, imu_info=1)]),
        decoder=BatchConversionDecoder(
            NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS]),
            qualified_imu,
        ),
        time_axis=AXIS,
    )
    with closing(gps.iter_batches(1)) as gps_batches, closing(imu.iter_batches(1)) as imu_batches:
        assert len(list(gps_batches)) == 2
        assert len(list(imu_batches)) == 2


@pytest.mark.parametrize("composed", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_encrypted_imu_remains_readable_but_rejects_both_conversion_paths(*, composed: bool, mixed: bool) -> None:
    """One encrypted record prevents scaling the batch without hiding its protocol fields."""
    records = [rawimusx_packet(ms=1000, imu_info=0)] if mixed else []
    records.append(rawimusx_packet(ms=1010, imu_info=2))
    protocol_decoder = NovatelEdieDecoder(data_type=NovatelRawimusxData, time_axes=[AXIS])
    source = protocol_decoder.batch(list(protocol_decoder.decode(Packets(records).scan())), time_axis=AXIS)
    np.testing.assert_array_equal(source.imu_info, [0, 2] if mixed else [2])
    np.testing.assert_array_equal(source.x_accel_count, [-13] * len(records))
    with pytest.raises(ValueError, match="Encrypted RAWIMUSX measurements cannot be scaled"):
        qualified_imu(source)

    decoder = (
        BatchConversionDecoder(protocol_decoder, qualified_imu)
        if composed
        else NovatelImuDecoder(axes_frame="imu", time_axes=[AXIS])
    )
    sensor = Sensor(packets=Packets(records), decoder=decoder, time_axis=AXIS)
    with (
        closing(sensor.iter_batches(batch_size=len(records))) as batches,
        pytest.raises(ValueError, match="Encrypted RAWIMUSX measurements cannot be scaled"),
    ):
        next(batches)
