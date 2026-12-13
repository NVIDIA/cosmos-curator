# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""IMU receiver qualification and count conversion have independent array contracts."""

from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import numpy as np
import pytest

from cosmos_curator.sensors.data import novatel
from tests.cosmos_curator.sensors.decoders.test_novatel_views import native_imu


def test_imu_validity_is_a_read_only_named_group_and_does_not_scale_counts() -> None:
    """Health interpretation needs only receiver status, with no per-measurement objects."""
    source = replace(
        native_imu(31, 41, 61),
        imu_info=np.zeros(3, dtype=np.uint8),
        imu_status=np.array([0, 0xFE00, 0xFA00], dtype=np.uint32),
    )
    with patch.object(novatel, "_imu_scaling_factors", side_effect=AssertionError("qualification must not scale")):
        quality = source.imu_validity()
    assert isinstance(quality, novatel.NovatelImuValidity)
    np.testing.assert_array_equal(quality.linear_acceleration_valid, [[True] * 3, [True] * 3, [True, False, True]])
    np.testing.assert_array_equal(quality.angular_velocity_valid, np.ones((3, 3), dtype=np.bool_))
    np.testing.assert_array_equal(quality.temperature_valid, [False, True, False])
    assert not quality.linear_acceleration_valid.flags.writeable
    assert not quality.angular_velocity_valid.flags.writeable
    assert not quality.temperature_valid.flags.writeable
    with pytest.raises(FrozenInstanceError):
        quality.temperature_valid = None
    np.testing.assert_array_equal(source.imu_status, [0, 0xFE00, 0xFA00])


def test_count_conversion_uses_explicit_declarations_without_reapplying_receiver_policy() -> None:
    """A caller can override quality independently, while conversion preserves values, rows and clocks."""
    source = native_imu(31, 41, 61)
    source = replace(source, align_timestamps_ns=source.sensor_timestamps_ns + 7)
    acceleration = np.array([[True, False, True], [False, True, False], [True] * 3])
    angular = ~acceleration
    temperature = np.array([True, False, True])
    with pytest.raises(TypeError, match="linear_acceleration_valid"):
        source.to_imu(axes_frame="imu")
    with patch.object(
        novatel.NovatelRawimusxData, "imu_validity", side_effect=AssertionError("conversion must not qualify")
    ):
        result = source.to_imu(
            axes_frame="imu",
            linear_acceleration_valid=acceleration,
            angular_velocity_valid=angular,
            temperature_valid=temperature,
        )
    np.testing.assert_array_equal(result.linear_acceleration_valid, acceleration)
    np.testing.assert_array_equal(result.angular_velocity_valid, angular)
    np.testing.assert_array_equal(result.temperature_valid, [False] * 3)
    np.testing.assert_array_equal(result.sensor_timestamps_ns, source.sensor_timestamps_ns)
    np.testing.assert_array_equal(result.align_timestamps_ns, source.align_timestamps_ns)
    assert np.shares_memory(result.sensor_timestamps_ns, source.sensor_timestamps_ns)
    assert np.shares_memory(result.align_timestamps_ns, source.align_timestamps_ns)
    assert result.clock == source.clock
    assert result.linear_acceleration_m_s2.shape == (3, 3)
    assert acceleration.flags.writeable
    assert angular.flags.writeable
    assert temperature.flags.writeable


@pytest.mark.parametrize("field", ["linear_acceleration_valid", "angular_velocity_valid"])
@pytest.mark.parametrize(
    "value",
    [
        True,
        [[True] * 3] * 2,
        np.ones((3, 3), dtype=np.int64),
        np.ones((3, 1), dtype=np.bool_),
        np.ones((2, 3), dtype=np.bool_),
    ],
)
def test_imu_declarations_require_exact_boolean_matrix_shapes(field: str, value: object) -> None:
    """Broadcasting and dtype coercion cannot invent per-axis qualification."""
    settings = {
        "linear_acceleration_valid": np.ones((3, 3), dtype=np.bool_),
        "angular_velocity_valid": np.ones((3, 3), dtype=np.bool_),
        "temperature_valid": np.ones(3, dtype=np.bool_),
    }
    settings[field] = value
    with pytest.raises(ValueError, match=field):
        native_imu(31, 41, 61).to_imu(axes_frame="imu", **settings)


@pytest.mark.parametrize(
    "temperature",
    [None, True, [True], np.ones(1, dtype=np.int64), np.ones((1, 1), dtype=np.bool_), np.ones(2, dtype=np.bool_)],
)
def test_supported_temperature_requires_matching_boolean_declaration(temperature: object) -> None:
    """A temperature-bearing batch needs explicit per-row declarations."""
    with pytest.raises(ValueError, match="temperature_valid"):
        native_imu(41).to_imu(
            axes_frame="imu",
            linear_acceleration_valid=np.ones((1, 3), dtype=np.bool_),
            angular_velocity_valid=np.ones((1, 3), dtype=np.bool_),
            temperature_valid=temperature,
        )


def test_absent_temperature_requires_none_and_empty_qualification_has_stable_shapes() -> None:
    """No supported temperature representation means neither temperatures nor declarations are supplied."""
    source = native_imu(31)
    assert source.imu_validity().temperature_valid is None
    with pytest.raises(ValueError, match="temperature_valid"):
        source.to_imu(
            axes_frame="imu",
            linear_acceleration_valid=np.ones((1, 3), dtype=np.bool_),
            angular_velocity_valid=np.ones((1, 3), dtype=np.bool_),
            temperature_valid=np.ones(1, dtype=np.bool_),
        )
    empty = native_imu()
    quality = empty.imu_validity()
    assert quality.linear_acceleration_valid.shape == quality.angular_velocity_valid.shape == (0, 3)
    assert quality.temperature_valid is None
    result = empty.to_imu(
        axes_frame="imu",
        linear_acceleration_valid=quality.linear_acceleration_valid,
        angular_velocity_valid=quality.angular_velocity_valid,
        temperature_valid=quality.temperature_valid,
    )
    assert result.linear_acceleration_m_s2.shape == (0, 3)
    assert result.temperature_c is None


@pytest.mark.parametrize("encrypted", [False, True])
def test_uninterpretable_models_remain_accessible_but_explicit_validity_cannot_enable_conversion(
    *, encrypted: bool
) -> None:
    """False qualification is readable; even all-true declarations cannot provide missing decoding support."""
    source = native_imu(255 if not encrypted else 31)
    source = replace(source, imu_info=np.array([2 if encrypted else 0], dtype=np.uint8))
    quality = source.imu_validity()
    np.testing.assert_array_equal(quality.linear_acceleration_valid, [[False] * 3])
    np.testing.assert_array_equal(quality.angular_velocity_valid, [[False] * 3])
    with pytest.raises(ValueError, match=r"Encrypted|unsupported RAWIMUSX"):
        source.to_imu(
            axes_frame="imu",
            linear_acceleration_valid=np.ones((1, 3), dtype=np.bool_),
            angular_velocity_valid=np.ones((1, 3), dtype=np.bool_),
            temperature_valid=None,
        )
    assert source.x_accel_count[0] == -13


def test_imu_validity_group_validates_and_borrows_boolean_arrays() -> None:
    """Qualification has one batch of arrays, not copies of receiver measurements."""
    acceleration = np.ones((2, 3), dtype=np.bool_)
    angular = np.zeros((2, 3), dtype=np.bool_)
    quality = novatel.NovatelImuValidity(acceleration, angular, None)
    assert np.shares_memory(quality.linear_acceleration_valid, acceleration)
    assert np.shares_memory(quality.angular_velocity_valid, angular)
    with pytest.raises(ValueError, match="angular_velocity_valid"):
        novatel.NovatelImuValidity(acceleration, angular[:1], None)
    with pytest.raises(ValueError, match="linear_acceleration_valid"):
        novatel.NovatelImuValidity(acceleration.astype(np.int64), angular, None)
    with pytest.raises(ValueError, match="temperature_valid"):
        novatel.NovatelImuValidity(acceleration, angular, np.ones(1, dtype=np.bool_))


def test_explicit_declarations_cannot_qualify_nonfinite_scaled_values() -> None:
    """Numerical usability remains a conversion check independently of receiver-health policy."""
    source = native_imu(31)
    with patch.object(novatel, "_imu_scaling_factors", return_value=(np.inf, np.inf, 1)):
        result = source.to_imu(
            axes_frame="imu",
            linear_acceleration_valid=np.ones((1, 3), dtype=np.bool_),
            angular_velocity_valid=np.ones((1, 3), dtype=np.bool_),
            temperature_valid=None,
        )
    assert np.isinf(result.linear_acceleration_m_s2).all()
    assert np.isinf(result.angular_velocity_rad_s).all()
    assert not result.linear_acceleration_valid.any()
    assert not result.angular_velocity_valid.any()
