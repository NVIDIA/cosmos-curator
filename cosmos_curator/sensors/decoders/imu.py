# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapped IMU observations and IMU batch construction."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.data.imu import ImuData

_VECTOR_COLUMNS = 3


REQUIRED_IMU_MAPPING_FIELDS = frozenset({"sensor_timestamp_ns", "angular_velocity_rad_s", "linear_acceleration_m_s2"})


@dataclass(frozen=True)
class DecodedImuSample:
    """Decoded IMU protobuf fields normalized for ``ImuData`` construction."""

    sensor_timestamp_ns: int
    align_timestamp_ns: int
    angular_velocity_rad_s: tuple[float, float, float]
    linear_acceleration_m_s2: tuple[float, float, float]
    angular_velocity_valid: tuple[bool, bool, bool] = (True, True, True)
    linear_acceleration_valid: tuple[bool, bool, bool] = (True, True, True)
    angular_velocity_bias_rad_s: tuple[float, float, float] | None = None
    linear_acceleration_bias_m_s2: tuple[float, float, float] | None = None
    angular_velocity_bias_valid: tuple[bool, bool, bool] | None = None
    linear_acceleration_bias_valid: tuple[bool, bool, bool] | None = None
    host_timestamp_ns: int | None = None
    sequence_counter: int | None = None
    temperature_c: float | None = None
    temperature_valid: bool | None = None


def _imu_data_from_samples(  # noqa: C901, PLR0913
    samples: list[DecodedImuSample],
    *,
    host: bool,
    sequence: bool,
    temperature: bool,
    angular_velocity_bias: bool,
    linear_acceleration_bias: bool,
) -> ImuData:
    """Build an ``ImuData`` batch from decoded IMU samples."""
    align = np.array([sample.align_timestamp_ns for sample in samples], dtype=np.int64)
    if np.any(align[1:] <= align[:-1]):
        msg = "IMU samples require strictly increasing align_timestamp_ns"
        raise ValueError(msg)
    seq_values = [sample.sequence_counter for sample in samples]
    if sequence and any(v is None or int(v) < 0 or int(v) > int(np.iinfo(np.uint64).max) for v in seq_values):
        msg = "sequence_counter values must be present and fit uint64"
        raise ValueError(msg)
    host_values = [sample.host_timestamp_ns for sample in samples]
    if host and any(v is None for v in host_values):
        msg = "host_timestamp_ns must be present for every IMU sample"
        raise ValueError(msg)
    temperature_array: npt.NDArray[np.float64] | None = None
    temperature_valid_array: npt.NDArray[np.bool_] | None = None
    if temperature:
        temperature_values = [sample.temperature_c for sample in samples]
        if any(value is None for value in temperature_values):
            msg = "temperature_c must be present for every IMU sample"
            raise ValueError(msg)
        temperature_validity = [sample.temperature_valid for sample in samples]
        if any(value is None for value in temperature_validity):
            msg = "temperature_valid must be present for every IMU sample"
            raise ValueError(msg)
        temperature_array = np.array(temperature_values, dtype=np.float64)
        temperature_valid_array = np.array(temperature_validity, dtype=np.bool_)
    angular_velocity_bias_array: npt.NDArray[np.float64] | None = None
    angular_velocity_bias_valid_array: npt.NDArray[np.bool_] | None = None
    if angular_velocity_bias:
        angular_velocity_bias_values = [sample.angular_velocity_bias_rad_s for sample in samples]
        angular_velocity_bias_validity = [sample.angular_velocity_bias_valid for sample in samples]
        if any(value is None for value in angular_velocity_bias_values) or any(
            value is None for value in angular_velocity_bias_validity
        ):
            msg = "angular velocity bias and validity must be present for every IMU sample"
            raise ValueError(msg)
        angular_velocity_bias_array = np.array(angular_velocity_bias_values, dtype=np.float64)
        angular_velocity_bias_valid_array = np.array(angular_velocity_bias_validity, dtype=np.bool_)
    linear_acceleration_bias_array: npt.NDArray[np.float64] | None = None
    linear_acceleration_bias_valid_array: npt.NDArray[np.bool_] | None = None
    if linear_acceleration_bias:
        linear_acceleration_bias_values = [sample.linear_acceleration_bias_m_s2 for sample in samples]
        linear_acceleration_bias_validity = [sample.linear_acceleration_bias_valid for sample in samples]
        if any(value is None for value in linear_acceleration_bias_values) or any(
            value is None for value in linear_acceleration_bias_validity
        ):
            msg = "linear acceleration bias and validity must be present for every IMU sample"
            raise ValueError(msg)
        linear_acceleration_bias_array = np.array(linear_acceleration_bias_values, dtype=np.float64)
        linear_acceleration_bias_valid_array = np.array(linear_acceleration_bias_validity, dtype=np.bool_)
    return ImuData(
        align_timestamps_ns=align,
        sensor_timestamps_ns=np.array([sample.sensor_timestamp_ns for sample in samples], dtype=np.int64),
        angular_velocity_rad_s=np.array([sample.angular_velocity_rad_s for sample in samples], dtype=np.float64),
        linear_acceleration_m_s2=np.array([sample.linear_acceleration_m_s2 for sample in samples], dtype=np.float64),
        angular_velocity_valid=np.array([sample.angular_velocity_valid for sample in samples], dtype=np.bool_),
        linear_acceleration_valid=np.array([sample.linear_acceleration_valid for sample in samples], dtype=np.bool_),
        angular_velocity_bias_rad_s=angular_velocity_bias_array,
        linear_acceleration_bias_m_s2=linear_acceleration_bias_array,
        angular_velocity_bias_valid=angular_velocity_bias_valid_array,
        linear_acceleration_bias_valid=linear_acceleration_bias_valid_array,
        host_timestamps_ns=np.array(host_values, dtype=np.int64) if host else None,
        sequence_counter=np.array(seq_values, dtype=np.uint64) if sequence else None,
        temperature_c=temperature_array,
        temperature_valid=temperature_valid_array,
    )


def _empty_imu_data(
    *,
    host: bool,
    sequence: bool,
    temperature: bool,
    angular_velocity_bias: bool,
    linear_acceleration_bias: bool,
) -> ImuData:
    """Build an empty IMU observation batch."""
    empty_ts = np.empty(0, dtype=np.int64)
    return ImuData(
        align_timestamps_ns=empty_ts,
        sensor_timestamps_ns=empty_ts,
        angular_velocity_rad_s=np.empty((0, _VECTOR_COLUMNS), dtype=np.float64),
        linear_acceleration_m_s2=np.empty((0, _VECTOR_COLUMNS), dtype=np.float64),
        angular_velocity_valid=np.empty((0, _VECTOR_COLUMNS), dtype=np.bool_),
        linear_acceleration_valid=np.empty((0, _VECTOR_COLUMNS), dtype=np.bool_),
        angular_velocity_bias_rad_s=(
            np.empty((0, _VECTOR_COLUMNS), dtype=np.float64) if angular_velocity_bias else None
        ),
        linear_acceleration_bias_m_s2=(
            np.empty((0, _VECTOR_COLUMNS), dtype=np.float64) if linear_acceleration_bias else None
        ),
        angular_velocity_bias_valid=(np.empty((0, _VECTOR_COLUMNS), dtype=np.bool_) if angular_velocity_bias else None),
        linear_acceleration_bias_valid=(
            np.empty((0, _VECTOR_COLUMNS), dtype=np.bool_) if linear_acceleration_bias else None
        ),
        host_timestamps_ns=np.empty(0, dtype=np.int64) if host else None,
        sequence_counter=np.empty(0, dtype=np.uint64) if sequence else None,
        temperature_c=np.empty(0, dtype=np.float64) if temperature else None,
        temperature_valid=np.empty(0, dtype=np.bool_) if temperature else None,
    )
