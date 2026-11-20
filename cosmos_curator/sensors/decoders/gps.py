# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapped GPS observations and GPS batch construction."""

from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any, SupportsInt

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.data.gps import GpsData

_VECTOR_COLUMNS = 3


REQUIRED_GPS_MAPPING_FIELDS = frozenset(
    {
        "sensor_timestamp_ns",
        "latitude_deg",
        "longitude_deg",
        "altitude_m",
    }
)


@dataclass(frozen=True)
class DecodedGpsSample:
    """Decoded GPS protobuf fields normalized for ``GpsData`` construction."""

    sensor_timestamp_ns: int
    align_timestamp_ns: int
    latitude_deg: float
    longitude_deg: float
    altitude_m: float
    position_valid: tuple[bool, bool, bool] = (True, True, True)
    host_timestamp_ns: int | None = None
    hdop: float = 0.0
    vdop: float = 0.0
    pdop: float = 0.0
    horizontal_accuracy_m: float = 0.0
    vertical_accuracy_m: float = 0.0
    satellites_used: int = 0
    hdop_valid: bool = False
    vdop_valid: bool = False
    pdop_valid: bool = False
    horizontal_accuracy_m_valid: bool = False
    vertical_accuracy_m_valid: bool = False
    satellites_used_valid: bool = False


def _coerce_uint32(value: SupportsInt) -> int:
    if isinstance(value, (bool, np.bool_)):
        msg = "uint32 GPS scalar value must not be bool"
        raise TypeError(msg)
    result = int(value)
    uint32_max = int(np.iinfo(np.uint32).max)
    if result < 0 or result > uint32_max:
        msg = f"value out of uint32 range: {result}"
        raise ValueError(msg)
    return result


def _optional_scalar_arrays(
    samples: list[DecodedGpsSample],
    field_names: tuple[str, str],
    *,
    coerce: Callable[..., Any],
    dtype: npt.DTypeLike,
    is_mapped: bool,
) -> tuple[npt.NDArray[Any] | None, npt.NDArray[np.bool_] | None]:
    """Return mapped optional values and their validity mask.

    Unmapped values are absent. Mapped values retain an array even when every
    row is invalid, preserving source values so consumers can rely on a stable
    batch schema and use the validity mask to identify usable measurements.
    """
    value_name, validity_name = field_names
    validity = np.array([bool(getattr(sample, validity_name)) for sample in samples], dtype=np.bool_)
    if not is_mapped:
        return None, None
    values = [coerce(getattr(sample, value_name)) for sample in samples]
    return np.array(values, dtype=dtype), validity


def _optional_int64_array(
    samples: list[DecodedGpsSample],
    value_name: str,
) -> npt.NDArray[np.int64] | None:
    """Return an optional int64 array only when every row carries the field."""
    source_values = [getattr(sample, value_name) for sample in samples]
    if all(value is None for value in source_values):
        return None
    if any(value is None for value in source_values):
        msg = f"{value_name} must be present for every GPS sample or omitted for every GPS sample"
        raise ValueError(msg)
    return np.array([int(value) for value in source_values], dtype=np.int64)


def _gps_data_from_samples(
    samples: list[DecodedGpsSample],
    mapped_optional_scalar_names: Collection[str],
) -> GpsData:
    """Build a ``GpsData`` batch from decoded GPS samples, keeping their values and order as decoded."""
    align_timestamps_ns = np.array([sample.align_timestamp_ns for sample in samples], dtype=np.int64)
    sensor_timestamps_ns = np.array([sample.sensor_timestamp_ns for sample in samples], dtype=np.int64)
    hdop, hdop_valid = _optional_scalar_arrays(
        samples,
        ("hdop", "hdop_valid"),
        coerce=float,
        dtype=np.float64,
        is_mapped="hdop" in mapped_optional_scalar_names,
    )
    vdop, vdop_valid = _optional_scalar_arrays(
        samples,
        ("vdop", "vdop_valid"),
        coerce=float,
        dtype=np.float64,
        is_mapped="vdop" in mapped_optional_scalar_names,
    )
    pdop, pdop_valid = _optional_scalar_arrays(
        samples,
        ("pdop", "pdop_valid"),
        coerce=float,
        dtype=np.float64,
        is_mapped="pdop" in mapped_optional_scalar_names,
    )
    horizontal_accuracy_m, horizontal_accuracy_m_valid = _optional_scalar_arrays(
        samples,
        ("horizontal_accuracy_m", "horizontal_accuracy_m_valid"),
        coerce=float,
        dtype=np.float64,
        is_mapped="horizontal_accuracy_m" in mapped_optional_scalar_names,
    )
    vertical_accuracy_m, vertical_accuracy_m_valid = _optional_scalar_arrays(
        samples,
        ("vertical_accuracy_m", "vertical_accuracy_m_valid"),
        coerce=float,
        dtype=np.float64,
        is_mapped="vertical_accuracy_m" in mapped_optional_scalar_names,
    )
    satellites_used, satellites_used_valid = _optional_scalar_arrays(
        samples,
        ("satellites_used", "satellites_used_valid"),
        coerce=_coerce_uint32,
        dtype=np.uint32,
        is_mapped="satellites_used" in mapped_optional_scalar_names,
    )

    return GpsData(
        align_timestamps_ns=align_timestamps_ns,
        sensor_timestamps_ns=sensor_timestamps_ns,
        latitude_deg=np.array([sample.latitude_deg for sample in samples], dtype=np.float64),
        longitude_deg=np.array([sample.longitude_deg for sample in samples], dtype=np.float64),
        altitude_m=np.array([sample.altitude_m for sample in samples], dtype=np.float64),
        position_valid=np.array([sample.position_valid for sample in samples], dtype=np.bool_),
        satellites_used=satellites_used,
        satellites_used_valid=satellites_used_valid,
        horizontal_accuracy_m=horizontal_accuracy_m,
        horizontal_accuracy_m_valid=horizontal_accuracy_m_valid,
        vertical_accuracy_m=vertical_accuracy_m,
        vertical_accuracy_m_valid=vertical_accuracy_m_valid,
        hdop=hdop,
        hdop_valid=hdop_valid,
        vdop=vdop,
        vdop_valid=vdop_valid,
        pdop=pdop,
        pdop_valid=pdop_valid,
        host_timestamps_ns=_optional_int64_array(samples, "host_timestamp_ns"),
    )


def _empty_gps_data(
    *,
    include_host_timestamps: bool,
    mapped_optional_scalar_names: Collection[str],
) -> GpsData:
    """Build an empty GPS observation batch."""
    empty_ts = np.empty(0, dtype=np.int64)
    host_timestamps_ns = np.empty(0, dtype=np.int64) if include_host_timestamps else None
    empty_float = np.empty(0, dtype=np.float64)
    empty_bool = np.empty(0, dtype=np.bool_)
    empty_uint32 = np.empty(0, dtype=np.uint32)
    return GpsData(
        align_timestamps_ns=empty_ts,
        sensor_timestamps_ns=empty_ts,
        latitude_deg=np.empty(0, dtype=np.float64),
        longitude_deg=np.empty(0, dtype=np.float64),
        altitude_m=np.empty(0, dtype=np.float64),
        position_valid=np.empty((0, _VECTOR_COLUMNS), dtype=np.bool_),
        satellites_used=empty_uint32 if "satellites_used" in mapped_optional_scalar_names else None,
        satellites_used_valid=empty_bool if "satellites_used" in mapped_optional_scalar_names else None,
        horizontal_accuracy_m=empty_float if "horizontal_accuracy_m" in mapped_optional_scalar_names else None,
        horizontal_accuracy_m_valid=empty_bool if "horizontal_accuracy_m" in mapped_optional_scalar_names else None,
        vertical_accuracy_m=empty_float if "vertical_accuracy_m" in mapped_optional_scalar_names else None,
        vertical_accuracy_m_valid=empty_bool if "vertical_accuracy_m" in mapped_optional_scalar_names else None,
        hdop=empty_float if "hdop" in mapped_optional_scalar_names else None,
        hdop_valid=empty_bool if "hdop" in mapped_optional_scalar_names else None,
        vdop=empty_float if "vdop" in mapped_optional_scalar_names else None,
        vdop_valid=empty_bool if "vdop" in mapped_optional_scalar_names else None,
        pdop=empty_float if "pdop" in mapped_optional_scalar_names else None,
        pdop_valid=empty_bool if "pdop" in mapped_optional_scalar_names else None,
        host_timestamps_ns=host_timestamps_ns,
    )
