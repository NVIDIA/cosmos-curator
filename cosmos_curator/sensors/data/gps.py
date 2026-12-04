# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""GPS/GNSS data structures for the Sensor Library."""

import enum
from typing import TYPE_CHECKING, Any, Protocol

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.calibration.pose import NCoreEdge, same_static_mounting, validate_static_edge
from cosmos_curator.sensors.data._arrays import as_optional_readonly_view, as_readonly_view
from cosmos_curator.sensors.data._validation import (
    bool_batch,
    float64_array,
    float64_batch,
    int64_array,
    optional_bool_array,
    optional_float64_array,
    optional_int64_array,
    optional_uint8_array,
    optional_uint32_array,
    optional_uint64_array,
)

if TYPE_CHECKING:
    AttrsAttribute = attrs.Attribute[Any]
else:
    AttrsAttribute = attrs.Attribute

_VECTOR_COLUMNS = 3
_BRACKET_NDIM = 2
_BRACKET_COLUMNS = 2
_VECTOR_BATCH_VALIDATOR = float64_batch((_VECTOR_COLUMNS,), finite=False)
_PER_AXIS_VALIDITY_VALIDATOR = bool_batch((_VECTOR_COLUMNS,))
_OPTIONAL_COVARIANCE_VALIDATOR = attrs.validators.optional(
    float64_batch((_VECTOR_COLUMNS, _VECTOR_COLUMNS), finite=False)
)
_OPTIONAL_VECTOR_BATCH_VALIDATOR = attrs.validators.optional(_VECTOR_BATCH_VALIDATOR)
_OPTIONAL_PER_AXIS_VALIDITY_VALIDATOR = attrs.validators.optional(_PER_AXIS_VALIDITY_VALIDATOR)
_SCALAR_VALIDITY_PAIRS = (
    ("satellites_used", "satellites_used_valid"),
    ("horizontal_accuracy_m", "horizontal_accuracy_m_valid"),
    ("vertical_accuracy_m", "vertical_accuracy_m_valid"),
    ("hdop", "hdop_valid"),
    ("vdop", "vdop_valid"),
    ("pdop", "pdop_valid"),
)


class GpsFixType(enum.IntEnum):
    """Normalized GPS/GNSS fix type values stored in ``GpsData.fix_type``."""

    NO_FIX_OR_UNKNOWN = 0
    FIX_2D = 2
    FIX_3D = 3
    DIFFERENTIAL = 4
    RTK_FLOAT = 5
    RTK_FIXED = 6
    EXTRAPOLATED = 8


class _HasGpsBatchFields(Protocol):
    align_timestamps_ns: npt.NDArray[np.int64]
    sensor_timestamps_ns: npt.NDArray[np.int64]
    latitude_deg: npt.NDArray[np.float64]
    longitude_deg: npt.NDArray[np.float64]
    altitude_m: npt.NDArray[np.float64]
    position_valid: npt.NDArray[np.bool_]
    position_covariance_enu_m2: npt.NDArray[np.float64] | None
    velocity_enu_m_s: npt.NDArray[np.float64] | None
    velocity_valid: npt.NDArray[np.bool_] | None
    fix_type: npt.NDArray[np.uint8] | None
    satellites_used: npt.NDArray[np.uint32] | None
    satellites_used_valid: npt.NDArray[np.bool_] | None
    horizontal_accuracy_m: npt.NDArray[np.float64] | None
    horizontal_accuracy_m_valid: npt.NDArray[np.bool_] | None
    vertical_accuracy_m: npt.NDArray[np.float64] | None
    vertical_accuracy_m_valid: npt.NDArray[np.bool_] | None
    hdop: npt.NDArray[np.float64] | None
    hdop_valid: npt.NDArray[np.bool_] | None
    vdop: npt.NDArray[np.float64] | None
    vdop_valid: npt.NDArray[np.bool_] | None
    pdop: npt.NDArray[np.float64] | None
    pdop_valid: npt.NDArray[np.bool_] | None
    host_timestamps_ns: npt.NDArray[np.int64] | None
    log_times_ns: npt.NDArray[np.int64] | None
    utc_timestamps_ns: npt.NDArray[np.int64] | None
    sequence_counter: npt.NDArray[np.uint64] | None
    source_bracket_timestamps_ns: npt.NDArray[np.int64] | None


def _optional_source_bracket_timestamps(
    _instance: object,
    attribute: AttrsAttribute,
    value: npt.NDArray[np.int64] | None,
) -> None:
    """Validate optional source-time interpolation bracket provenance."""
    if value is not None:
        if value.ndim != _BRACKET_NDIM or value.shape[1:] != (_BRACKET_COLUMNS,):
            msg = f"{attribute.name} must have shape (N, {_BRACKET_COLUMNS}), got shape={value.shape}"
            raise ValueError(msg)
        if value.dtype != np.int64:
            msg = f"{attribute.name} must have dtype int64, got {value.dtype}"
            raise ValueError(msg)
        if np.any(value[:, 0] > value[:, 1]):
            msg = f"{attribute.name} left bracket timestamps must be less than or equal to right bracket timestamps"
            raise ValueError(msg)


def _source_brackets_contain_alignment_timestamps(
    instance: _HasGpsBatchFields,
    _attribute: object,
    value: npt.NDArray[np.int64] | None,
) -> None:
    """Require interpolation provenance to surround each derived row's timestamp."""
    if value is None:
        return
    outside_bracket = (instance.align_timestamps_ns < value[:, 0]) | (instance.align_timestamps_ns > value[:, 1])
    if np.any(outside_bracket):
        msg = "source_bracket_timestamps_ns must contain the matching align_timestamps_ns value"
        raise ValueError(msg)


def _validity_pairs(
    instance: _HasGpsBatchFields,
    _attribute: object,
    _value: object,
) -> None:
    """Require optional measurement arrays and their validity masks to be paired."""
    for value_name, validity_name in (("velocity_enu_m_s", "velocity_valid"), *_SCALAR_VALIDITY_PAIRS):
        value = getattr(instance, value_name)
        validity = getattr(instance, validity_name)
        if (value is None) != (validity is None):
            msg = f"{value_name} and {validity_name} must be provided together or both be None"
            raise ValueError(msg)


def _batch_lengths(
    instance: _HasGpsBatchFields,
    _attribute: object,
    _value: object,
) -> None:
    """Validate the shared row-count ``N`` invariant across GPS batch arrays."""
    expected_len = len(instance.align_timestamps_ns)
    lengths = {
        "align_timestamps_ns": len(instance.align_timestamps_ns),
        "sensor_timestamps_ns": len(instance.sensor_timestamps_ns),
        "latitude_deg": len(instance.latitude_deg),
        "longitude_deg": len(instance.longitude_deg),
        "altitude_m": len(instance.altitude_m),
        "position_valid": len(instance.position_valid),
    }
    optional_fields = (
        "position_covariance_enu_m2",
        "velocity_enu_m_s",
        "velocity_valid",
        "fix_type",
        "satellites_used",
        "satellites_used_valid",
        "horizontal_accuracy_m",
        "horizontal_accuracy_m_valid",
        "vertical_accuracy_m",
        "vertical_accuracy_m_valid",
        "hdop",
        "hdop_valid",
        "vdop",
        "vdop_valid",
        "pdop",
        "pdop_valid",
        "host_timestamps_ns",
        "log_times_ns",
        "utc_timestamps_ns",
        "sequence_counter",
        "source_bracket_timestamps_ns",
    )
    for field_name in optional_fields:
        value = getattr(instance, field_name)
        if value is not None:
            lengths[field_name] = len(value)
    if any(length != expected_len for length in lengths.values()):
        length_summary = " ".join(f"{name}={length}" for name, length in lengths.items())
        msg = f"All arrays must be the same length: {length_summary}"
        raise ValueError(msg)


@attrs.define(hash=False, frozen=True)
class GpsData:
    """GPS/GNSS samples in WGS-84 coordinates.

    Validates dtypes, shapes, shared row counts, value/validity pairing,
    and interpolation bracket consistency. Measurement quality and timestamp
    ordering are checked by consumers.
    """

    __hash__ = None  # type: ignore[assignment]

    align_timestamps_ns: npt.NDArray[np.int64] = attrs.field(
        converter=as_readonly_view,
        validator=int64_array,
    )
    sensor_timestamps_ns: npt.NDArray[np.int64] = attrs.field(
        converter=as_readonly_view,
        validator=int64_array,
    )
    latitude_deg: npt.NDArray[np.float64] = attrs.field(
        converter=as_readonly_view,
        validator=float64_array,
    )
    longitude_deg: npt.NDArray[np.float64] = attrs.field(
        converter=as_readonly_view,
        validator=float64_array,
    )
    altitude_m: npt.NDArray[np.float64] = attrs.field(
        converter=as_readonly_view,
        validator=float64_array,
    )
    position_valid: npt.NDArray[np.bool_] = attrs.field(
        converter=as_readonly_view,
        validator=_PER_AXIS_VALIDITY_VALIDATOR,
    )

    position_covariance_enu_m2: npt.NDArray[np.float64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=_OPTIONAL_COVARIANCE_VALIDATOR,
    )
    velocity_enu_m_s: npt.NDArray[np.float64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=_OPTIONAL_VECTOR_BATCH_VALIDATOR,
    )
    velocity_valid: npt.NDArray[np.bool_] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=_OPTIONAL_PER_AXIS_VALIDITY_VALIDATOR,
    )
    fix_type: npt.NDArray[np.uint8] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_uint8_array,
    )
    satellites_used: npt.NDArray[np.uint32] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_uint32_array,
    )
    satellites_used_valid: npt.NDArray[np.bool_] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_bool_array,
    )
    horizontal_accuracy_m: npt.NDArray[np.float64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_float64_array,
    )
    horizontal_accuracy_m_valid: npt.NDArray[np.bool_] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_bool_array,
    )
    vertical_accuracy_m: npt.NDArray[np.float64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_float64_array,
    )
    vertical_accuracy_m_valid: npt.NDArray[np.bool_] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_bool_array,
    )
    hdop: npt.NDArray[np.float64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_float64_array,
    )
    hdop_valid: npt.NDArray[np.bool_] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_bool_array,
    )
    vdop: npt.NDArray[np.float64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_float64_array,
    )
    vdop_valid: npt.NDArray[np.bool_] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_bool_array,
    )
    pdop: npt.NDArray[np.float64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_float64_array,
    )
    pdop_valid: npt.NDArray[np.bool_] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_bool_array,
    )
    host_timestamps_ns: npt.NDArray[np.int64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_int64_array,
    )
    log_times_ns: npt.NDArray[np.int64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_int64_array,
    )
    utc_timestamps_ns: npt.NDArray[np.int64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_int64_array,
    )
    sequence_counter: npt.NDArray[np.uint64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_uint64_array,
    )
    # This field is final so cross-field validators run after attrs has set and
    # structurally validated every required and optional GPS/GNSS array.
    source_bracket_timestamps_ns: npt.NDArray[np.int64] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=attrs.validators.and_(
            _optional_source_bracket_timestamps,
            _validity_pairs,
            _batch_lengths,
            _source_brackets_contain_alignment_timestamps,
        ),
    )

    # Caller-selected mounting metadata.
    extrinsics: NCoreEdge | None = attrs.field(
        default=None,
        converter=validate_static_edge,
        repr=False,
        eq=attrs.cmp_using(eq=same_static_mounting, require_same_type=False),
    )
