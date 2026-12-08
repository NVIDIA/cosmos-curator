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
"""LiDAR data structures for cosmos_curator.sensors package."""

from typing import Protocol

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.calibration.pose import NCoreEdge, same_static_mounting, validate_static_edge
from cosmos_curator.sensors.data._arrays import as_optional_readonly_view, as_readonly_view
from cosmos_curator.sensors.data._validation import (
    AttrsAttribute,
    dtype_array,
    int64_array,
    nonempty_str,
    optional_bool_array,
    optional_finite_float32_vector,
    optional_nonempty_str,
    optional_uint8_array,
    optional_uint16_array,
    require_batch_shape,
    require_finite_or_marked_invalid,
)

_REFERENCE_FRAME_UNCOMPENSATED = frozenset({"sensor", "rig"})
_REFERENCE_FRAME_COMPENSATED = frozenset({"lidar", "rig", "world", "map", "odom"})


class _HasLidarBatchFields(Protocol):
    align_timestamps_ns: npt.NDArray[np.int64]
    sensor_timestamps_ns: npt.NDArray[np.int64]
    points_xyz: npt.NDArray[np.float32]
    points_timestamps_ns: npt.NDArray[np.int64]
    metadata: "LidarMetadata"
    points_intensity: npt.NDArray[np.float32] | None
    points_ring: npt.NDArray[np.uint16] | None
    points_return_index: npt.NDArray[np.uint8] | None
    points_reflectivity: npt.NDArray[np.uint16] | None
    points_ambient: npt.NDArray[np.uint16] | None
    points_validity: npt.NDArray[np.bool_] | None
    points_radial_velocity: npt.NDArray[np.float32] | None
    points_sweep_index: npt.NDArray[np.uint16] | None
    points_align_index: npt.NDArray[np.uint16] | None


def _point_coordinates_shape(_instance: object, attribute: AttrsAttribute, values: npt.NDArray[np.float32]) -> None:
    """Check XYZ layout and dtype before validity-aware value checks."""
    require_batch_shape(attribute.name, values, (3,))
    if values.dtype != np.float32:
        msg = f"{attribute.name} must have dtype float32, got {values.dtype}"
        raise ValueError(msg)


def _point_value_finiteness(instance: _HasLidarBatchFields, _attribute: object, _value: object) -> None:
    """Permit nonfinite coordinates and velocity only for explicitly invalid points."""
    validity = instance.points_validity
    xyz_validity = None if validity is None else np.broadcast_to(validity[:, None], instance.points_xyz.shape)
    require_finite_or_marked_invalid("points_xyz", instance.points_xyz, xyz_validity)
    if instance.points_radial_velocity is not None:
        require_finite_or_marked_invalid("points_radial_velocity", instance.points_radial_velocity, validity)


def _metadata_cross_fields(
    instance: "LidarMetadata",
    _attribute: object,
    _value: object,
) -> None:
    """Validate ``motion_compensated`` / ``reference_frame`` cross-field consistency."""
    if instance.motion_compensated:
        if instance.reference_frame not in _REFERENCE_FRAME_COMPENSATED:
            msg = (
                "reference_frame must be one of "
                f"{sorted(_REFERENCE_FRAME_COMPENSATED)!r} when motion_compensated=True, "
                f"got {instance.reference_frame!r}"
            )
            raise ValueError(msg)
    elif instance.reference_frame not in _REFERENCE_FRAME_UNCOMPENSATED:
        msg = (
            "reference_frame must be one of "
            f"{sorted(_REFERENCE_FRAME_UNCOMPENSATED)!r} when motion_compensated=False, "
            f"got {instance.reference_frame!r}"
        )
        raise ValueError(msg)


def _lidar_batch_lengths(
    instance: _HasLidarBatchFields,
    _attribute: object,
    _value: object,
) -> None:
    """Validate shared row-count ``N`` and point-count ``P_total`` invariants."""
    row_len = len(instance.align_timestamps_ns)
    row_lengths = {
        "align_timestamps_ns": len(instance.align_timestamps_ns),
        "sensor_timestamps_ns": len(instance.sensor_timestamps_ns),
    }
    if any(length != row_len for length in row_lengths.values()):
        length_summary = " ".join(f"{name}={length}" for name, length in row_lengths.items())
        msg = f"All row-level arrays must be the same length: {length_summary}"
        raise ValueError(msg)

    point_len = len(instance.points_xyz)
    point_lengths = {
        "points_xyz": len(instance.points_xyz),
        "points_timestamps_ns": len(instance.points_timestamps_ns),
    }
    optional_point_fields = (
        "points_intensity",
        "points_ring",
        "points_return_index",
        "points_reflectivity",
        "points_ambient",
        "points_validity",
        "points_radial_velocity",
        "points_sweep_index",
        "points_align_index",
    )
    for field_name in optional_point_fields:
        field_value = getattr(instance, field_name)
        if field_value is not None:
            point_lengths[field_name] = len(field_value)
    if any(length != point_len for length in point_lengths.values()):
        length_summary = " ".join(f"{name}={length}" for name, length in point_lengths.items())
        msg = f"All per-point arrays must be the same length: {length_summary}"
        raise ValueError(msg)

    align_index = instance.points_align_index
    # points_align_index is uint16 (validated earlier), so entries are always >= 0.
    if align_index is not None and align_index.size and align_index.max() >= row_len:
        msg = f"points_align_index entries must satisfy v < N (N={row_len}), got max={align_index.max()}"
        raise ValueError(msg)


@attrs.define(hash=False, frozen=True)
class LidarMetadata:
    """Batch-level LiDAR metadata: motion-compensation state, reference frame, and sensor model."""

    __hash__ = None  # type: ignore[assignment]

    motion_compensated: bool = attrs.field(validator=attrs.validators.instance_of(bool))
    # reference_frame is the last-declared required field; its non-empty-string check chains with
    # _metadata_cross_fields so the motion_compensated/reference_frame invariant is enforced.
    reference_frame: str = attrs.field(
        validator=attrs.validators.and_(nonempty_str, _metadata_cross_fields),
    )

    sensor_model: str | None = attrs.field(
        default=None,
        validator=optional_nonempty_str,
    )


@attrs.define(hash=False, frozen=True)
class LidarData:
    """LiDAR points stored as structure-of-arrays batches.

    Satisfies ``SensorData`` (``cosmos_curator.sensors.data.sensor_data``).
    Has two independent batch dimensions: ``N`` (alignment rows, matched to the
    ``SensorData`` protocol timestamp arrays) and ``P_total`` (points). When
    ``metadata.motion_compensated`` is ``True`` each ``align_timestamps_ns[i]``
    also serves as the per-row motion-compensation reference instant.

    Timestamp arrays preserve supplied order, including duplicate and decreasing
    values. Data integrity and sampling algorithms assess ordering when required.
    Point arrays share the producer's point order.
    ``extrinsics`` retains the selected static sensor mounting as metadata;
    attaching it does not transform point coordinates.
    Nonfinite XYZ and radial velocity values are retained only for points marked
    invalid by ``points_validity``; without a mask all values must be finite.
    """

    __hash__ = None  # type: ignore[assignment]

    clock: str = attrs.field(kw_only=True, validator=nonempty_str)

    align_timestamps_ns: npt.NDArray[np.int64] = attrs.field(
        converter=as_readonly_view,
        validator=int64_array,
    )
    sensor_timestamps_ns: npt.NDArray[np.int64] = attrs.field(
        converter=as_readonly_view,
        validator=int64_array,
    )
    points_xyz: npt.NDArray[np.float32] = attrs.field(
        converter=as_readonly_view,
        validator=_point_coordinates_shape,
    )
    points_timestamps_ns: npt.NDArray[np.int64] = attrs.field(
        converter=as_readonly_view,
        validator=int64_array,
    )
    metadata: LidarMetadata = attrs.field(
        validator=attrs.validators.instance_of(LidarMetadata),
    )

    points_intensity: npt.NDArray[np.float32] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_finite_float32_vector,
    )
    points_ring: npt.NDArray[np.uint16] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_uint16_array,
    )
    points_return_index: npt.NDArray[np.uint8] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_uint8_array,
    )
    points_reflectivity: npt.NDArray[np.uint16] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_uint16_array,
    )
    points_ambient: npt.NDArray[np.uint16] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_uint16_array,
    )
    points_validity: npt.NDArray[np.bool_] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_bool_array,
    )
    points_radial_velocity: npt.NDArray[np.float32] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=attrs.validators.optional(dtype_array(np.float32)),
    )
    points_sweep_index: npt.NDArray[np.uint16] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=optional_uint16_array,
    )
    # points_align_index is the last optional point field; its as_optional_readonly_view converter runs
    # before validators. attrs.validators.and_ then runs optional_uint16_array and
    # lengths before checking values against the per-point validity mask.
    points_align_index: npt.NDArray[np.uint16] | None = attrs.field(
        default=None,
        converter=as_optional_readonly_view,
        validator=attrs.validators.and_(
            optional_uint16_array,
            _lidar_batch_lengths,
            _point_value_finiteness,
        ),
    )

    extrinsics: NCoreEdge | None = attrs.field(
        default=None,
        converter=validate_static_edge,
        repr=False,
        eq=attrs.cmp_using(eq=same_static_mounting, require_same_type=False),
    )
