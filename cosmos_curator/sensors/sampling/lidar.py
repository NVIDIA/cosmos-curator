# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Point-time selection and nearest whole-sweep association."""

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.data._validation import require_1d, require_strictly_increasing
from cosmos_curator.sensors.data.lidar import LidarData
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy, require_nearest_timestamp_policy
from cosmos_curator.sensors.sampling.window import window_positions

_MAX_ALIGN_ROWS = int(np.iinfo(np.uint16).max) + 1


def _select_optional[DTypeT: np.generic](
    values: npt.NDArray[DTypeT] | None, positions: npt.NDArray[np.int64] | npt.NDArray[np.uint16]
) -> npt.NDArray[DTypeT] | None:
    return None if values is None else values[positions]


def _point_membership(source: LidarData) -> npt.NDArray[np.uint16]:
    if source.points_align_index is not None:
        return source.points_align_index
    if len(source.points_xyz) and len(source.align_timestamps_ns) != 1:
        msg = "point selection requires points_align_index for batches with multiple or missing rows"
        raise ValueError(msg)
    return np.zeros(len(source.points_xyz), dtype=np.uint16)


def _select_data(
    source: LidarData,
    positions: npt.NDArray[np.int64],
    point_rows: npt.NDArray[np.uint16] | None,
    *,
    align_timestamps_ns: npt.NDArray[np.int64],
    sensor_timestamps_ns: npt.NDArray[np.int64],
) -> LidarData:
    return LidarData(
        extrinsics=source.extrinsics,
        align_timestamps_ns=align_timestamps_ns,
        sensor_timestamps_ns=sensor_timestamps_ns,
        points_xyz=source.points_xyz[positions],
        points_timestamps_ns=source.points_timestamps_ns[positions],
        metadata=source.metadata,
        points_intensity=_select_optional(source.points_intensity, positions),
        points_ring=_select_optional(source.points_ring, positions),
        points_return_index=_select_optional(source.points_return_index, positions),
        points_reflectivity=_select_optional(source.points_reflectivity, positions),
        points_ambient=_select_optional(source.points_ambient, positions),
        points_validity=_select_optional(source.points_validity, positions),
        points_radial_velocity=_select_optional(source.points_radial_velocity, positions),
        points_sweep_index=_select_optional(source.points_sweep_index, positions),
        points_align_index=point_rows,
        clock=source.clock,
    )


def select_lidar_points(source: LidarData, start_ns: int, exclusive_end_ns: int) -> LidarData:
    """Select points in ``[start_ns, exclusive_end_ns)`` using ``points_timestamps_ns``.

    Keep all point columns together and remove rows with no retained points.
    Original row timestamps remain unchanged, even outside the interval: for
    compensated points, alignment time identifies the coordinate reference pose.
    Only ``points_align_index`` is compacted onto the remaining rows; source
    ``points_sweep_index`` values, point timestamps, and metadata are preserved.

    Multi-row batches containing points require ``points_align_index``; point
    membership cannot be inferred from row timestamps. Single-row batches may
    omit it. Empty results preserve optional-column presence and array dtypes.
    Bounds must use the clock of ``source.points_timestamps_ns``.
    """
    positions = window_positions(source.points_timestamps_ns, start_ns, exclusive_end_ns)
    rows, inverse = np.unique(_point_membership(source)[positions], return_inverse=True)
    return _select_data(
        source,
        positions,
        inverse.astype(np.uint16) if source.points_align_index is not None else None,
        align_timestamps_ns=source.align_timestamps_ns[rows],
        sensor_timestamps_ns=source.sensor_timestamps_ns[rows],
    )


class LidarSweepSampler:
    """Associate one whole sweep with each reference using ``sensor_timestamps_ns``.

    Midpoint ties choose the earlier sweep; ``max_delta_ns`` bounds distance to
    the source row's ``sensor_timestamps_ns``. The producer defines that sweep time.
    A sweep can serve several references, duplicating its points in the output.
    Point times and optional source sweep IDs remain unchanged. This is temporal
    association, without point clipping or motion compensation.
    Input rows must represent the complete sweeps; removed points cannot be recovered.

    Compensated input is rejected: its alignment timestamps identify coordinate
    reference poses and cannot be reassigned without transforming the points.
    """

    def supports(self, policy: object) -> bool:
        """Accept nearest-timestamp policies."""
        return isinstance(policy, NearestTimestampPolicy)

    def sample(self, source: LidarData, timestamps_ns: npt.NDArray[np.int64], *, policy: object) -> LidarData:
        """Return one alignment row and its complete source point set per reference."""
        nearest = require_nearest_timestamp_policy(policy, sensor_name="LidarSweepSampler")
        require_1d("timestamps_ns", timestamps_ns, np.int64)
        require_strictly_increasing("timestamps_ns", timestamps_ns)
        if source.metadata.motion_compensated:
            msg = "nearest LiDAR sampling requires uncompensated points; reference poses cannot be relabeled"
            raise ValueError(msg)
        if len(timestamps_ns) > _MAX_ALIGN_ROWS:
            msg = f"cannot align {len(timestamps_ns)} LiDAR rows: points_align_index is uint16, max {_MAX_ALIGN_ROWS}"
            raise ValueError(msg)
        if len(timestamps_ns) and not len(source.align_timestamps_ns):
            msg = "no LiDAR sweep is available for the requested timestamps"
            raise AlignmentError(
                AlignmentFailureReason.EMPTY_BATCH,
                msg,
                align_timestamps_ns=timestamps_ns,
                known_source_timestamps_ns=source.sensor_timestamps_ns,
            )
        source_rows = NearestTimestampSampler().select(source.sensor_timestamps_ns, timestamps_ns, policy=nearest)
        point_positions: npt.NDArray[np.int64]
        point_rows: npt.NDArray[np.uint16]
        if not len(source_rows):
            point_positions = np.empty(0, dtype=np.int64)
            point_rows = np.empty(0, dtype=np.uint16)
        else:
            membership = _point_membership(source)
            eligible = np.flatnonzero(np.isin(membership, source_rows)).astype(np.int64)
            grouped = eligible[np.argsort(membership[eligible], kind="stable")]
            counts = np.bincount(membership[eligible], minlength=len(source.align_timestamps_ns))
            boundaries = np.concatenate(([0], np.cumsum(counts)))
            point_positions = np.concatenate([grouped[boundaries[row] : boundaries[row + 1]] for row in source_rows])
            point_rows = np.repeat(np.arange(len(source_rows), dtype=np.uint16), counts[source_rows])
            # Restore source point order after duplicating points from repeated sweeps.
            order = np.argsort(point_positions, kind="stable")
            point_positions, point_rows = point_positions[order], point_rows[order]
        return _select_data(
            source,
            point_positions,
            point_rows,
            align_timestamps_ns=np.array(timestamps_ns, copy=True),
            sensor_timestamps_ns=source.sensor_timestamps_ns[source_rows],
        )
