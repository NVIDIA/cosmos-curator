# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native NovAtel array batches with explicit clock and measurement conversions."""

import math
from collections.abc import Collection
from dataclasses import dataclass, fields, replace
from itertools import pairwise

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.contracts import _timestamp_ns
from cosmos_curator.sensors.data._arrays import as_readonly_view
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory, EnuOrigin
from cosmos_curator.sensors.data.gps import GpsData, GpsFixType
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.geodesy import ecef_to_enu_matrix, geodetic_to_enu

GPS_EPOCH_UNIX_S = 315964800

_WGS84_DATUM_ID = 61
_MAX_LATITUDE_DEG = 90
_MAX_LONGITUDE_DEG = 180
_MAX_UTC_OFFSET_STEP_S = 0.5
_NS_PER_MS = 1_000_000
_TIME_CALENDAR_TOLERANCE_NS = _NS_PER_MS


_DEFAULT_INS_STATUSES = (3,)  # INS_SOLUTION_GOOD.
_DEFAULT_POSITION_TYPES = (
    1,  # FIXEDPOS.
    2,  # FIXEDHEIGHT.
    16,  # SINGLE.
    17,  # PSRDIFF.
    18,  # WAAS.
    19,  # PROPAGATED.
    32,  # L1_FLOAT.
    34,  # NARROW_FLOAT.
    48,  # L1_INT.
    49,  # WIDE_INT.
    50,  # NARROW_INT.
    52,  # INS_SBAS.
    53,  # INS_PSRSP.
    54,  # INS_PSRDIFF.
    55,  # INS_RTKFLOAT.
    56,  # INS_RTKFIXED.
    67,  # EXT_CONSTRAINED.
    68,  # PPP_CONVERGING.
    69,  # PPP.
    70,  # OPERATIONAL.
    73,  # INS_PPP_CONVERGING.
    74,  # INS_PPP.
    77,  # PPP_BASIC_CONVERGING.
    78,  # PPP_BASIC.
    79,  # INS_PPP_BASIC_CONVERGING.
    80,  # INS_PPP_BASIC.
)


def _accepted_uint32_codes(values: Collection[int], *, name: str) -> frozenset[int]:
    """Validate and snapshot caller-selected uint32 position-type codes, including SDK IntEnums."""
    try:
        accepted = tuple(values)
    except TypeError as exc:
        msg = f"{name} must be a collection of uint32 integer codes"
        raise ValueError(msg) from exc
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not 0 <= value <= np.iinfo(np.uint32).max
        for value in accepted
    ):
        msg = f"{name} must contain integer codes from 0 to 4294967295"
        raise ValueError(msg)
    return frozenset(int(value) for value in accepted)


def _require_validity(value: npt.NDArray[np.bool_], shape: tuple[int, ...], *, name: str) -> None:
    """Require exact Boolean-array declarations without broadcasting or dtype coercion."""
    if not isinstance(value, np.ndarray) or value.dtype != np.bool_ or value.shape != shape:
        msg = f"{name} must have shape {shape} and dtype bool"
        raise ValueError(msg)


def _require_frame_id(value: str, *, name: str) -> None:
    """Require a caller-supplied frame identity without interpreting or transforming coordinates."""
    if not isinstance(value, str) or not value:
        msg = f"{name} must be a non-empty string"
        raise ValueError(msg)


def _rot_x(a: float) -> npt.NDArray[np.float64]:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> npt.NDArray[np.float64]:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _novatel_attitude_to_enu_matrix(roll_deg: float, pitch_deg: float, azimuth_deg: float) -> npt.NDArray[np.float64]:
    """Map NovAtel body (X-right, Y-forward, Z-up) vectors into measurement-local ENU.

    Azimuth is heading clockwise from North about Up; at zero attitude forward points North
    (identity). Built as yaw(about Up) then pitch(about right) then roll(about forward).
    """
    roll, pitch = math.radians(roll_deg), math.radians(pitch_deg)
    az = math.radians(azimuth_deg)
    # yaw: forward(+Y_body) -> (sin az, cos az, 0); right(+X_body) -> (cos az, -sin az, 0)
    r_yaw = np.array(
        [[math.cos(az), math.sin(az), 0.0], [-math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    # pitch about body X (right), roll about body Y (forward)
    rotation: npt.NDArray[np.float64] = r_yaw @ _rot_x(pitch) @ _rot_y(roll)
    return rotation


@dataclass(frozen=True, eq=False)
class NovatelInspvaxGeodeticPose:
    """Reported geodetic position and NovAtel Local-Level attitude arrays."""

    latitude_deg: npt.NDArray[np.float64]
    longitude_deg: npt.NDArray[np.float64]
    height_msl_m: npt.NDArray[np.float64]
    roll_deg: npt.NDArray[np.float64]
    pitch_deg: npt.NDArray[np.float64]
    azimuth_deg: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        """Validate matching columns and retain read-only views, including nonfinite reports."""
        _validate(self, len(self.latitude_deg))

    def __len__(self) -> int:
        """Return the number of reported poses."""
        return len(self.latitude_deg)


@dataclass(frozen=True, eq=False)
class NovatelInspvaxEnuPose:
    """Position and XYZW orientation in a fixed ENU frame at origin.

    Each row describes T_frame_from_body_frame. geometry_valid indicates
    numerical usability independently of the receiver's INS solution status.
    """

    positions_m: npt.NDArray[np.float64]
    orientations_xyzw: npt.NDArray[np.float64]
    geometry_valid: npt.NDArray[np.bool_]
    origin: EnuOrigin
    frame: str
    body_frame: str | None

    def __post_init__(self) -> None:
        """Validate pose column shapes and explicit frame metadata."""
        _validate(self, len(self.geometry_valid))
        origin: object = self.origin
        if not isinstance(origin, EnuOrigin):
            msg = "origin must be an EnuOrigin"
            raise TypeError(msg)
        for name in ("frame", "body_frame"):
            value = getattr(self, name)
            if name == "body_frame" and value is None:
                continue
            if not isinstance(value, str) or not value:
                msg = f"{name} must be a non-empty string when provided"
                raise ValueError(msg)

    def __len__(self) -> int:
        """Return the number of converted poses."""
        return len(self.geometry_valid)


@dataclass(frozen=True, eq=False)
class NovatelInspvaxData:
    """INSPVAX receiver columns with an explicit geodetic or fixed-ENU pose.

    Both timestamp arrays use clock. The decoder retains reported wire widths;
    header_time_status=-1 marks absent short-header status. Nonfinite reports and
    unknown status codes remain readable. Fields outside pose keep their recorded
    meanings: velocity uses measurement-local North/East/Up axes and uncertainty
    columns remain reported marginal standard deviations, without inferred covariance.
    """

    clock: str
    align_timestamps_ns: npt.NDArray[np.int64]
    sensor_timestamps_ns: npt.NDArray[np.int64]
    gps_week: npt.NDArray[np.uint16]
    gps_milliseconds: npt.NDArray[np.uint32]
    header_time_status: npt.NDArray[np.int16]
    pose: NovatelInspvaxGeodeticPose | NovatelInspvaxEnuPose
    ins_status: npt.NDArray[np.uint32]
    position_type: npt.NDArray[np.uint32]
    undulation_m: npt.NDArray[np.float32]
    north_velocity_m_s: npt.NDArray[np.float64]
    east_velocity_m_s: npt.NDArray[np.float64]
    up_velocity_m_s: npt.NDArray[np.float64]
    latitude_std_m: npt.NDArray[np.float32]
    longitude_std_m: npt.NDArray[np.float32]
    height_std_m: npt.NDArray[np.float32]
    north_velocity_std_m_s: npt.NDArray[np.float32]
    east_velocity_std_m_s: npt.NDArray[np.float32]
    up_velocity_std_m_s: npt.NDArray[np.float32]
    roll_std_deg: npt.NDArray[np.float32]
    pitch_std_deg: npt.NDArray[np.float32]
    azimuth_std_deg: npt.NDArray[np.float32]
    ext_sol_status: npt.NDArray[np.uint32]
    time_since_update_s: npt.NDArray[np.uint16]

    def __post_init__(self) -> None:
        """Validate column types, row associations and read-only views."""
        _validate(self, len(self.sensor_timestamps_ns))
        pose: object = self.pose
        if not isinstance(pose, (NovatelInspvaxGeodeticPose, NovatelInspvaxEnuPose)):
            msg = "pose must be INSPVAX geodetic or ENU pose data"
            raise TypeError(msg)
        if len(self.pose) != len(self):
            msg = "pose must have the same row count as sensor_timestamps_ns"
            raise ValueError(msg)

    def __len__(self) -> int:
        """Return the number of reported measurements."""
        return len(self.sensor_timestamps_ns)

    def pose_validity(
        self,
        *,
        accepted_ins_statuses: Collection[int] = _DEFAULT_INS_STATUSES,
        accepted_position_types: Collection[int] = _DEFAULT_POSITION_TYPES,
    ) -> npt.NDArray[np.bool_]:
        """Qualify INS status and position type without filtering or testing pose geometry.

        Default to INS_SOLUTION_GOOD and the same supported position-type set as
        BESTPOS qualification. This is library policy, not an accuracy guarantee.
        Either set may be overridden with uint32 codes or EDIE enum members;
        an empty set qualifies no rows. Works on geodetic and ENU representations.
        """
        statuses = _accepted_uint32_codes(accepted_ins_statuses, name="accepted_ins_statuses")
        positions = _accepted_uint32_codes(accepted_position_types, name="accepted_position_types")
        qualified: npt.NDArray[np.bool_] = np.isin(self.ins_status, tuple(statuses)) & np.isin(
            self.position_type, tuple(positions)
        )
        return qualified

    def first_enu_origin(self, *, position_valid: npt.NDArray[np.bool_]) -> EnuOrigin | None:
        """Return the first qualified usable geodetic position in source order, or None.

        Only latitude, longitude and ellipsoidal height are needed; attitude may
        be unusable. No receiver-status policy is applied here. Callers can search
        successive bounded batches before interval selection, retain one origin
        for all workers/intervals and fail at end of source if none is found.
        This operation does not read files, change clock values or drop rows.
        """
        if not isinstance(self.pose, NovatelInspvaxGeodeticPose):
            msg = "first_enu_origin requires a geodetic pose"
            raise ValueError(msg)  # noqa: TRY004 -- This is a coordinate-representation precondition.
        _require_validity(position_valid, (len(self),), name="position_valid")
        pose = self.pose
        with np.errstate(over="ignore", invalid="ignore"):
            height = pose.height_msl_m + self.undulation_m
        valid = (
            position_valid
            & np.isfinite(pose.latitude_deg)
            & (np.abs(pose.latitude_deg) <= _MAX_LATITUDE_DEG)
            & np.isfinite(pose.longitude_deg)
            & (np.abs(pose.longitude_deg) <= _MAX_LONGITUDE_DEG)
            & np.isfinite(height)
        )
        rows = np.flatnonzero(valid)
        if not len(rows):
            return None
        row = int(rows[0])
        return EnuOrigin(float(pose.latitude_deg[row]), float(pose.longitude_deg[row]), float(height[row]))

    def to_enu(self, *, origin: EnuOrigin, body_frame: str, world_frame: str = "world_enu") -> "NovatelInspvaxData":
        """Convert a geodetic pose to fixed ENU, preserving receiver columns and both timelines.

        world_frame identifies the fixed ENU frame defined by origin; body_frame
        identifies the represented moving frame. These labels do not apply a
        transform between sensor frames. The caller asserts WGS-84 positions and
        NovAtel Local-Level body axes for T_world_frame_from_body_frame.
        INS status and uncertainty are retained without qualification or rotation.
        Unusable geometry becomes zero-position/identity-quaternion placeholders
        with geometry_valid=False. Rebasing an ENU pose is a separate operation.
        """
        _require_frame_id(body_frame, name="body_frame")
        if not isinstance(self.pose, NovatelInspvaxGeodeticPose):
            msg = "to_enu requires a geodetic pose; ENU rebasing is a separate operation"
            raise ValueError(msg)  # noqa: TRY004 -- This is a coordinate-representation precondition.
        pose = self.pose
        with np.errstate(over="ignore", invalid="ignore"):
            ellipsoidal_height = pose.height_msl_m + self.undulation_m
        valid = (
            np.isfinite(
                np.column_stack(
                    [
                        pose.latitude_deg,
                        pose.longitude_deg,
                        ellipsoidal_height,
                        pose.roll_deg,
                        pose.pitch_deg,
                        pose.azimuth_deg,
                    ]
                )
            ).all(axis=1)
            & (np.abs(pose.latitude_deg) <= _MAX_LATITUDE_DEG)
            & (np.abs(pose.longitude_deg) <= _MAX_LONGITUDE_DEG)
        )
        positions = np.zeros((len(self), 3), dtype=np.float64)
        orientations = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(self), 1))
        origin_from_ecef = ecef_to_enu_matrix(origin.latitude_deg, origin.longitude_deg)
        with np.errstate(over="ignore", invalid="ignore"):
            positions[valid] = geodetic_to_enu(
                pose.latitude_deg[valid],
                pose.longitude_deg[valid],
                ellipsoidal_height[valid],
                origin.latitude_deg,
                origin.longitude_deg,
                origin.ellipsoidal_height_m,
            )
        valid &= np.isfinite(positions).all(axis=1)
        positions[~valid] = 0.0
        for i in np.flatnonzero(valid):
            orientations[i] = Rotation.from_matrix(
                origin_from_ecef
                @ ecef_to_enu_matrix(float(pose.latitude_deg[i]), float(pose.longitude_deg[i])).T
                @ _novatel_attitude_to_enu_matrix(
                    float(pose.roll_deg[i]), float(pose.pitch_deg[i]), float(pose.azimuth_deg[i])
                )
            ).as_quat()
        return replace(
            self, pose=NovatelInspvaxEnuPose(positions, orientations, valid, origin, world_frame, body_frame)
        )

    def to_trajectory(self, *, pose_valid: npt.NDArray[np.bool_]) -> EgoTrajectory:
        """Reduce ENU poses to a generic trajectory using the caller's explicit quality decision.

        Both timelines and row order are preserved. The mask cannot override
        unusable geometry; invalid generic poses use the required placeholders.
        Receiver status and uncertainty remain available in this INSPVAX batch.
        """
        if not isinstance(self.pose, NovatelInspvaxEnuPose):
            msg = "to_trajectory requires an ENU pose; call to_enu first"
            raise ValueError(msg)  # noqa: TRY004 -- This is a coordinate-representation precondition.
        _require_validity(pose_valid, (len(self),), name="pose_valid")
        valid = self.pose.geometry_valid & pose_valid
        positions, orientations = self.pose.positions_m, self.pose.orientations_xyzw
        if not valid.all():
            positions, orientations = positions.copy(), orientations.copy()
            positions[~valid] = 0.0
            orientations[~valid] = [0.0, 0.0, 0.0, 1.0]
        return EgoTrajectory(
            clock=self.clock,
            align_timestamps_ns=self.align_timestamps_ns,
            sensor_timestamps_ns=self.sensor_timestamps_ns,
            positions_m=positions,
            orientations_xyzw=orientations,
            pose_valid=valid,
            frame=self.pose.frame,
            body_frame=self.pose.body_frame,
        )


@dataclass(frozen=True, eq=False)
class NovatelTimeData:
    """All TIME body fields, retained as evidence rather than applied to another sensor.

    header_time_status=-1 means the short packet header supplies no status.
    sensor_timestamps_ns uses receiver GPS-reference ns since GPS week zero.
    Nonfinite measurements and device status codes remain available unchanged.
    """

    clock: str
    align_timestamps_ns: npt.NDArray[np.int64]
    sensor_timestamps_ns: npt.NDArray[np.int64]
    gps_week: npt.NDArray[np.int64]
    gps_milliseconds: npt.NDArray[np.int64]
    header_time_status: npt.NDArray[np.int64]
    clock_status: npt.NDArray[np.int64]
    receiver_clock_offset_s: npt.NDArray[np.float64]
    receiver_clock_offset_std_s: npt.NDArray[np.float64]
    utc_offset_s: npt.NDArray[np.float64]
    utc_year: npt.NDArray[np.int64]
    utc_month: npt.NDArray[np.int64]
    utc_day: npt.NDArray[np.int64]
    utc_hour: npt.NDArray[np.int64]
    utc_minute: npt.NDArray[np.int64]
    utc_millisecond: npt.NDArray[np.int64]
    utc_status: npt.NDArray[np.int64]

    def __post_init__(self) -> None:
        """Validate column shapes/types and expose read-only views."""
        _validate(self, len(self.sensor_timestamps_ns))

    def __len__(self) -> int:
        """Return the number of native observations."""
        return len(self.sensor_timestamps_ns)

    def utc_clock_map(  # noqa: PLR0913 -- Explicit gap, extrapolation, and qualification policies.
        self,
        *,
        source_clock: str,
        target_clock: str = "utc",
        max_gap_ns: int = 2_000_000_000,
        max_extrapolation_ns: int = 0,
        accepted_header_time_statuses: Collection[int] = (160, 170, 180),
        allow_missing_header_time_status: bool = False,
    ) -> ClockMap:
        """Build GPS-reference -> UTC evidence without applying it to native poses.

        TIME reports UTC = GPS-reference - receiver offset + UTC offset. Keep epoch
        arithmetic integral; only the recorded subsecond correction uses floating
        point. Reject leap-offset transitions until segmented UTC support is supplied.
        Require at least two valid records, bounded gaps and monotonic clock readings.
        Qualified records must have representable UTC calendar values agreeing
        with corrected header time within 1 ms. Explicit leap seconds are rejected.

        Header statuses default to FINE (160), FINEBACKUPSTEERING (170) and
        FINESTEERING (180), a library policy callers can override with byte codes.
        Short headers qualify only with allow_missing_header_time_status=True.
        Exclusions affect mapping support/count/gaps without altering this batch.
        Extrapolation is disabled by default and bounded in source-clock ns when enabled.
        """
        if max_gap_ns <= 0:
            msg = "TIME maximum correspondence gap must be positive"
            raise ValueError(msg)
        try:
            accepted = tuple(accepted_header_time_statuses)
        except TypeError as exc:
            msg = "accepted_header_time_statuses must be a collection of integer byte codes"
            raise ValueError(msg) from exc
        if any(
            isinstance(status, (bool, np.bool_))
            or not isinstance(status, (int, np.integer))
            or not 0 <= status <= np.iinfo(np.uint8).max
            for status in accepted
        ):
            msg = "accepted_header_time_statuses must contain integer byte codes from 0 to 255"
            raise ValueError(msg)
        missing_policy: object = allow_missing_header_time_status
        if not isinstance(missing_policy, bool):
            msg = "allow_missing_header_time_status must be a bool"
            raise ValueError(msg)  # noqa: TRY004 -- Invalid mapping settings consistently raise ValueError.
        header_valid = np.isin(self.header_time_status, accepted)
        if allow_missing_header_time_status:
            header_valid |= self.header_time_status == -1
        valid = (
            header_valid
            & (self.utc_status == 1)
            & (self.clock_status == 0)
            & np.isfinite(self.utc_offset_s)
            & np.isfinite(self.receiver_clock_offset_s)
        )
        times = self.sensor_timestamps_ns[valid]
        utc_offsets = self.utc_offset_s[valid]
        if np.any(np.abs(np.diff(utc_offsets)) > _MAX_UTC_OFFSET_STEP_S):
            msg = "Discontinuous TIME UTC offsets require segmented clock mapping"
            raise ValueError(msg)
        if any(int(b) - int(a) > max_gap_ns for a, b in pairwise(times)):
            msg = "TIME records exceed maximum clock correspondence gap"
            raise ValueError(msg)
        utc = np.array(
            [
                _timestamp_ns(
                    "UTC timestamp", int(t) + GPS_EPOCH_UNIX_S * 1_000_000_000 + round(float(u - r) * 1_000_000_000)
                )
                for t, u, r in zip(times, utc_offsets, self.receiver_clock_offset_s[valid], strict=True)
            ],
            dtype=np.int64,
        )
        calendar_ns = _time_calendar_ns(self, valid)
        # Ordered unsigned subtraction retains distances spanning both signed int64 endpoints.
        distance_ns = np.maximum(utc, calendar_ns).astype(np.uint64) - np.minimum(utc, calendar_ns).astype(np.uint64)
        mismatched = distance_ns > _TIME_CALENDAR_TOLERANCE_NS
        if mismatched.any():
            index = np.flatnonzero(mismatched)[0]
            row = np.flatnonzero(valid)[index]
            msg = f"TIME UTC calendar disagrees with corrected header time at row {row} by {distance_ns[index]} ns"
            raise ValueError(msg)
        return ClockMap(source_clock, target_clock, times, utc, max_extrapolation_ns=max_extrapolation_ns)


def _time_calendar_ns(source: NovatelTimeData, selected: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
    """Validate selected TIME calendar columns and convert them to Unix ns using array arithmetic."""
    months_per_year, hours_per_day, minutes_per_hour = 12, 24, 60
    ms_per_minute, max_year = 60_000, 9999
    rows = np.flatnonzero(selected)
    year = source.utc_year[selected]
    month = source.utc_month[selected]
    day = source.utc_day[selected]
    hour = source.utc_hour[selected]
    minute = source.utc_minute[selected]
    millisecond = source.utc_millisecond[selected]
    leap_second = (millisecond >= ms_per_minute) & (millisecond < ms_per_minute + 1000)
    if leap_second.any():
        msg = f"TIME UTC calendar contains an unsupported leap second at row {rows[np.flatnonzero(leap_second)[0]]}"
        raise ValueError(msg)
    invalid = (
        (year < 1)
        | (year > max_year)
        | (month < 1)
        | (month > months_per_year)
        | (day < 1)
        | (hour < 0)
        | (hour >= hours_per_day)
        | (minute < 0)
        | (minute >= minutes_per_hour)
        | (millisecond < 0)
        | (millisecond >= ms_per_minute)
    )
    if invalid.any():
        msg = f"Invalid TIME UTC calendar fields at row {rows[np.flatnonzero(invalid)[0]]}"
        raise ValueError(msg)
    months = (year - 1970) * months_per_year + month - 1
    first_days = months.astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
    next_first_days = (months + 1).astype("datetime64[M]").astype("datetime64[D]").astype(np.int64)
    invalid_day = day > next_first_days - first_days
    if invalid_day.any():
        msg = f"Invalid TIME UTC calendar day at row {rows[np.flatnonzero(invalid_day)[0]]}"
        raise ValueError(msg)
    calendar_ms = (
        (first_days + day - 1) * hours_per_day * minutes_per_hour * ms_per_minute
        + (hour * minutes_per_hour + minute) * ms_per_minute
        + millisecond
    )
    outside_ns_range = np.abs(calendar_ms) > np.iinfo(np.int64).max // _NS_PER_MS
    if outside_ns_range.any():
        msg = f"TIME UTC calendar exceeds signed int64 nanoseconds at row {rows[np.flatnonzero(outside_ns_range)[0]]}"
        raise ValueError(msg)
    return calendar_ms * _NS_PER_MS


@dataclass(frozen=True, eq=False)
class NovatelBestposData:
    """Every BESTPOS body field and exact GPS-reference header time.

    reference_station_id contains four bytes per row, including any NULs.
    Datum, solution status and nonfinite coordinates remain uninterpreted.
    header_time_status=-1 means the short header supplies no status.
    """

    clock: str
    align_timestamps_ns: npt.NDArray[np.int64]
    sensor_timestamps_ns: npt.NDArray[np.int64]
    gps_week: npt.NDArray[np.int64]
    gps_milliseconds: npt.NDArray[np.int64]
    header_time_status: npt.NDArray[np.int64]
    solution_status: npt.NDArray[np.int64]
    position_type: npt.NDArray[np.int64]
    latitude_deg: npt.NDArray[np.float64]
    longitude_deg: npt.NDArray[np.float64]
    height_msl_m: npt.NDArray[np.float64]
    undulation_m: npt.NDArray[np.float64]
    datum_id: npt.NDArray[np.int64]
    latitude_std_m: npt.NDArray[np.float64]
    longitude_std_m: npt.NDArray[np.float64]
    height_std_m: npt.NDArray[np.float64]
    reference_station_id: npt.NDArray[np.uint8]
    diff_age_s: npt.NDArray[np.float64]
    sol_age_s: npt.NDArray[np.float64]
    satellites_tracked: npt.NDArray[np.int64]
    satellites_used: npt.NDArray[np.int64]
    satellites_l1_used: npt.NDArray[np.int64]
    satellites_multi_used: npt.NDArray[np.int64]
    reserved: npt.NDArray[np.int64]
    ext_sol_status: npt.NDArray[np.int64]
    galileo_beidou_signal_mask: npt.NDArray[np.int64]
    gps_glonass_signal_mask: npt.NDArray[np.int64]

    def __post_init__(self) -> None:
        """Validate column shapes/types and expose read-only views."""
        _validate(self, len(self.sensor_timestamps_ns))

    def __len__(self) -> int:
        """Return the number of native observations."""
        return len(self.sensor_timestamps_ns)

    def position_validity(
        self, *, accepted_position_types: Collection[int] = _DEFAULT_POSITION_TYPES
    ) -> npt.NDArray[np.bool_]:
        """Qualify BESTPOS solutions without filtering rows or testing coordinate geometry.

        Require SOL_COMPUTED and an explicitly accepted position type. Defaults
        include fixed, propagated and converging position solutions, but exclude
        NONE, velocity-only, reserved/unknown and warning/out-of-bounds types.
        These are library defaults, not an accuracy guarantee. Callers can supply
        integer codes or EDIE SolType members, including deliberate overrides for
        codes not in the defaults. An empty collection qualifies no rows.
        """
        accepted = _accepted_uint32_codes(accepted_position_types, name="accepted_position_types")
        qualified: npt.NDArray[np.bool_] = (self.solution_status == 0) & np.isin(self.position_type, tuple(accepted))
        return qualified

    def to_gps(self, *, position_valid: npt.NDArray[np.bool_]) -> GpsData:
        """Convert every row to GPS using the caller's per-row position qualification.

        position_valid must be a Boolean array of shape (N,); it marks validity,
        never selects rows. Combine it with finite/in-range checks per coordinate.
        Satellite-count validity uses the supplied qualification independently of
        coordinate geometry. No receiver-status acceptance policy is applied here.

        Both timestamp arrays and their declared clock are preserved unchanged.
        Require reported WGS-84 datum ID 61; differential fixes may still inherit
        an unknown base-station datum, which callers must establish separately.
        Use ellipsoidal altitude (MSL height plus undulation), retain invalid values
        and share unchanged coordinate arrays. Normalize directly corresponding
        position types to GpsFixType independently of qualification; other types
        use NO_FIX_OR_UNKNOWN without declaring the position invalid. Original
        classification remains in this batch. No accuracy, covariance, velocity
        or DOP is inferred.
        """
        _require_validity(position_valid, (len(self),), name="position_valid")
        if np.any(self.datum_id != _WGS84_DATUM_ID):
            msg = "BESTPOS to GpsData requires reported WGS-84 datum_id=61"
            raise ValueError(msg)
        with np.errstate(over="ignore", invalid="ignore"):
            altitude = self.height_msl_m + self.undulation_m
        validity = np.column_stack(
            [
                position_valid & np.isfinite(self.latitude_deg) & (np.abs(self.latitude_deg) <= _MAX_LATITUDE_DEG),
                position_valid & np.isfinite(self.longitude_deg) & (np.abs(self.longitude_deg) <= _MAX_LONGITUDE_DEG),
                position_valid & np.isfinite(altitude),
            ]
        )
        fix_type = np.full(len(self), GpsFixType.NO_FIX_OR_UNKNOWN, dtype=np.uint8)
        for position_types, category in (
            ((16,), GpsFixType.FIX_3D),
            ((17, 18), GpsFixType.DIFFERENTIAL),
            ((19,), GpsFixType.EXTRAPOLATED),
            ((32, 34), GpsFixType.RTK_FLOAT),
            ((48, 49, 50), GpsFixType.RTK_FIXED),
        ):
            fix_type[np.isin(self.position_type, position_types)] = category
        return GpsData(
            clock=self.clock,
            align_timestamps_ns=self.align_timestamps_ns,
            sensor_timestamps_ns=self.sensor_timestamps_ns,
            latitude_deg=self.latitude_deg,
            longitude_deg=self.longitude_deg,
            altitude_m=altitude,
            position_valid=validity,
            fix_type=fix_type,
            satellites_used=self.satellites_used.astype(np.uint32),
            satellites_used_valid=position_valid,
        )


@dataclass(frozen=True, eq=False)
class NovatelImuValidity:
    """Per-component status qualification arrays for one RAWIMUSX batch, without measurements."""

    linear_acceleration_valid: npt.NDArray[np.bool_]
    angular_velocity_valid: npt.NDArray[np.bool_]
    temperature_valid: npt.NDArray[np.bool_] | None

    def __post_init__(self) -> None:
        """Require matching Boolean shapes and borrow arrays through read-only views."""
        acceleration = self.linear_acceleration_valid
        size = acceleration.shape[0] if isinstance(acceleration, np.ndarray) and acceleration.ndim else 0
        for name in ("linear_acceleration_valid", "angular_velocity_valid", "temperature_valid"):
            value = getattr(self, name)
            if name == "temperature_valid" and value is None:
                continue
            shape = (size,) if name == "temperature_valid" else (size, 3)
            _require_validity(value, shape, name=name)
            object.__setattr__(self, name, as_readonly_view(value))


@dataclass(frozen=True, eq=False)
class NovatelRawimusxData:
    """Native RAWIMUSX counts, statuses, body GNSS time and GPS-reference header time.

    sensor_timestamps_ns uses body_gps_week/body_gps_seconds by default; the
    decoder may explicitly select the message header instead. gps_week and
    gps_milliseconds always retain the original header fields. Both recorded
    time representations remain accessible; selecting one does not map clocks.
    header_time_status=-1 means the short header supplies no status.
    Unknown models and encrypted/error-marked records remain accessible.
    """

    clock: str
    align_timestamps_ns: npt.NDArray[np.int64]
    sensor_timestamps_ns: npt.NDArray[np.int64]
    gps_week: npt.NDArray[np.uint16]
    gps_milliseconds: npt.NDArray[np.uint32]
    header_time_status: npt.NDArray[np.int16]
    imu_info: npt.NDArray[np.uint8]
    imu_type: npt.NDArray[np.uint8]
    body_gps_week: npt.NDArray[np.uint16]
    body_gps_seconds: npt.NDArray[np.float64]
    imu_status: npt.NDArray[np.uint32]
    z_accel_count: npt.NDArray[np.int32]
    negative_y_accel_count: npt.NDArray[np.int32]
    x_accel_count: npt.NDArray[np.int32]
    z_gyro_count: npt.NDArray[np.int32]
    negative_y_gyro_count: npt.NDArray[np.int32]
    x_gyro_count: npt.NDArray[np.int32]

    def __post_init__(self) -> None:
        """Validate column shapes/types and expose read-only views."""
        _validate(self, len(self.sensor_timestamps_ns))

    def __len__(self) -> int:
        """Return the number of native observations."""
        return len(self.sensor_timestamps_ns)

    def imu_validity(self) -> NovatelImuValidity:
        """Interpret receiver health and per-axis status without scaling or filtering counts.

        G320N/G370N require fresh data per axis; G370N also rejects diagnostic
        and over-range flags. ADIS16488 rejects aggregate alarm/fault flags and
        per-axis self-test failures, but supplies no freshness indicators.
        Unknown models and encrypted records receive false declarations.
        Reserved bits and temperature words do not invalidate motion data.
        Temperature qualification is available only when the batch includes G320N.
        """
        supported = np.isin(
            self.imu_type, (NOVATEL_DEVICE_ADIS16488, NOVATEL_DEVICE_EPSON_G320, NOVATEL_DEVICE_EPSON_G370)
        )
        healthy = ((self.imu_info & (IMU_INFO_ERROR | IMU_INFO_DATA_ENCRYPTED)) == 0) & supported
        acceleration_valid = np.repeat(healthy[:, None], 3, axis=1)
        angular_velocity_valid = acceleration_valid.copy()
        # The Epson models share freshness positions, but have different failure flags.
        for model, fault_mask in (
            (NOVATEL_DEVICE_EPSON_G320, _EPSON_G320_FAULT_MASK),
            (NOVATEL_DEVICE_EPSON_G370, _EPSON_G370_FAULT_MASK),
        ):
            selected = self.imu_type == model
            model_healthy = (self.imu_status[selected] & fault_mask) == 0
            acceleration_valid[selected] &= model_healthy[:, None] & (
                (self.imu_status[selected, None] & (1 << np.array([11, 10, 9]))) != 0
            )
            angular_velocity_valid[selected] &= model_healthy[:, None] & (
                (self.imu_status[selected, None] & (1 << np.array([14, 13, 12]))) != 0
            )
        adis = self.imu_type == NOVATEL_DEVICE_ADIS16488
        adis_healthy = (self.imu_status[adis] & _ADIS16488_FAULT_MASK) == 0
        acceleration_valid[adis] &= adis_healthy[:, None] & (
            (self.imu_status[adis, None] & (1 << np.array([11, 12, 13]))) == 0
        )
        angular_velocity_valid[adis] &= adis_healthy[:, None] & (
            (self.imu_status[adis, None] & (1 << np.array([8, 9, 10]))) == 0
        )
        g320 = self.imu_type == NOVATEL_DEVICE_EPSON_G320
        g320_healthy = healthy[g320] & ((self.imu_status[g320] & _EPSON_G320_FAULT_MASK) == 0)
        temperature_valid = None
        if g320.any():
            temperature_valid = np.zeros(len(self), dtype=np.bool_)
            temperature_valid[g320] = g320_healthy & ((self.imu_status[g320] & (1 << 15)) != 0)
        return NovatelImuValidity(acceleration_valid, angular_velocity_valid, temperature_valid)

    def to_imu(
        self,
        *,
        axes_frame: str,
        linear_acceleration_valid: npt.NDArray[np.bool_],
        angular_velocity_valid: npt.NDArray[np.bool_],
        temperature_valid: npt.NDArray[np.bool_] | None,
        measurement_origin: str | None = None,
    ) -> ImuData:
        """Scale counts using explicit per-component declarations and numerical checks.

        Both motion declarations must be Boolean (N, 3) arrays. Temperature needs
        a Boolean (N,) array when G320N is present, otherwise None. Receiver-status
        qualification belongs to imu_validity() or caller-selected policy.
        Supplied declarations never select rows and cannot make nonfinite values valid.

        axes_frame identifies the existing IMU XYZ basis. measurement_origin
        optionally identifies the frame at whose origin the measurements apply.
        Labels do not rotate vectors or relocate measurements.

        Supports ADIS16488 (31), G320N (41) and G370N (61), producing m/s² and rad/s
        in IMU body XYZ axes, plus G320N temperature in °C. Reorder Z/negative-Y/X
        and undo the encoded Y sign without a spatial transform. Preserve both
        timestamp arrays and clock. Unknown models and encrypted counts cannot
        be converted, irrespective of supplied declarations; protocol fields remain readable.
        """
        _require_frame_id(axes_frame, name="axes_frame")
        if measurement_origin is not None:
            _require_frame_id(measurement_origin, name="measurement_origin")
        if np.any(self.imu_info & IMU_INFO_DATA_ENCRYPTED):
            msg = "Encrypted RAWIMUSX measurements cannot be scaled; original packets remain available"
            raise ValueError(msg)
        _require_validity(linear_acceleration_valid, (len(self), 3), name="linear_acceleration_valid")
        _require_validity(angular_velocity_valid, (len(self), 3), name="angular_velocity_valid")
        g320 = self.imu_type == NOVATEL_DEVICE_EPSON_G320
        if g320.any():
            if temperature_valid is None:
                msg = "temperature_valid must be a Boolean array when temperature is available"
                raise ValueError(msg)
            _require_validity(temperature_valid, (len(self),), name="temperature_valid")
        elif temperature_valid is not None:
            msg = "temperature_valid must be None when no temperature representation is available"
            raise ValueError(msg)
        acceleration = np.column_stack([self.x_accel_count, self.negative_y_accel_count, self.z_accel_count]).astype(
            np.float64
        )
        angular_velocity = np.column_stack([self.x_gyro_count, self.negative_y_gyro_count, self.z_gyro_count]).astype(
            np.float64
        )
        # Convert before negation so the minimum int32 count does not overflow.
        acceleration[:, 1] *= -1
        angular_velocity[:, 1] *= -1
        for imu_type in np.unique(self.imu_type):
            factors = _imu_scaling_factors(int(imu_type))
            if factors is None:
                msg = f"unsupported RAWIMUSX imu_type {imu_type}; native counts remain readable"
                raise ValueError(msg)
            acceleration_scale, gyro_scale, frequency = factors
            selected = self.imu_type == imu_type
            acceleration[selected] *= acceleration_scale * frequency
            angular_velocity[selected] *= gyro_scale * frequency
        acceleration_valid = linear_acceleration_valid & np.isfinite(acceleration)
        angular_valid = angular_velocity_valid & np.isfinite(angular_velocity)
        temperature = None
        converted_temperature_valid = None
        if temperature_valid is not None:
            temperature = np.full(len(self), np.nan, dtype=np.float64)
            word = ((self.imu_status[g320] >> 16) & 0xFFFF).astype(np.int32)
            signed_word = np.where(word >= (1 << 15), word - (1 << 16), word)
            temperature[g320] = signed_word * _EPSON_G320_TEMPERATURE_C_PER_COUNT + _EPSON_G320_TEMPERATURE_OFFSET_C
            converted_temperature_valid = temperature_valid & np.isfinite(temperature)
        return ImuData(
            clock=self.clock,
            align_timestamps_ns=self.align_timestamps_ns,
            sensor_timestamps_ns=self.sensor_timestamps_ns,
            linear_acceleration_m_s2=acceleration,
            angular_velocity_rad_s=angular_velocity,
            linear_acceleration_valid=acceleration_valid,
            angular_velocity_valid=angular_valid,
            temperature_c=temperature,
            temperature_valid=converted_temperature_valid,
            axes_frame=axes_frame,
            measurement_origin=measurement_origin,
        )


_COLUMN_DTYPES: dict[object, np.dtype[np.generic]] = {
    npt.NDArray[np.float64]: np.dtype(np.float64),
    npt.NDArray[np.float32]: np.dtype(np.float32),
    npt.NDArray[np.int64]: np.dtype(np.int64),
    npt.NDArray[np.int32]: np.dtype(np.int32),
    npt.NDArray[np.int16]: np.dtype(np.int16),
    npt.NDArray[np.uint32]: np.dtype(np.uint32),
    npt.NDArray[np.uint16]: np.dtype(np.uint16),
    npt.NDArray[np.uint8]: np.dtype(np.uint8),
    npt.NDArray[np.bool_]: np.dtype(np.bool_),
}
_COLUMN_TRAILING_SHAPES = {"reference_station_id": (4,), "positions_m": (3,), "orientations_xyzw": (4,)}


def _column_dtype(annotation: object) -> np.dtype[np.generic]:
    """Resolve explicitly supported array annotations for validation and EDIE batch construction."""
    return _COLUMN_DTYPES[annotation]


def _validate(
    batch: NovatelInspvaxData
    | NovatelInspvaxGeodeticPose
    | NovatelInspvaxEnuPose
    | NovatelTimeData
    | NovatelBestposData
    | NovatelRawimusxData,
    size: int,
) -> None:
    for field in fields(batch):
        value = getattr(batch, field.name)
        if field.name == "clock":
            if not isinstance(value, str) or not value:
                msg = "clock must be a non-empty string"
                raise ValueError(msg)
            continue
        if field.name in {"pose", "origin", "frame", "body_frame"}:
            continue
        dtype = _column_dtype(field.type)
        shape = (size, *_COLUMN_TRAILING_SHAPES.get(field.name, ()))
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
            msg = f"{field.name} must have shape {shape} and dtype {dtype}"
            raise ValueError(msg)
        object.__setattr__(batch, field.name, as_readonly_view(value))


IMU_INFO_ERROR = 1 << 0
IMU_INFO_DATA_ENCRYPTED = 1 << 1
NOVATEL_DEVICE_ADIS16488 = 31
NOVATEL_DEVICE_EPSON_G320 = 41
NOVATEL_DEVICE_EPSON_G370 = 61
_STANDARD_GRAVITY = 9.80665
# NovAtel RAWIMUSX status tables; ADIS16488 uses OEM7 manual v16, Table 245.
_EPSON_G320_FAULT_MASK = 0x00000001  # Sensor failure.
_EPSON_G370_FAULT_MASK = 0x00000103  # Sensor failure, runtime diagnostics and range overflow.
_ADIS16488_FAULT_MASK = 0x000000F9  # Alarm, SPI, range, initial self-test, flash and processing overrun.

_EPSON_G320_TEMPERATURE_C_PER_COUNT = -0.0037918
_EPSON_G320_TEMPERATURE_OFFSET_C = 34.9876012
_ADIS16488_OUTPUT_FREQ_HZ = 200
_ADIS16488_COUNT_SCALE = float(1 << 31)
_ADIS16488_ACCEL_SCALE = 200.0 / _ADIS16488_COUNT_SCALE
_ADIS16488_GYRO_SCALE = math.radians(720.0) / _ADIS16488_COUNT_SCALE
_EPSON_G320_OUTPUT_FREQ_HZ = 125
_EPSON_G320_ACCEL_SCALE = ((0.200 / 65536.0) / _EPSON_G320_OUTPUT_FREQ_HZ) * (_STANDARD_GRAVITY / 1000.0)
_EPSON_G320_GYRO_SCALE = math.radians((0.008 / 65536.0) / _EPSON_G320_OUTPUT_FREQ_HZ)
_EPSON_G370_OUTPUT_FREQ_HZ = 200
_EPSON_G370_ACCEL_SCALE = ((0.400 / 65536.0) / _EPSON_G370_OUTPUT_FREQ_HZ) * (_STANDARD_GRAVITY / 1000.0)
_EPSON_G370_GYRO_SCALE = math.radians((0.0151515 / 65536.0) / _EPSON_G370_OUTPUT_FREQ_HZ)


def _imu_scaling_factors(imu_type: int) -> tuple[float, float, int] | None:
    """Return ``(accel_scale, gyro_scale, output_freq_hz)`` for a supported IMU type."""
    if imu_type == NOVATEL_DEVICE_ADIS16488:
        return _ADIS16488_ACCEL_SCALE, _ADIS16488_GYRO_SCALE, _ADIS16488_OUTPUT_FREQ_HZ
    if imu_type == NOVATEL_DEVICE_EPSON_G320:
        return _EPSON_G320_ACCEL_SCALE, _EPSON_G320_GYRO_SCALE, _EPSON_G320_OUTPUT_FREQ_HZ
    if imu_type == NOVATEL_DEVICE_EPSON_G370:
        return _EPSON_G370_ACCEL_SCALE, _EPSON_G370_GYRO_SCALE, _EPSON_G370_OUTPUT_FREQ_HZ
    return None
