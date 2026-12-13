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

"""WGS-84 geodetic, Earth-centered and local east/north/up coordinate conversions."""

import math

import numpy as np
import numpy.typing as npt

_WGS84_SEMI_MAJOR_AXIS_M = np.float64(6_378_137.0)
_WGS84_FLATTENING = np.float64(1.0 / 298.257_223_563)
_WGS84_SEMI_MINOR_AXIS_M = _WGS84_SEMI_MAJOR_AXIS_M * (1.0 - _WGS84_FLATTENING)
_WGS84_ECCENTRICITY_SQUARED = _WGS84_FLATTENING * (2.0 - _WGS84_FLATTENING)
_WGS84_SECOND_ECCENTRICITY_SQUARED = (
    _WGS84_SEMI_MAJOR_AXIS_M**2 - _WGS84_SEMI_MINOR_AXIS_M**2
) / _WGS84_SEMI_MINOR_AXIS_M**2
_POLE_ECEF_RADIUS_M = np.float64(1e-9)


def wgs84_to_ecef(
    longitude_deg: npt.NDArray[np.float64],
    latitude_deg: npt.NDArray[np.float64],
    altitude_m: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert WGS-84 longitude/latitude degrees and ellipsoidal altitude metres to ECEF XYZ metres."""
    longitude_rad = np.deg2rad(longitude_deg)
    latitude_rad = np.deg2rad(latitude_deg)
    sin_latitude = np.sin(latitude_rad)
    normal_radius_m = _WGS84_SEMI_MAJOR_AXIS_M / np.sqrt(1.0 - _WGS84_ECCENTRICITY_SQUARED * sin_latitude**2)
    ecef_x_m = (normal_radius_m + altitude_m) * np.cos(latitude_rad) * np.cos(longitude_rad)
    ecef_y_m = (normal_radius_m + altitude_m) * np.cos(latitude_rad) * np.sin(longitude_rad)
    ecef_z_m = (normal_radius_m * (1.0 - _WGS84_ECCENTRICITY_SQUARED) + altitude_m) * sin_latitude
    return ecef_x_m, ecef_y_m, ecef_z_m


def ecef_to_wgs84(
    ecef_x_m: npt.NDArray[np.float64],
    ecef_y_m: npt.NDArray[np.float64],
    ecef_z_m: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Convert ECEF XYZ metres to WGS-84 longitude/latitude degrees and ellipsoidal altitude metres."""
    horizontal_radius_m = np.hypot(ecef_x_m, ecef_y_m)
    auxiliary_angle = np.arctan2(
        _WGS84_SEMI_MAJOR_AXIS_M * ecef_z_m,
        _WGS84_SEMI_MINOR_AXIS_M * horizontal_radius_m,
    )
    latitude_rad = np.arctan2(
        ecef_z_m + _WGS84_SECOND_ECCENTRICITY_SQUARED * _WGS84_SEMI_MINOR_AXIS_M * np.sin(auxiliary_angle) ** 3,
        horizontal_radius_m - _WGS84_ECCENTRICITY_SQUARED * _WGS84_SEMI_MAJOR_AXIS_M * np.cos(auxiliary_angle) ** 3,
    )
    longitude_rad = np.arctan2(ecef_y_m, ecef_x_m)
    # NumPy can return scalars for zero-dimensional inputs. Pole adjustments need writable arrays.
    latitude_rad = np.asarray(latitude_rad)
    longitude_rad = np.asarray(longitude_rad)
    polar = horizontal_radius_m <= _POLE_ECEF_RADIUS_M
    latitude_rad[polar] = np.copysign(np.pi / 2.0, ecef_z_m[polar])
    longitude_rad[polar] = 0.0
    sin_latitude = np.sin(latitude_rad)
    altitude_m = (
        horizontal_radius_m * np.cos(latitude_rad)
        + ecef_z_m * sin_latitude
        - _WGS84_SEMI_MAJOR_AXIS_M * np.sqrt(1.0 - _WGS84_ECCENTRICITY_SQUARED * sin_latitude**2)
    )
    longitude_deg = np.rad2deg(longitude_rad, out=longitude_rad)
    latitude_deg = np.rad2deg(latitude_rad, out=latitude_rad)
    return longitude_deg, latitude_deg, np.asarray(altitude_m)


def ecef_to_enu_matrix(ref_lat_deg: float, ref_lon_deg: float) -> npt.NDArray[np.float64]:
    """Rotation from ECEF to the ENU frame tangent at the reference geodetic point."""
    lat, lon = math.radians(ref_lat_deg), math.radians(ref_lon_deg)
    sin_lat, cos_lat, sin_lon, cos_lon = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    return np.array(
        [
            [-sin_lon, cos_lon, 0.0],
            [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
            [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
        ],
        dtype=np.float64,
    )


def geodetic_to_enu(  # noqa: PLR0913
    lat_deg: npt.NDArray[np.float64],
    lon_deg: npt.NDArray[np.float64],
    height_m: npt.NDArray[np.float64],
    anchor_lat_deg: float,
    anchor_lon_deg: float,
    anchor_height_m: float,
) -> npt.NDArray[np.float64]:
    """Convert WGS-84 latitude/longitude degrees and ellipsoidal heights to (N, 3) ENU metres.

    All positions share the fixed ENU frame tangent at the supplied anchor.
    """
    x_m, y_m, z_m = wgs84_to_ecef(lon_deg, lat_deg, height_m)
    anchor_x_m, anchor_y_m, anchor_z_m = wgs84_to_ecef(
        np.array([anchor_lon_deg]), np.array([anchor_lat_deg]), np.array([anchor_height_m])
    )
    delta = np.column_stack([x_m - anchor_x_m, y_m - anchor_y_m, z_m - anchor_z_m])
    enu: npt.NDArray[np.float64] = delta @ ecef_to_enu_matrix(anchor_lat_deg, anchor_lon_deg).T
    return enu
