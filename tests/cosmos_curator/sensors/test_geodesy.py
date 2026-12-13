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

"""Geographic conversions preserve WGS-84 positions and local ENU axis conventions."""

import numpy as np
import pytest

from cosmos_curator.sensors.geodesy import ecef_to_wgs84, geodetic_to_enu, wgs84_to_ecef

_ANCHOR = (33.1, -117.1, 100.0)


@pytest.mark.parametrize(
    ("latitude_deg", "longitude_deg", "height_m", "expected_m"),
    [
        (0.0, 0.0, 0.0, [6378137.0, 0.0, 0.0]),
        (0.0, 90.0, 123.0, [0.0, 6378260.0, 0.0]),
        (90.0, 0.0, 0.0, [0.0, 0.0, 6356752.314245179]),
        (-90.0, 0.0, 123.0, [0.0, 0.0, -6356875.314245179]),
    ],
)
def test_wgs84_axis_positions(
    latitude_deg: float, longitude_deg: float, height_m: float, expected_m: list[float]
) -> None:
    """Known ellipsoid axes constrain degree units, height, coordinate order and signs."""
    np.testing.assert_allclose(
        np.array(wgs84_to_ecef(np.array([longitude_deg]), np.array([latitude_deg]), np.array([height_m])))[:, 0],
        expected_m,
        rtol=0,
        atol=1e-8,
    )


def test_geodetic_to_enu_anchor_is_origin() -> None:
    """The anchor point maps to the ENU origin."""
    enu = geodetic_to_enu(*(np.array([value]) for value in _ANCHOR), *_ANCHOR)[0]
    assert np.allclose(enu, 0.0, atol=1e-6)


def test_geodetic_to_enu_north_and_east_offsets() -> None:
    """A small north/east offset lands on the +N / +E axes with sane magnitude."""
    north = geodetic_to_enu(np.array([_ANCHOR[0] + 0.001]), np.array([_ANCHOR[1]]), np.array([_ANCHOR[2]]), *_ANCHOR)[0]
    assert north[1] == pytest.approx(111.0, abs=2.0)  # ~111 m per 0.001 deg lat
    assert abs(north[0]) < 1e-3
    east = geodetic_to_enu(np.array([_ANCHOR[0]]), np.array([_ANCHOR[1] + 0.001]), np.array([_ANCHOR[2]]), *_ANCHOR)[0]
    assert east[0] > 90.0  # ~93 m at this latitude
    assert abs(east[1]) < 0.5


@pytest.mark.parametrize("shape", [(), (1,)], ids=["0d", "vector"])
@pytest.mark.parametrize(
    ("position_m", "expected"),
    [
        ((6378137.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, -6356875.314245179), (0.0, -90.0, 123.0)),
    ],
    ids=["equator", "south-pole"],
)
def test_ecef_inverse_preserves_single_point_array_shape(
    shape: tuple[int, ...], position_m: tuple[float, float, float], expected: tuple[float, float, float]
) -> None:
    """Both NumPy shapes yield arrays with the known coordinates."""
    x_m, y_m, z_m = (np.full(shape, value, dtype=np.float64) for value in position_m)
    for result, value in zip(ecef_to_wgs84(x_m, y_m, z_m), expected, strict=True):
        assert isinstance(result, np.ndarray)
        assert result.shape == shape
        assert result.dtype == np.float64
        np.testing.assert_allclose(result, value, rtol=0, atol=1e-8)


def test_ecef_inverse_recovers_altitude_near_but_not_on_the_polar_axis() -> None:
    """The inverse conversion avoids a near-axis altitude cancellation error."""
    latitude_deg = np.array([90.0 - np.rad2deg(1e-10)], dtype=np.float64)
    longitude_deg = np.array([0.0], dtype=np.float64)
    altitude_m = np.array([123.0], dtype=np.float64)
    ecef_x_m, ecef_y_m, ecef_z_m = wgs84_to_ecef(longitude_deg, latitude_deg, altitude_m)

    recovered_longitude_deg, recovered_latitude_deg, recovered_altitude_m = ecef_to_wgs84(
        ecef_x_m,
        ecef_y_m,
        ecef_z_m,
    )

    np.testing.assert_allclose(recovered_longitude_deg, longitude_deg, atol=1e-10)
    np.testing.assert_allclose(recovered_latitude_deg, latitude_deg, atol=1e-10)
    np.testing.assert_allclose(recovered_altitude_m, altitude_m, atol=1e-6)


def test_geodetic_batch_uses_one_fixed_enu_origin() -> None:
    """Rows at and far from the anchor retain the established ENU positions and order."""
    positions = geodetic_to_enu(
        np.array([_ANCHOR[0], 34.2]),
        np.array([_ANCHOR[1], -118.2]),
        np.array([_ANCHOR[2], 251.2]),
        *_ANCHOR,
    )
    np.testing.assert_allclose(positions[0], 0.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        positions[1], [-101382.2388680867, 122536.5127453794, -1835.3275632613768], rtol=0, atol=1e-6
    )


def test_empty_geodetic_batch_has_xyz_columns() -> None:
    """A batch without usable positions still has a well-defined output shape."""
    empty = np.empty(0, dtype=np.float64)
    result = geodetic_to_enu(empty, empty, empty, *_ANCHOR)
    assert result.shape == (0, 3)
    assert result.dtype == np.float64
