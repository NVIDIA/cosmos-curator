# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hesai P128 angle construction and intrinsics validation."""

import struct

import pytest

from cosmos_curator.sensors.intrinsics.hesai import (
    hesai_p128_intrinsics_from_angles,
    validate_hesai_p128_intrinsics,
)
from cosmos_curator.sensors.schemas.hesai_intrinsics_pb2 import HesaiP128Intrinsics


def intrinsics() -> HesaiP128Intrinsics:
    """Use nonzero corrections and signed zero to catch lossy/default-filled conversions."""
    result = HesaiP128Intrinsics(schema_version=1)
    for laser_id in range(1, 129):
        result.lasers.add(
            laser_id=laser_id, elevation_deg=-0.0 if laser_id == 1 else laser_id / 7, azimuth_offset_deg=-1 / 3
        )
    return result


def test_angle_arrays_preserve_float32_bits_and_laser_order() -> None:
    """Public construction preserves both ordered vectors, including signed zero."""
    original = intrinsics()
    elevations = tuple(laser.elevation_deg for laser in original.lasers)
    azimuths = tuple(laser.azimuth_offset_deg for laser in original.lasers)
    result = hesai_p128_intrinsics_from_angles(elevations, azimuths)
    assert result.schema_version == 1
    assert [laser.laser_id for laser in result.lasers] == list(range(1, 129))
    for laser, elevation, azimuth in zip(result.lasers, elevations, azimuths, strict=True):
        assert struct.pack("<ff", laser.elevation_deg, laser.azimuth_offset_deg) == struct.pack(
            "<ff", elevation, azimuth
        )


@pytest.mark.parametrize(("elevations", "azimuths"), [(127, 128), (128, 129), (127, 127)])
def test_angle_arrays_require_both_complete_vectors(elevations: int, azimuths: int) -> None:
    """Reject mismatched and equally incomplete vectors before assigning laser IDs."""
    with pytest.raises(ValueError, match="128 elevation and azimuth"):
        hesai_p128_intrinsics_from_angles((0.0,) * elevations, (0.0,) * azimuths)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
@pytest.mark.parametrize("vector", [0, 1])
def test_angle_arrays_reject_nonfinite_values(invalid: float, vector: int) -> None:
    """Both vectors retain the shared finite-angle validation."""
    angles = [[0.0] * 128, [0.0] * 128]
    angles[vector][0] = invalid
    with pytest.raises(ValueError, match="finite"):
        hesai_p128_intrinsics_from_angles(*angles)


@pytest.mark.parametrize("invalid", ["version", "duplicate", "missing", "absent", "nan", "inf"])
def test_rejects_invalid_calibration(invalid: str) -> None:
    """Present zero is valid; absent angles, invalid identity, and nonfinite values are not."""
    value = intrinsics()
    if invalid == "version":
        value.schema_version = 0
    elif invalid == "duplicate":
        value.lasers[0].laser_id = 2
    elif invalid == "missing":
        del value.lasers[-1]
    elif invalid == "absent":
        value.lasers[0].ClearField("elevation_deg")
    else:
        value.lasers[0].elevation_deg = float(invalid)
    with pytest.raises(ValueError, match="P128"):
        validate_hesai_p128_intrinsics(value)
