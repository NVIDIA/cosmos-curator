# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hesai sensor intrinsic parameter validation and construction."""

from collections.abc import Sequence
from math import isfinite

from cosmos_curator.sensors.schemas.hesai_intrinsics_pb2 import HesaiP128Intrinsics

_LASER_COUNT = 128


def validate_hesai_p128_intrinsics(intrinsics: object) -> None:
    """Require every laser and both finite angles, preserving valid signed zero values."""
    if not isinstance(intrinsics, HesaiP128Intrinsics):
        msg = "Expected a HesaiP128Intrinsics protobuf"
        raise TypeError(msg)
    if intrinsics.schema_version != 1:
        msg = f"Unsupported P128 intrinsics schema_version: {intrinsics.schema_version}"
        raise ValueError(msg)
    if len(intrinsics.lasers) != _LASER_COUNT or {laser.laser_id for laser in intrinsics.lasers} != set(
        range(1, _LASER_COUNT + 1)
    ):
        msg = "P128 intrinsics require exactly laser IDs 1 through 128, without duplicates"
        raise ValueError(msg)
    for laser in intrinsics.lasers:
        if any(
            not laser.HasField(field) or not isfinite(getattr(laser, field))
            for field in ("elevation_deg", "azimuth_offset_deg")
        ):
            msg = f"P128 intrinsics laser {laser.laser_id} requires finite elevation and azimuth angles"
            raise ValueError(msg)


def hesai_p128_intrinsics_from_angles(
    elevations_deg: Sequence[float], azimuth_offsets_deg: Sequence[float]
) -> HesaiP128Intrinsics:
    """Build intrinsic parameters from angle arrays ordered by laser IDs 1 through 128."""
    if len(elevations_deg) != _LASER_COUNT or len(azimuth_offsets_deg) != _LASER_COUNT:
        msg = "P128 intrinsics require 128 elevation and azimuth angles"
        raise ValueError(msg)
    result = HesaiP128Intrinsics(schema_version=1)
    for laser_id, (elevation, azimuth) in enumerate(zip(elevations_deg, azimuth_offsets_deg, strict=True), start=1):
        result.lasers.add(laser_id=laser_id, elevation_deg=elevation, azimuth_offset_deg=azimuth)
    validate_hesai_p128_intrinsics(result)
    return result
