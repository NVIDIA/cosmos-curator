# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hesai sensor intrinsic parameter validation and construction."""

import csv
import io
from collections.abc import Sequence
from math import isfinite
from typing import TYPE_CHECKING

from google.protobuf.message import DecodeError

from cosmos_curator.sensors.schemas.hesai_intrinsics_pb2 import HesaiP128Intrinsics

if TYPE_CHECKING:
    from cosmos_curator.sensors.containers.mcap.container import McapContainer

HESAI_P128_INTRINSICS_SCHEMA = "cosmos_curator.sensors.lidar.v1.HesaiP128Intrinsics"
_LASER_COUNT = 128
_MAX_INTRINSICS_BYTES = 64 * 1024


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


def _intrinsics_from_csv(text: str) -> HesaiP128Intrinsics:
    if len(text) > _MAX_INTRINSICS_BYTES or not text.isascii():
        msg = "P128 intrinsics CSV must be ASCII and at most 64 KiB"
        raise ValueError(msg)
    intrinsics = HesaiP128Intrinsics(schema_version=1)
    try:
        for row in csv.DictReader(io.StringIO(text)):
            intrinsics.lasers.add(
                laser_id=int(row["Channel"]),
                elevation_deg=float(row["Elevation"]),
                azimuth_offset_deg=float(row["Azimuth"]),
            )
    except (KeyError, TypeError, ValueError, OverflowError, csv.Error) as error:
        msg = "Invalid P128 intrinsics CSV"
        raise ValueError(msg) from error
    validate_hesai_p128_intrinsics(intrinsics)
    return intrinsics


def hesai_p128_intrinsics_from_mcap(container: "McapContainer", *, channel_id: int) -> HesaiP128Intrinsics:
    """Read P128 intrinsics from a channel's attachment or legacy CSV metadata."""
    stream = container.streams.get(channel_id)
    if stream is None or stream.encoding != "hesai.pandar.udp" or container.channel_schema_id(channel_id) != 0:
        msg = f"P128 intrinsics require a schemaless hesai.pandar.udp channel, got channel {channel_id}"
        raise ValueError(msg)
    metadata = container.channel_metadata(channel_id)
    if "intrinsics_attachment" not in metadata:
        if "calibration_csv" in metadata:
            return _intrinsics_from_csv(metadata["calibration_csv"])
        msg = f"P128 channel {channel_id} has no intrinsics attachment or legacy calibration_csv"
        raise ValueError(msg)
    if (
        metadata.get("intrinsics_schema") != HESAI_P128_INTRINSICS_SCHEMA
        or metadata.get("sensor_model") != "Pandar128E3X"
    ):
        msg = f"Unsupported P128 intrinsics schema or sensor model for channel {channel_id}"
        raise ValueError(msg)
    attachment = container.attachment(metadata["intrinsics_attachment"], max_bytes=_MAX_INTRINSICS_BYTES)
    if attachment.media_type != "application/protobuf":
        msg = "P128 intrinsics attachment requires application/protobuf"
        raise ValueError(msg)
    intrinsics = HesaiP128Intrinsics()
    try:
        intrinsics.ParseFromString(attachment.data)
    except DecodeError as error:
        msg = "Invalid P128 intrinsics protobuf"
        raise ValueError(msg) from error
    validate_hesai_p128_intrinsics(intrinsics)
    return intrinsics
