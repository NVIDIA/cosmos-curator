# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hesai P128 intrinsics construction, validation, and MCAP lookup."""

import io
import struct

import pytest
from mcap.reader import make_reader
from mcap.stream_reader import CRCValidationError
from mcap.writer import IndexType, Writer

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.intrinsics.hesai import (
    hesai_p128_intrinsics_from_angles,
    hesai_p128_intrinsics_from_mcap,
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


def _attachment_metadata(name: str) -> dict[str, str]:
    return {
        "sensor_model": "Pandar128E3X",
        "intrinsics_attachment": name,
        "intrinsics_schema": "cosmos_curator.sensors.lidar.v1.HesaiP128Intrinsics",
    }


def _recording(
    *, indexed: bool, copies: int = 1, payload: bytes | None = None, schema_name: str | None = None
) -> bytes:
    sink = io.BytesIO()
    writer = Writer(
        sink,
        index_types=IndexType.ALL if indexed else IndexType.NONE,
        repeat_channels=indexed,
        repeat_schemas=indexed,
        use_statistics=indexed,
        use_summary_offsets=indexed,
    )
    writer.start()
    schema_id = writer.register_schema(schema_name, "", b"") if schema_name is not None else 0
    for sensor in (1, 2):
        name = f"intrinsics/p128-{sensor}.pb"
        channel = writer.register_channel(f"/lidar/{sensor}", "hesai.pandar.udp", schema_id, _attachment_metadata(name))
        value = intrinsics()
        value.lasers[1].elevation_deg = sensor
        encoded = value.SerializeToString() if payload is None else payload
        for _ in range(copies):
            writer.add_attachment(0, 0, name, "application/protobuf", encoded)
        writer.add_message(channel, 1, b"udp bytes", 1)
    writer.finish()
    return sink.getvalue()


@pytest.mark.parametrize("indexed", [True, False])
def test_reads_the_selected_channels_intrinsics(*, indexed: bool) -> None:
    """Each channel resolves its own calibration, preserving the serialized float32 values."""
    source = io.BytesIO(_recording(indexed=indexed))
    with McapContainer(source) as container:
        for channel_id in (2, 1):
            expected = intrinsics()
            expected.lasers[1].elevation_deg = channel_id
            actual = hesai_p128_intrinsics_from_mcap(container, channel_id=channel_id)
            assert actual.SerializeToString() == expected.SerializeToString()
            assert next(container.packets(channel_id=channel_id).scan()).data == b"udp bytes"
    assert not source.closed


@pytest.mark.parametrize("indexed", [True, False])
def test_rejects_channel_with_an_unnamed_schema(*, indexed: bool) -> None:
    """Reject a channel whose schema has an empty name."""
    with (
        McapContainer(io.BytesIO(_recording(indexed=indexed, schema_name=""))) as container,
        pytest.raises(ValueError, match="schemaless"),
    ):
        hesai_p128_intrinsics_from_mcap(container, channel_id=1)


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("copies", [0, 2])
def test_rejects_missing_or_duplicate_attachments(*, indexed: bool, copies: int) -> None:
    """An explicit reference must identify exactly one attachment."""
    with (
        McapContainer(io.BytesIO(_recording(indexed=indexed, copies=copies))) as container,
        pytest.raises(ValueError, match="exactly one attachment"),
    ):
        hesai_p128_intrinsics_from_mcap(container, channel_id=1)


@pytest.mark.parametrize("indexed", [True, False])
def test_rejects_oversized_attachment_before_reading_its_data(*, indexed: bool) -> None:
    """Enforce the data limit before reading a payload that is one byte too large."""

    class CountingSource(io.BytesIO):
        bytes_read = 0

        def read(self, size: int = -1) -> bytes:
            data = super().read(size)
            self.bytes_read += len(data)
            return data

    source = CountingSource(_recording(indexed=indexed, payload=b"x" * (64 * 1024 + 1)))
    with McapContainer(source) as container:
        source.bytes_read = 0
        with pytest.raises(ValueError, match="byte limit"):
            hesai_p128_intrinsics_from_mcap(container, channel_id=1)
        assert source.bytes_read < 64 * 1024


@pytest.mark.parametrize("indexed", [True, False])
def test_reads_complete_attachment_from_short_reads(*, indexed: bool) -> None:
    """A short read from a borrowed stream can be followed by more data."""

    class ShortReadingSource(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            return super().read(min(size, 4096))

    payload = b"x" * 4096 + b"y" * 4096
    source = ShortReadingSource(_recording(indexed=indexed, payload=payload))
    with McapContainer(source) as container:
        attachment = container.attachment("intrinsics/p128-1.pb", max_bytes=len(payload))
        assert attachment.data == payload


def test_rejects_attachment_checksum_mismatch() -> None:
    """MCAP validates the native attachment checksum even when its protobuf still parses."""
    data = bytearray(_recording(indexed=True))
    summary = make_reader(io.BytesIO(data)).get_summary()
    assert summary is not None
    entry = summary.attachment_indexes[0]
    data[entry.offset + entry.length - 5] ^= 1
    with McapContainer(io.BytesIO(data)) as container, pytest.raises(CRCValidationError):
        hesai_p128_intrinsics_from_mcap(container, channel_id=1)


def test_rejects_invalid_intrinsics_protobuf() -> None:
    """A valid attachment envelope cannot make malformed intrinsics usable."""
    with (
        McapContainer(io.BytesIO(_recording(indexed=True, payload=b"not protobuf"))) as container,
        pytest.raises(ValueError, match="Invalid P128 intrinsics protobuf"),
    ):
        hesai_p128_intrinsics_from_mcap(container, channel_id=1)


@pytest.mark.parametrize("broken_binary", [False, True])
def test_legacy_csv_when_no_binary_reference(*, broken_binary: bool) -> None:
    """Use older CSV metadata only when the selected channel has no binary reference."""
    sink = io.BytesIO()
    writer = Writer(sink)
    writer.start()
    metadata = {"calibration_csv": "Channel,Elevation,Azimuth\n" + "".join(f"{ring},0,0\n" for ring in range(1, 129))}
    if broken_binary:
        metadata.update(_attachment_metadata("missing.pb"))
    channel = writer.register_channel("/lidar", "hesai.pandar.udp", 0, metadata)
    writer.finish()
    with McapContainer(io.BytesIO(sink.getvalue())) as container:
        if broken_binary:
            with pytest.raises(ValueError, match="exactly one attachment"):
                hesai_p128_intrinsics_from_mcap(container, channel_id=channel)
        else:
            actual = hesai_p128_intrinsics_from_mcap(container, channel_id=channel)
            expected = hesai_p128_intrinsics_from_angles([0.0] * 128, [0.0] * 128)
            assert actual.SerializeToString() == expected.SerializeToString()
