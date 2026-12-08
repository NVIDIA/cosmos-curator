# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read native NCore archives without changing their bytes or borrowing their lifetime."""

from collections.abc import Buffer
from io import BytesIO, RawIOBase
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from ncore.data.v4 import PosesComponent, SequenceComponentGroupsWriter
from ncore.impl.common.transformations import HalfClosedInterval, PoseGraphInterpolator
from ncore.impl.data import stores
from upath import UPath

from cosmos_curator.sensors.calibration.application import rotate_imu
from cosmos_curator.sensors.calibration.itar import StaticRelationship, read_itar_extrinsics
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.data.imu import ImuData
from tests.cosmos_curator.sensors.test_sensor import _EPOCH, _recording, _sensor


class _FuturePosesWriter(PosesComponent.Writer):
    @staticmethod
    def get_component_version() -> str:
        """Emit a component that only a future NCore version can interpret."""
        return "future"


class _ShortReadStream(RawIOBase):
    """A seekable stream that can serve only 4 KiB from each read."""

    def __init__(self, data: bytes) -> None:
        super().__init__()
        self._data = BytesIO(data)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._data.seek(offset, whence)

    def tell(self) -> int:
        return self._data.tell()

    def readinto(self, buffer: Buffer) -> int:
        return self._data.readinto(memoryview(buffer)[:4096])


def _archive(
    directory: Path, name: str, source: str, target: str, matrix: npt.NDArray[np.float32 | np.float64]
) -> Path:
    writer = SequenceComponentGroupsWriter(UPath(directory), name, "sequence", HalfClosedInterval(50, 52), {})
    writer.register_component_writer(PosesComponent.Writer, name).store_static_pose(source, target, matrix)
    writer.register_component_writer(_FuturePosesWriter, "alternative").store_static_pose(source, target, np.eye(4))
    writer.register_component_writer(PosesComponent.Writer, "trajectory").store_dynamic_pose(
        source, target, np.stack([matrix, matrix]), np.array([50, 51], dtype=np.uint64)
    )
    [path] = writer.finalize()
    return Path(path)


@pytest.mark.parametrize("consolidated", [True, False])
def test_itar_composes_mounting_and_correction_across_archives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, consolidated: bool
) -> None:
    """Two noncommuting transforms establish direction, inversion and archive ownership."""
    if not consolidated:
        monkeypatch.setattr(stores, "consolidate_compressed_metadata", lambda _store: None)
    correction = np.array([[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]], dtype=np.float32)
    mounting = np.array([[1, 0, 0, 7], [0, 0, -1, 11], [0, 1, 0, 13], [0, 0, 0, 1]], dtype=np.float32)
    correction_path = _archive(tmp_path, "correction", "camera", "mount", correction)
    mounting_path = _archive(tmp_path, "mounting", "mount", "rig", mounting)
    with _ShortReadStream(correction_path.read_bytes()) as first, mounting_path.open("rb") as second:
        first.seek(5)
        second.seek(11)
        archives = [(first, [("correction", "camera", "mount")]), (second, [("mounting", "mount", "rig")])]
        result = read_itar_extrinsics(archives, source_frame="camera", target_frame="rig")
        inverse = read_itar_extrinsics(archives, source_frame="rig", target_frame="camera")
        assert (first.tell(), second.tell()) == (5, 11)
        assert not first.closed
        assert not second.closed
    assert isinstance(result, PoseGraphInterpolator.Edge)
    assert (result.source_node, result.target_node, result.timestamps_us) == ("camera", "rig", None)
    assert result.T_source_target.dtype == np.float64
    np.testing.assert_allclose(result.T_source_target, mounting @ correction)
    np.testing.assert_allclose(inverse.T_source_target, np.linalg.inv(mounting @ correction))


@pytest.mark.parametrize(
    ("relationships", "message"),
    [
        ([], "at least one"),
        ([("missing", "camera", "rig")], "No pose component"),
        ([("alternative", "camera", "rig")], "Unsupported pose component version"),
        ([("trajectory", "camera", "rig")], "No static pose"),
        ([("mounting", "rig", "camera")], "No static pose"),
        ([("mounting", "camera", "rig")] * 2, "Pose graph contains cycles"),
    ],
)
def test_itar_requires_explicit_static_relationships(
    tmp_path: Path, relationships: list[StaticRelationship], message: str
) -> None:
    """A failed selection leaves the borrowed stream open and at its original position."""
    path = _archive(tmp_path, "mounting", "camera", "rig", np.eye(4))
    with path.open("rb") as source:
        source.seek(9)
        with pytest.raises(ValueError, match=message):
            read_itar_extrinsics([(source, relationships)], source_frame="camera", target_frame="rig")
        assert source.tell() == 9


def test_itar_rejects_nonarchive_stream() -> None:
    """Format errors fail without substituting a mounting or owning the stream."""
    with BytesIO(b"not an ITAR") as source:
        source.seek(5)
        with pytest.raises(ValueError, match="Invalid NCore V4 ITAR"):
            read_itar_extrinsics([(source, [("mounting", "camera", "rig")])], source_frame="camera", target_frame="rig")
        assert source.tell() == 5


def test_sensor_uses_native_itar_after_archive_is_closed(tmp_path: Path) -> None:
    """Pass an ITAR mounting directly into an existing composable sensor."""
    transform = np.eye(4)
    transform[:3, 3] = [1, 2, 3]
    path = _archive(tmp_path, "mounting", "imu", "rig", transform)
    with path.open("rb") as archive:
        mounting = read_itar_extrinsics(
            [(archive, [("mounting", "imu", "rig")])], source_frame="imu", target_frame="rig"
        )

    source, channels = _recording(indexed=True)
    with source, McapContainer(source) as container:
        sensor = _sensor(container, channels, "imu", extrinsics=mounting)
        (batch,) = sensor.read(_EPOCH + 20, _EPOCH + 30)
    assert batch.extrinsics is mounting
    np.testing.assert_array_equal(batch.extrinsics.T_source_target, transform)
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, [_EPOCH + 20])


@pytest.mark.parametrize(
    ("angle_rad", "expected_y"),
    [(np.pi / 2, 2.0), (np.pi / 2 + 1e-5, np.nan)],
    ids=["quarter-turn-roundoff", "off-axis-rotation"],
)
def test_float32_itar_mounting_preserves_imu_axis_validity(tmp_path: Path, angle_rad: float, expected_y: float) -> None:
    """Ignore quarter-turn rounding without masking a real dependency on a missing axis."""
    angle = np.float32(angle_rad)
    sine, cosine = np.sin(angle), np.cos(angle)
    matrix = np.eye(4, dtype=np.float32)
    matrix[:2, :2] = [[cosine, -sine], [sine, cosine]]
    path = _archive(tmp_path, "mounting", "imu", "rig", matrix)
    with path.open("rb") as archive:
        mounting = read_itar_extrinsics(
            [(archive, [("mounting", "imu", "rig")])], source_frame="imu", target_frame="rig"
        )
    timestamps = np.array([_EPOCH], dtype=np.int64)
    source = ImuData(
        timestamps,
        timestamps,
        np.array([[2.0, np.nan, 4.0]]),
        np.zeros((1, 3)),
        clock="test_clock",
        angular_velocity_valid=np.array([[True, False, True]]),
        axes_frame="imu",
        extrinsics=mounting,
    )
    expected = np.array([[np.nan, expected_y, 4.0]])
    result = rotate_imu(source)
    np.testing.assert_allclose(result.angular_velocity_rad_s, expected)
    np.testing.assert_array_equal(result.angular_velocity_valid, np.isfinite(expected))
