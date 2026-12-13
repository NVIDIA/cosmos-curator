# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native data and explicitly derived pose sensors remain independently accessible."""

from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType

import attrs
import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.sensors.contracts import Packet, StreamMetadata, TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory, EnuOrigin
from cosmos_curator.sensors.data.novatel import NovatelInspvaxData, _novatel_attitude_to_enu_matrix
from cosmos_curator.sensors.decoders.batch_conversion import BatchConversionDecoder
from cosmos_curator.sensors.decoders.novatel import NovatelEdieDecoder
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.decoders.novatel_fixtures import _FIELDS, build_inspvax_message


@dataclass
class Packets:
    """Two valid public OEM7 messages; no proprietary recording dependency."""

    def scan(self) -> Iterator[Packet]:
        """Yield source observations with deliberately unrelated recorder time."""
        for i in range(2):
            yield Packet(
                build_inspvax_message(ms=123456 + i * 10),
                StreamMetadata(0, "gps", "novatel.oem7.binary"),
                MappingProxyType({"log_time_ns": 1000 + i}),
                i,
            )


def native() -> NovatelInspvaxData:
    """Read both source poses in their native clock."""
    axis = TimeAxis("sensor_timestamp_ns", "gps_reference")
    sensor = Sensor(
        packets=Packets(), decoder=NovatelEdieDecoder(data_type=NovatelInspvaxData, time_axes=[axis]), time_axis=axis
    )
    with closing(sensor.iter_batches(2)) as batches:
        return next(batches)


def origin() -> EnuOrigin:
    """Use the fixture's geodetic position as an explicitly chosen origin."""
    return EnuOrigin(
        _FIELDS["latitude_deg"], _FIELDS["longitude_deg"], _FIELDS["height_msl_m"] + _FIELDS["undulation_m"]
    )


def test_pose_sensor_is_an_explicit_batch_transform_with_stable_origin() -> None:
    """Batch boundaries cannot silently choose different origins or clocks."""
    axis = TimeAxis("sensor_timestamp_ns", "gps_reference")
    source = native()
    convert = partial(NovatelInspvaxData.to_enu, origin=origin(), body_frame="ins")
    poses = convert(source)
    sensor = Sensor(
        packets=Packets(),
        decoder=BatchConversionDecoder(NovatelEdieDecoder(data_type=NovatelInspvaxData, time_axes=[axis]), convert),
        time_axis=axis,
    )
    with closing(sensor.iter_batches()) as batches:
        rows = list(batches)
    np.testing.assert_array_equal(np.concatenate([r.pose.positions_m for r in rows]), poses.pose.positions_m)
    np.testing.assert_array_equal(poses.sensor_timestamps_ns, source.sensor_timestamps_ns)
    assert not hasattr(poses, "host_timestamps_ns")
    np.testing.assert_allclose(poses.pose.positions_m, 0, atol=1e-8)
    assert poses.pose.frame == "world_enu"
    assert poses.pose.body_frame == "ins"


@pytest.mark.parametrize(
    ("latitude_deg", "longitude_deg", "origin_from_local"),
    [
        (0.0, 0.0, np.eye(3)),
        (0.0, 90.0, np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])),
        (90.0, 0.0, np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])),
    ],
)
@pytest.mark.parametrize("azimuth_deg", [0.0, 90.0])
def test_pose_orientation_uses_the_origin_enu_frame(
    latitude_deg: float,
    longitude_deg: float,
    origin_from_local: npt.NDArray[np.float64],
    azimuth_deg: float,
) -> None:
    """Known equator/pole bases expose tangent-frame errors and rotation order."""
    source = native()
    source = replace(
        source,
        pose=replace(
            source.pose,
            latitude_deg=np.full(len(source), latitude_deg),
            longitude_deg=np.full(len(source), longitude_deg),
            roll_deg=np.zeros(len(source)),
            pitch_deg=np.zeros(len(source)),
            azimuth_deg=np.full(len(source), azimuth_deg),
        ),
    )
    poses = source.to_enu(body_frame="ins_output", origin=EnuOrigin(0.0, 0.0, 0.0)).to_trajectory(
        pose_valid=source.ins_status == 3
    )
    local_from_body = (
        np.eye(3) if azimuth_deg == 0.0 else np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    )
    for matrix in poses.as_homogeneous_matrices():
        np.testing.assert_allclose(matrix[:3, :3], origin_from_local @ local_from_body, atol=1e-12)
    np.testing.assert_array_equal(poses.sensor_timestamps_ns, source.sensor_timestamps_ns)
    assert poses.clock == "gps_reference"


def test_native_invalid_values_survive_while_derived_pose_is_masked() -> None:
    """The native reader does not replace source values or filter INS status."""
    source = native()
    values = source.pose.latitude_deg.copy()
    values[1] = np.nan
    invalid = replace(source, pose=replace(source.pose, latitude_deg=values))
    poses = invalid.to_enu(origin=origin(), body_frame="ins").to_trajectory(pose_valid=invalid.ins_status == 3)
    assert np.isnan(invalid.pose.latitude_deg[1])
    np.testing.assert_array_equal(poses.pose_valid, [True, False])
    np.testing.assert_array_equal(poses.positions_m[1], 0)
    np.testing.assert_array_equal(poses.orientations_xyzw[1], [0, 0, 0, 1])
    nonfinite_height = replace(source, undulation_m=np.full(2, np.inf, dtype=np.float32))
    masked = nonfinite_height.to_enu(origin=origin(), body_frame="ins").to_trajectory(
        pose_valid=nonfinite_height.ins_status == 3
    )
    np.testing.assert_array_equal(masked.pose_valid, np.zeros(2, dtype=bool))


def test_representation_adapter_rejects_timestamp_rewriting() -> None:
    """A pose conversion cannot silently change the clock declared by its decoder."""
    axis = TimeAxis("sensor_timestamp_ns", "gps_reference")
    source = NovatelEdieDecoder(data_type=NovatelInspvaxData, time_axes=[axis])

    def wrong_clock(batch: NovatelInspvaxData) -> EgoTrajectory:
        poses = batch.to_enu(origin=origin(), body_frame="ins").to_trajectory(pose_valid=batch.ins_status == 3)
        return attrs.evolve(poses, align_timestamps_ns=poses.align_timestamps_ns + 1)

    sensor = Sensor(packets=Packets(), decoder=BatchConversionDecoder(source, wrong_clock), time_axis=axis)
    with closing(sensor.iter_batches(2)) as batches, pytest.raises(ValueError, match="clock mapping is separate"):
        next(batches)


def test_zero_attitude_is_identity() -> None:
    """Zero roll/pitch/azimuth leaves the body aligned with ENU (forward = North)."""
    assert np.allclose(_novatel_attitude_to_enu_matrix(0.0, 0.0, 0.0), np.eye(3), atol=1e-12)


def test_azimuth_points_forward_east() -> None:
    """Azimuth 90 deg (heading East) rotates forward (+Y body) to +E."""
    r = _novatel_attitude_to_enu_matrix(0.0, 0.0, 90.0)
    forward_enu = r @ np.array([0.0, 1.0, 0.0])  # body forward
    assert np.allclose(forward_enu, [1.0, 0.0, 0.0], atol=1e-9)


@pytest.mark.parametrize(
    ("roll_deg", "pitch_deg", "expected"),
    [
        pytest.param(90.0, 0.0, [[0, 0, 1], [0, 1, 0], [-1, 0, 0]], id="roll-right-to-down"),
        pytest.param(0.0, 90.0, [[1, 0, 0], [0, 0, -1], [0, 1, 0]], id="pitch-forward-to-up"),
        pytest.param(90.0, 90.0, [[0, 0, 1], [1, 0, 0], [0, 1, 0]], id="pitch-times-roll"),
    ],
)
def test_roll_pitch_follow_rfu_convention(roll_deg: float, pitch_deg: float, expected: list[list[int]]) -> None:
    """Independent basis-vector expectations fix rotation signs and composition order."""
    np.testing.assert_allclose(_novatel_attitude_to_enu_matrix(roll_deg, pitch_deg, 0.0), expected, rtol=0, atol=1e-12)


def _quat_rotate(quat: npt.NDArray[np.float64], vec: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Rotate ``vec`` by unit quaternion ``quat`` in (x, y, z, w) order."""
    xyz = quat[:3]
    t = 2.0 * np.cross(xyz, vec)
    rotated: npt.NDArray[np.float64] = vec + quat[3] * t + np.cross(xyz, t)
    return rotated


def test_pose_quaternion_preserves_nonzero_receiver_attitude() -> None:
    """The derived quaternion rotates basis vectors as the established receiver convention requires."""
    source = native()
    source = replace(
        source,
        pose=replace(
            source.pose,
            roll_deg=np.full(len(source), 3.0),
            pitch_deg=np.full(len(source), -4.0),
            azimuth_deg=np.full(len(source), 200.0),
        ),
    )
    poses = source.to_enu(body_frame="ins_output", origin=origin()).to_trajectory(pose_valid=source.ins_status == 3)
    expected = np.array(
        [
            [-0.9371561672279766, -0.34118699944639963, -0.07300513430801411],
            [0.344982019886734, -0.9374035767904598, -0.04755985886565878],
            [-0.05220846848393199, -0.0697564737441253, 0.9961969233988566],
        ]
    )
    for quaternion in poses.orientations_xyzw:
        assert np.linalg.norm(quaternion) == pytest.approx(1.0)
        for axis in np.eye(3):
            assert np.allclose(_quat_rotate(quaternion, axis), expected @ axis, atol=1e-9)
