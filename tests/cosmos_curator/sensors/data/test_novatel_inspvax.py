# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""INSPVAX pose representations preserve receiver fields until explicit trajectory reduction."""

from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, fields, replace

import numpy as np
import pytest

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.contracts import Packet, TimeAxis
from cosmos_curator.sensors.data import novatel
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory, EnuOrigin
from cosmos_curator.sensors.decoders.batch_conversion import BatchConversionDecoder
from cosmos_curator.sensors.decoders.novatel import NovatelEdieDecoder
from cosmos_curator.sensors.sampling.ego_trajectory import EgoTrajectorySampler
from cosmos_curator.sensors.sampling.grid import SamplingGrid
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.decoders.novatel_fixtures import _FIELDS, build_inspvax_message
from tests.cosmos_curator.sensors.decoders.test_native_novatel import METADATA, short_packet

AXIS = TimeAxis("sensor_timestamp_ns", "receiver_gps_reference")
ORIGIN = EnuOrigin(37.4275, -122.1697, -17.75)


@dataclass
class Packets:
    """Replay independently bounded packet cursors over synthetic INSPVAX records."""

    milliseconds: tuple[int, ...] = (1000, 2000, 3000)
    statuses: tuple[int, ...] = (3, 1, 0xFFFFFFFF)

    def scan(self) -> Iterator[Packet]:
        """Preserve physical record order and caller-selected status words."""
        for i, (ms, status) in enumerate(zip(self.milliseconds, self.statuses, strict=True)):
            yield Packet(build_inspvax_message(ms=ms, ins_status=status), METADATA, {}, i)


def measurements(*, empty: bool = False) -> novatel.NovatelInspvaxData:
    """Read good, aligning and unknown solution states without selecting by quality."""
    decoder = NovatelEdieDecoder(data_type=novatel.NovatelInspvaxData, time_axes=[AXIS])
    packets = [
        Packet(build_inspvax_message(ms=1000 + i * 1000, ins_status=status), METADATA, {}, i)
        for i, status in enumerate([] if empty else [3, 1, 0xFFFFFFFF])
    ]
    batch = decoder.batch(list(decoder.decode(iter(packets))), time_axis=AXIS)
    return replace(batch, align_timestamps_ns=batch.sensor_timestamps_ns + 7)


def test_enu_conversion_requires_an_explicit_body_frame() -> None:
    """The recorded pose's moving frame must be identified by the caller."""
    with pytest.raises(TypeError, match="body_frame"):
        measurements().to_enu(origin=ORIGIN)


@pytest.mark.parametrize("body_frame", ["", None, 7])
def test_enu_conversion_rejects_invalid_body_frame_identifiers(body_frame: object) -> None:
    """Even empty pose batches cannot acquire an unusable frame identity."""
    with pytest.raises(ValueError, match="body_frame"):
        measurements(empty=True).to_enu(origin=ORIGIN, body_frame=body_frame)


def test_decoded_pose_and_receiver_columns_keep_wire_values_and_widths() -> None:
    """Reported body fields retain float/double/unsigned widths, including unknown status bits."""
    batch = measurements()
    assert isinstance(batch.pose, novatel.NovatelInspvaxGeodeticPose)
    for field in fields(batch.pose):
        column = getattr(batch.pose, field.name)
        np.testing.assert_array_equal(column, np.full(3, _FIELDS[field.name], dtype=np.float64))
        assert column.dtype == np.float64
        assert not column.flags.writeable
    for name in ("ins_status", "position_type", "ext_sol_status", "gps_milliseconds"):
        assert getattr(batch, name).dtype == np.uint32
    for name in ("position_type", "ext_sol_status", "time_since_update_s"):
        np.testing.assert_array_equal(getattr(batch, name), [_FIELDS[name]] * 3)
    for name in ("gps_week", "time_since_update_s"):
        assert getattr(batch, name).dtype == np.uint16
    assert batch.header_time_status.dtype == np.int16
    np.testing.assert_array_equal(batch.ins_status, [3, 1, 0xFFFFFFFF])
    for name in (
        "undulation_m",
        "latitude_std_m",
        "longitude_std_m",
        "height_std_m",
        "north_velocity_std_m_s",
        "east_velocity_std_m_s",
        "up_velocity_std_m_s",
        "roll_std_deg",
        "pitch_std_deg",
        "azimuth_std_deg",
    ):
        column = getattr(batch, name)
        np.testing.assert_array_equal(column, np.full(3, _FIELDS[name], dtype=np.float32))
        assert column.dtype == np.float32
    for name in ("north_velocity_m_s", "east_velocity_m_s", "up_velocity_m_s"):
        np.testing.assert_array_equal(getattr(batch, name), np.full(3, _FIELDS[name], dtype=np.float64))
    assert batch.sensor_timestamps_ns.dtype == batch.align_timestamps_ns.dtype == np.int64


def test_enu_conversion_keeps_all_common_arrays_and_status_associations() -> None:
    """Coordinate conversion changes the pose payload without discarding quality or uncertainty."""
    source = measurements()
    result = source.to_enu(origin=ORIGIN, body_frame="ins", world_frame="local_enu")
    assert isinstance(result, novatel.NovatelInspvaxData)
    assert isinstance(result.pose, novatel.NovatelInspvaxEnuPose)
    assert isinstance(source.pose, novatel.NovatelInspvaxGeodeticPose)
    assert result.pose.origin == ORIGIN
    assert result.pose.frame == "local_enu"
    assert result.pose.body_frame == "ins"
    np.testing.assert_allclose(result.pose.positions_m, 0, atol=1e-8)
    np.testing.assert_array_equal(result.pose.geometry_valid, [True, True, True])
    for field in fields(source):
        if field.name in {"pose", "clock"}:
            continue
        before, after = getattr(source, field.name), getattr(result, field.name)
        np.testing.assert_array_equal(after, before)
        assert after.dtype == before.dtype
        assert np.shares_memory(before, after)
        assert not after.flags.writeable
    assert result.clock == source.clock == AXIS.clock
    assert not result.pose.positions_m.flags.writeable
    assert not result.pose.orientations_xyzw.flags.writeable


def test_trajectory_reduction_requires_explicit_caller_validity() -> None:
    """Generic poses reflect caller policy while the INSPVAX batch preserves all receiver information."""
    enu = measurements().to_enu(body_frame="ins_output", origin=ORIGIN)
    with pytest.raises(TypeError, match="pose_valid"):
        enu.to_trajectory()
    accepted = np.isin(enu.ins_status, [3])
    trajectory = enu.to_trajectory(pose_valid=accepted)
    assert isinstance(trajectory, EgoTrajectory)
    np.testing.assert_array_equal(trajectory.pose_valid, [True, False, False])
    np.testing.assert_array_equal(trajectory.positions_m[~accepted], 0)
    np.testing.assert_array_equal(trajectory.orientations_xyzw[~accepted], [[0, 0, 0, 1]] * 2)
    np.testing.assert_array_equal(trajectory.sensor_timestamps_ns, enu.sensor_timestamps_ns)
    np.testing.assert_array_equal(trajectory.align_timestamps_ns, enu.align_timestamps_ns)
    np.testing.assert_array_equal(enu.pose.geometry_valid, [True, True, True])
    np.testing.assert_array_equal(enu.ins_status, [3, 1, 0xFFFFFFFF])
    assert trajectory.clock == enu.clock


def test_all_accepted_trajectory_can_borrow_enu_pose_arrays() -> None:
    """The generic representation needs no XYZ/quaternion copies when no placeholders are needed."""
    enu = measurements().to_enu(body_frame="ins_output", origin=ORIGIN)
    result = enu.to_trajectory(pose_valid=np.ones(3, dtype=np.bool_))
    assert np.shares_memory(result.positions_m, enu.pose.positions_m)
    assert np.shares_memory(result.orientations_xyzw, enu.pose.orientations_xyzw)


def test_geometry_cannot_be_made_usable_by_accepting_its_ins_status() -> None:
    """A caller's quality mask cannot override an unusable coordinate conversion."""
    source = measurements()
    invalid = replace(source, pose=replace(source.pose, latitude_deg=np.array([np.nan, 37.4275, 37.4275])))
    enu = invalid.to_enu(body_frame="ins_output", origin=ORIGIN)
    result = enu.to_trajectory(pose_valid=np.ones(3, dtype=np.bool_))
    assert np.isnan(invalid.pose.latitude_deg[0])
    np.testing.assert_array_equal(enu.pose.geometry_valid, [False, True, True])
    np.testing.assert_array_equal(result.pose_valid, [False, True, True])


def test_pose_representation_preconditions_are_explicit() -> None:
    """Geodetic-to-ENU conversion and generic trajectory reduction have distinct inputs."""
    source = measurements()
    with pytest.raises(ValueError, match="ENU"):
        source.to_trajectory(pose_valid=np.ones(3, dtype=np.bool_))
    with pytest.raises(ValueError, match="geodetic"):
        source.to_enu(body_frame="ins_output", origin=ORIGIN).to_enu(body_frame="ins_output", origin=ORIGIN)


@pytest.mark.parametrize("mask", [np.ones(2, dtype=np.bool_), np.ones(3, dtype=np.int64), [True] * 3])
def test_trajectory_pose_valid_requires_matching_boolean_columns(mask: object) -> None:
    """Reject broadcasting, implicit dtype coercion and list conversion at the reduction boundary."""
    with pytest.raises(ValueError, match="pose_valid"):
        measurements().to_enu(body_frame="ins_output", origin=ORIGIN).to_trajectory(pose_valid=mask)


def test_empty_pose_representations_preserve_shapes_and_types() -> None:
    """All stages preserve the declared clock and array shapes without inventing measurements."""
    source = measurements(empty=True)
    enu = source.to_enu(body_frame="ins_output", origin=ORIGIN)
    generic = enu.to_trajectory(pose_valid=np.empty(0, dtype=np.bool_))
    assert source.pose.latitude_deg.shape == (0,)
    assert enu.pose.positions_m.shape == generic.positions_m.shape == (0, 3)
    assert enu.pose.orientations_xyzw.shape == generic.orientations_xyzw.shape == (0, 4)
    assert generic.clock == source.clock


def test_rich_enu_sensor_preserves_decreasing_and_duplicate_times() -> None:
    """Batch conversion preserves source order and keeps every status associated with its pose."""
    decoder = NovatelEdieDecoder(data_type=novatel.NovatelInspvaxData, time_axes=[AXIS])
    sensor = Sensor(
        packets=Packets(milliseconds=(3000, 1000, 1000)),
        decoder=BatchConversionDecoder(decoder, lambda batch: batch.to_enu(body_frame="ins_output", origin=ORIGIN)),
        time_axis=AXIS,
    )
    with closing(sensor.iter_batches(2)) as batches:
        rows = list(batches)
    assert [len(row) for row in rows] == [2, 1]
    times = np.concatenate([row.sensor_timestamps_ns for row in rows])
    np.testing.assert_array_equal(times - times[0], [0, -2000000000, -2000000000])
    np.testing.assert_array_equal(np.concatenate([row.ins_status for row in rows]), [3, 1, 0xFFFFFFFF])
    assert all(isinstance(row.pose, novatel.NovatelInspvaxEnuPose) for row in rows)
    assert all(row.clock == AXIS.clock for row in rows)


def test_explicit_reduction_composes_with_generic_clock_mapping_and_sampling() -> None:
    """Existing fusion operations consume a generic trajectory after caller-selected qualification."""
    reference = measurements().sensor_timestamps_ns[[0, -1]]
    mapped_reference = reference + 100
    mapping = ClockMap(AXIS.clock, "shared_clock", reference, mapped_reference)

    def convert(batch: novatel.NovatelInspvaxData) -> EgoTrajectory:
        return batch.to_enu(body_frame="ins_output", origin=ORIGIN).to_trajectory(pose_valid=batch.ins_status == 3)

    sensor = Sensor(
        packets=Packets(),
        decoder=BatchConversionDecoder(
            NovatelEdieDecoder(data_type=novatel.NovatelInspvaxData, time_axes=[AXIS]), convert
        ),
        time_axis=AXIS,
        clock_mapping=mapping,
        sampler=EgoTrajectorySampler(),
    )
    duration = int(mapped_reference[-1]) + 1 - int(mapped_reference[0])
    grid = SamplingGrid(int(mapped_reference[0]), int(mapped_reference[-1]) + 1, mapped_reference, duration, duration)
    with closing(sensor.sample(SamplingSpec(grid), policy=NearestTimestampPolicy(max_delta_ns=0))) as batches:
        sampled = next(batches)
    assert sampled.clock == "shared_clock"
    np.testing.assert_array_equal(sampled.sensor_timestamps_ns, mapped_reference)
    np.testing.assert_array_equal(sampled.align_timestamps_ns, mapped_reference)
    np.testing.assert_array_equal(sampled.pose_valid, [True, False])


def test_short_header_absence_fits_the_declared_status_dtype() -> None:
    """The one-byte status field retains an explicit absent sentinel without widening every integer."""
    payload = short_packet(1465, build_inspvax_message()[28:-4])
    decoder = NovatelEdieDecoder(data_type=novatel.NovatelInspvaxData, time_axes=[AXIS])
    batch = decoder.batch(list(decoder.decode(iter([Packet(payload, METADATA, {}, 0)]))), time_axis=AXIS)
    assert batch.header_time_status.dtype == np.int16
    np.testing.assert_array_equal(batch.header_time_status, [-1])


def test_pose_payload_and_receiver_columns_require_matching_rows_and_dtypes() -> None:
    """A pose payload cannot silently detach from receiver status, uncertainty or timing columns."""
    source = measurements()
    with pytest.raises(ValueError, match="ins_status"):
        replace(source, ins_status=source.ins_status.astype(np.int64))
    with pytest.raises(ValueError, match="undulation_m"):
        replace(source, undulation_m=source.undulation_m.astype(np.float64))
    with pytest.raises(ValueError, match="longitude_deg"):
        replace(source.pose, longitude_deg=source.pose.longitude_deg[:2])
    short_pose = replace(
        source.pose, **{field.name: getattr(source.pose, field.name)[:2] for field in fields(source.pose)}
    )
    with pytest.raises(ValueError, match="row count"):
        replace(source, pose=short_pose)
    enu = source.to_enu(body_frame="ins_output", origin=ORIGIN)
    with pytest.raises(ValueError, match="orientations_xyzw"):
        replace(enu.pose, orientations_xyzw=enu.pose.orientations_xyzw[:, :3])
    with pytest.raises(TypeError, match="origin"):
        replace(enu.pose, origin="not-an-origin")
    with pytest.raises(TypeError, match="pose"):
        replace(source, pose="not-a-pose")


def test_finite_inputs_with_unrepresentable_enu_positions_are_geometry_invalid() -> None:
    """Finite source values do not guarantee representable Cartesian differences."""
    source = measurements()
    source = replace(source, pose=replace(source.pose, height_msl_m=np.full(3, np.finfo(np.float64).max)))
    origin = EnuOrigin(ORIGIN.latitude_deg, ORIGIN.longitude_deg, -np.finfo(np.float64).max)
    enu = source.to_enu(body_frame="ins_output", origin=origin)
    np.testing.assert_array_equal(enu.pose.geometry_valid, [False, False, False])
    np.testing.assert_array_equal(enu.pose.positions_m, np.zeros((3, 3)))
    assert np.isfinite(source.pose.height_msl_m).all()
