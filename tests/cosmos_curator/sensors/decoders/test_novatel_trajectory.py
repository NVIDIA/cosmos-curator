# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trajectory qualification, fixed origin selection and decoder composition preserve rows."""

from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from novatel_edie.oem.enums import INSStatus, SolType

from cosmos_curator.sensors.data.ego_trajectory import EnuOrigin
from cosmos_curator.sensors.decoders import novatel as decoding
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.data.test_novatel_inspvax import AXIS, ORIGIN, Packets, measurements


@pytest.mark.parametrize("status", [*range(16), 0xFFFFFFFF])
def test_default_pose_qualification_requires_good_ins_status(status: int) -> None:
    """Qualification has the same meaning before and after ENU conversion."""
    source = replace(measurements(), ins_status=np.full(3, status, dtype=np.uint32))
    expected = [status == 3] * 3
    np.testing.assert_array_equal(source.pose_validity(), expected)
    enu = source.to_enu(body_frame="ins_output", origin=ORIGIN, world_frame="session_enu")
    np.testing.assert_array_equal(enu.pose_validity(), expected)
    assert source.pose_validity().dtype == np.bool_


@pytest.mark.parametrize(
    ("position_type", "accepted"), [(0, False), (8, False), (16, True), (53, True), (71, False), (0xFFFFFFFF, False)]
)
def test_pose_qualification_checks_position_type_independently(position_type: int, *, accepted: bool) -> None:
    """A good INS state cannot qualify an unknown or excluded position mode."""
    source = replace(
        measurements(),
        ins_status=np.full(3, 3, dtype=np.uint32),
        position_type=np.full(3, position_type, dtype=np.uint32),
    )
    np.testing.assert_array_equal(source.pose_validity(), [accepted] * 3)
    np.testing.assert_array_equal(source.ins_status, [3] * 3)
    np.testing.assert_array_equal(source.position_type, [position_type] * 3)


def test_pose_policy_overrides_each_set_and_does_not_apply_bestpos_status_rules() -> None:
    """INSPVAX uses INS status rather than BESTPOS's unrelated SOL_COMPUTED value."""
    source = measurements()
    np.testing.assert_array_equal(source.pose_validity(), [True, False, False])
    np.testing.assert_array_equal(
        source.pose_validity(
            accepted_ins_statuses={INSStatus.INS_ALIGNING}, accepted_position_types={SolType.INS_PSRSP}
        ),
        [False, True, False],
    )
    np.testing.assert_array_equal(source.pose_validity(accepted_ins_statuses=set()), [False] * 3)
    np.testing.assert_array_equal(source.pose_validity(accepted_position_types=set()), [False] * 3)
    np.testing.assert_array_equal(source.pose_validity(accepted_ins_statuses={0xFFFFFFFF}), [False, False, True])


@pytest.mark.parametrize("name", ["accepted_ins_statuses", "accepted_position_types"])
@pytest.mark.parametrize("value", [None, 3, [True], [-1], [1 << 32], [3.0]])
def test_pose_policy_errors_fail_in_helper_and_decoder_constructor(name: str, value: object) -> None:
    """Invalid settings fail before source iteration, even for empty recordings."""
    with pytest.raises(ValueError, match=name):
        measurements().pose_validity(**{name: value})
    with pytest.raises(ValueError, match=name):
        decoding.NovatelTrajectoryDecoder(
            time_axes=[AXIS], origin=ORIGIN, world_frame="session_enu", body_frame="ins_output", **{name: value}
        )


@pytest.mark.parametrize(
    "value", [[True] * 3, True, np.ones(3, dtype=np.int64), np.ones(2, dtype=np.bool_), np.ones((3, 1), dtype=np.bool_)]
)
def test_origin_selection_requires_explicit_boolean_position_declarations(value: object) -> None:
    """Origin candidates cannot be chosen through broadcasting or truth-value coercion."""
    with pytest.raises(ValueError, match="position_valid"):
        measurements().first_enu_origin(position_valid=value)


def test_first_origin_uses_source_order_and_position_only_without_mutation() -> None:
    """Unusable attitude and decreasing times do not prevent choosing a qualified geographical origin."""
    source = measurements()
    source = replace(
        source,
        pose=replace(source.pose, latitude_deg=np.array([38.0, 37.0, 36.0]), roll_deg=np.full(3, np.nan)),
        sensor_timestamps_ns=source.sensor_timestamps_ns[::-1],
    )
    declared = np.array([True, True, True])
    origin = source.first_enu_origin(position_valid=declared)
    assert origin == EnuOrigin(38.0, -122.1697, -17.75)
    assert source.first_enu_origin(position_valid=np.array([False, True, True])) == EnuOrigin(37.0, -122.1697, -17.75)
    np.testing.assert_array_equal(declared, [True] * 3)
    assert np.isnan(source.pose.roll_deg).all()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("latitude_deg", np.nan),
        ("latitude_deg", 91.0),
        ("longitude_deg", np.inf),
        ("longitude_deg", 181.0),
        ("height_msl_m", np.inf),
    ],
)
def test_origin_selection_skips_unusable_position_coordinates(field: str, value: float) -> None:
    """Qualification cannot make a nonfinite or out-of-range origin usable."""
    source = measurements()
    column = getattr(source.pose, field).copy()
    column[0] = value
    source = replace(source, pose=replace(source.pose, **{field: column}))
    assert source.first_enu_origin(position_valid=np.array([True, False, False])) is None
    assert source.first_enu_origin(position_valid=np.array([True, True, False])) == ORIGIN


def test_origin_resolution_can_continue_across_batches_and_rejects_enu_input() -> None:
    """The caller can find one session origin with bounded batches without decoder state."""
    first = replace(measurements(), ins_status=np.ones(3, dtype=np.uint32))
    second = measurements()
    candidates = [batch.first_enu_origin(position_valid=batch.pose_validity()) for batch in (first, second)]
    assert candidates == [None, ORIGIN]
    empty = measurements(empty=True)
    assert empty.first_enu_origin(position_valid=empty.pose_validity()) is None
    assert empty.pose_validity().shape == (0,)
    with pytest.raises(ValueError, match="geodetic"):
        second.to_enu(body_frame="ins_output", origin=ORIGIN).first_enu_origin(
            position_valid=np.ones(3, dtype=np.bool_)
        )


@pytest.mark.parametrize("custom", [False, True])
def test_trajectory_sensor_matches_direct_conversion_and_keeps_fixed_origin(*, custom: bool) -> None:
    """Repeated reads and differing batch sizes preserve a shared world frame and every source row."""
    accepted_statuses = {INSStatus.INS_ALIGNING} if custom else {INSStatus.INS_SOLUTION_GOOD}
    accepted_types = {SolType.INS_PSRSP}
    options = {"origin": ORIGIN, "world_frame": "session_enu", "body_frame": "ins_output"}
    policies = {"accepted_ins_statuses": accepted_statuses, "accepted_position_types": accepted_types} if custom else {}
    decoder = decoding.NovatelTrajectoryDecoder(time_axes=[AXIS], **options, **policies)
    expected = (
        measurements()
        .to_enu(**options)
        .to_trajectory(
            pose_valid=measurements().pose_validity(
                accepted_ins_statuses=accepted_statuses, accepted_position_types=accepted_types
            )
        )
    )
    accepted_statuses.clear()
    accepted_types.clear()
    sensor = Sensor(packets=Packets(), decoder=decoder, time_axis=AXIS)
    for size in (1, 2, 3):
        with closing(sensor.iter_batches(size)) as batches:
            rows = list(batches)
        np.testing.assert_array_equal(np.concatenate([row.pose_valid for row in rows]), expected.pose_valid)
        np.testing.assert_array_equal(np.concatenate([row.positions_m for row in rows]), expected.positions_m)
        np.testing.assert_array_equal(
            np.concatenate([row.orientations_xyzw for row in rows]), expected.orientations_xyzw
        )
        # Ordinary reads use sensor time; the direct fixture has intentionally distinct alignment times.
        np.testing.assert_array_equal(
            np.concatenate([row.sensor_timestamps_ns for row in rows]), expected.sensor_timestamps_ns
        )
        assert all(
            row.frame == "session_enu" and row.body_frame == "ins_output" and row.clock == AXIS.clock for row in rows
        )
        assert sum(len(row.sensor_timestamps_ns) for row in rows) == 3
    empty = decoder.batch([], time_axis=AXIS)
    assert empty.positions_m.shape == (0, 3)
    assert empty.frame == "session_enu"


@pytest.mark.parametrize(
    ("name", "value"),
    [("origin", None), ("world_frame", ""), ("world_frame", 3), ("body_frame", ""), ("body_frame", None)],
)
def test_trajectory_decoder_requires_concrete_origin_and_frame_identifiers(name: str, value: object) -> None:
    """Frame labels and the fixed origin must be usable before any packets are read."""
    settings = {"time_axes": [AXIS], "origin": ORIGIN, "world_frame": "session_enu", "body_frame": "ins_output"}
    settings[name] = value
    with pytest.raises((TypeError, ValueError), match=name):
        decoding.NovatelTrajectoryDecoder(**settings)


def test_trajectory_decoder_preserves_preexisting_alignment_and_uses_supplied_origin() -> None:
    """The decoder retains distinct alignment times and one origin as positions change between batches."""
    source = measurements()
    source = replace(source, ins_status=np.full(3, 3, dtype=np.uint32))
    second = replace(source, pose=replace(source.pose, latitude_deg=source.pose.latitude_deg + 0.001))
    decoder = decoding.NovatelTrajectoryDecoder(
        time_axes=[AXIS], origin=ORIGIN, world_frame="session_enu", body_frame="ins_output"
    )
    for batch in (source, second):
        with patch.object(decoding.NovatelEdieDecoder, "batch", return_value=batch):
            result = decoder.batch([], time_axis=AXIS)
        expected = batch.to_enu(origin=ORIGIN, world_frame="session_enu", body_frame="ins_output").to_trajectory(
            pose_valid=batch.pose_validity()
        )
        np.testing.assert_array_equal(result.positions_m, expected.positions_m)
        np.testing.assert_array_equal(result.sensor_timestamps_ns, batch.sensor_timestamps_ns)
        np.testing.assert_array_equal(result.align_timestamps_ns, batch.align_timestamps_ns)
        assert result.clock == batch.clock
    assert (result.positions_m[:, 1] > 100).all()


def test_trajectory_decoder_applies_position_policy_and_keeps_rejected_rows() -> None:
    """A constructor position-policy override cannot be lost during generic conversion."""
    decoder = decoding.NovatelTrajectoryDecoder(
        time_axes=[AXIS],
        origin=ORIGIN,
        world_frame="session_enu",
        body_frame="ins_output",
        accepted_position_types={SolType.SINGLE},
    )
    observations = list(decoder.decode(Packets().scan()))
    result = decoder.batch(observations, time_axis=AXIS)
    np.testing.assert_array_equal(result.pose_valid, [False] * 3)
    assert result.positions_m.shape == (3, 3)
