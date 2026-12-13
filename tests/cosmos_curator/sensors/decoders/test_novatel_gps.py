# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BESTPOS qualification is explicit and does not filter GPS measurements."""

from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from novatel_edie.oem.enums import SolType

from cosmos_curator.sensors.contracts import Packet
from cosmos_curator.sensors.data.gps import GpsFixType
from cosmos_curator.sensors.data.novatel import NovatelBestposData
from cosmos_curator.sensors.decoders.novatel import NovatelEdieDecoder, NovatelGpsDecoder
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.decoders.test_native_novatel import AXIS, METADATA, bestpos_packet
from tests.cosmos_curator.sensors.decoders.test_novatel_views import Packets, native_gps

# BESTPOS's documented position modes; warning/out-of-bounds and velocity modes are excluded.
_DEFAULT_ACCEPTED = {
    1,
    2,
    16,
    17,
    18,
    19,
    32,
    34,
    48,
    49,
    50,
    52,
    53,
    54,
    55,
    56,
    67,
    68,
    69,
    70,
    73,
    74,
    77,
    78,
    79,
    80,
}

_EXPECTED_FIX_TYPES = {
    16: GpsFixType.FIX_3D,
    17: GpsFixType.DIFFERENTIAL,
    18: GpsFixType.DIFFERENTIAL,
    19: GpsFixType.EXTRAPOLATED,
    32: GpsFixType.RTK_FLOAT,
    34: GpsFixType.RTK_FLOAT,
    48: GpsFixType.RTK_FIXED,
    49: GpsFixType.RTK_FIXED,
    50: GpsFixType.RTK_FIXED,
}


@pytest.mark.parametrize("position_type", [*range(83), 0xFFFFFFFF])
def test_default_gps_qualification_uses_explicit_position_types(position_type: int) -> None:
    """Reserved, unknown, velocity-only and warning codes never qualify just because nonzero."""
    decoder = NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=[AXIS])
    packet = Packet(bestpos_packet(position_type=position_type), METADATA, {}, 0)
    source = decoder.batch(list(decoder.decode(iter([packet]))), time_axis=AXIS)
    qualified = source.position_validity()
    assert qualified.dtype == np.bool_
    np.testing.assert_array_equal(qualified, [position_type in _DEFAULT_ACCEPTED])
    gps = source.to_gps(position_valid=qualified)
    np.testing.assert_array_equal(gps.position_valid, [[position_type in _DEFAULT_ACCEPTED] * 3])
    np.testing.assert_array_equal(gps.satellites_used_valid, qualified)
    np.testing.assert_array_equal(gps.fix_type, [_EXPECTED_FIX_TYPES.get(position_type, GpsFixType.NO_FIX_OR_UNKNOWN)])
    assert gps.fix_type.dtype == np.uint8
    assert gps.sensor_timestamps_ns.shape == (1,)
    assert source.position_type[0] == position_type


@pytest.mark.parametrize("status", [0, 1, 9, 13, 18, 19, 0xFFFFFFFF])
def test_gps_acceptance_overrides_still_require_computed_solution(status: int) -> None:
    """The caller can admit an unusual code deliberately without accepting a failed solution."""
    source = replace(native_gps(), solution_status=np.full(2, status, dtype=np.int64))
    np.testing.assert_array_equal(source.position_validity(accepted_position_types={SolType.NARROW_INT}), [False] * 2)
    np.testing.assert_array_equal(source.position_validity(accepted_position_types={SolType.SINGLE}), [status == 0] * 2)
    unknown = replace(source, position_type=np.full(2, 0xFFFFFFFF, dtype=np.int64))
    np.testing.assert_array_equal(unknown.position_validity(accepted_position_types={0xFFFFFFFF}), [status == 0] * 2)
    np.testing.assert_array_equal(source.position_validity(accepted_position_types=set()), [False] * 2)


@pytest.mark.parametrize("accepted", [None, 16, "16", [True], [np.bool_(0)], [16.0], [-1], [1 << 32]])
def test_gps_policy_is_validated_by_helper_and_decoder(accepted: object) -> None:
    """Configuration errors fail at decoder construction, including before empty reads."""
    with pytest.raises(ValueError, match="accepted_position_types"):
        native_gps().position_validity(accepted_position_types=accepted)
    with pytest.raises(ValueError, match="accepted_position_types"):
        NovatelGpsDecoder(time_axes=[AXIS], accepted_position_types=accepted)


@pytest.mark.parametrize(
    "position_valid",
    [True, [True, False], np.array([1, 0]), np.array([True]), np.ones((2, 1), dtype=np.bool_)],
)
def test_gps_conversion_requires_a_matching_boolean_row_declaration(position_valid: object) -> None:
    """Scalar, integer and broadcastable inputs cannot silently change qualification."""
    with pytest.raises(ValueError, match="position_valid must have shape"):
        native_gps().to_gps(position_valid=position_valid)


def test_gps_conversion_requires_explicit_qualification_and_preserves_every_row() -> None:
    """Conversion consumes caller declarations independently of receiver-quality policy."""
    source = replace(
        native_gps(),
        position_type=np.array([0xFFFFFFFF, 16], dtype=np.int64),
        solution_status=np.array([9, 0], dtype=np.int64),
        sensor_timestamps_ns=np.array([20, 10], dtype=np.int64),
        align_timestamps_ns=np.array([21, 11], dtype=np.int64),
    )
    with pytest.raises(TypeError, match="position_valid"):
        source.to_gps()
    declared = np.array([True, False])
    gps = source.to_gps(position_valid=declared)
    np.testing.assert_array_equal(gps.position_valid, [[True] * 3, [False] * 3])
    np.testing.assert_array_equal(gps.satellites_used_valid, declared)
    np.testing.assert_array_equal(gps.latitude_deg, source.latitude_deg)
    np.testing.assert_array_equal(gps.longitude_deg, source.longitude_deg)
    np.testing.assert_array_equal(gps.altitude_m, [-5.5, -5.5])
    for name in ("latitude_deg", "longitude_deg", "sensor_timestamps_ns", "align_timestamps_ns"):
        assert np.shares_memory(getattr(gps, name), getattr(source, name))
        assert not getattr(gps, name).flags.writeable
    assert gps.clock == source.clock
    assert declared.flags.writeable
    np.testing.assert_array_equal(declared, [True, False])
    np.testing.assert_array_equal(source.position_type, [0xFFFFFFFF, 16])


def test_fix_classification_does_not_override_or_depend_on_position_qualification() -> None:
    """Receiver classification remains readable even for rejected solutions and unsupported types."""
    source = replace(
        native_gps(),
        position_type=np.array([16, 0xFFFFFFFF], dtype=np.int64),
        solution_status=np.array([9, 0], dtype=np.int64),
    )
    result = source.to_gps(position_valid=np.array([False, True]))
    np.testing.assert_array_equal(result.fix_type, [GpsFixType.FIX_3D, GpsFixType.NO_FIX_OR_UNKNOWN])
    np.testing.assert_array_equal(result.position_valid, [[False] * 3, [True] * 3])
    np.testing.assert_array_equal(source.position_type, [16, 0xFFFFFFFF])
    assert not result.fix_type.flags.writeable
    for name in ("horizontal_accuracy_m", "vertical_accuracy_m", "position_covariance_enu_m2"):
        assert getattr(result, name) is None


def test_gps_qualification_does_not_replace_per_coordinate_geometry_checks() -> None:
    """Qualified solutions can have partially unusable geometry without losing their other coordinates."""
    source = replace(
        native_gps(),
        latitude_deg=np.array([91.0, 37.5]),
        longitude_deg=np.array([-122.0, np.nan]),
        height_msl_m=np.array([np.inf, 25.0]),
    )
    qualified = source.position_validity()
    np.testing.assert_array_equal(qualified, [True, True])
    gps = source.to_gps(position_valid=qualified)
    np.testing.assert_array_equal(gps.position_valid, [[False, True, False], [True, False, True]])
    np.testing.assert_array_equal(gps.satellites_used_valid, [True, True])
    assert np.isinf(gps.altitude_m[0])
    assert np.isnan(gps.longitude_deg[1])


def test_empty_gps_batches_preserve_shapes_and_clock() -> None:
    """An empty qualification stays an empty per-row array and converts without broadcasting."""
    decoder = NovatelEdieDecoder(data_type=NovatelBestposData, time_axes=[AXIS])
    source = decoder.batch([], time_axis=AXIS)
    qualified = source.position_validity()
    assert qualified.shape == (0,)
    assert qualified.dtype == np.bool_
    gps = source.to_gps(position_valid=qualified)
    assert gps.position_valid.shape == (0, 3)
    assert gps.satellites_used_valid.shape == (0,)
    assert gps.fix_type.shape == (0,)
    assert gps.fix_type.dtype == np.uint8
    assert gps.clock == AXIS.clock
    generic = NovatelGpsDecoder(time_axes=[AXIS]).batch([], time_axis=AXIS)
    assert generic.position_valid.shape == (0, 3)
    assert generic.clock == AXIS.clock


@pytest.mark.parametrize("custom", [False, True])
def test_gps_sensor_retains_rejected_rows_and_freezes_constructor_policy(*, custom: bool) -> None:
    """Decoder qualification occurs during batching, preserving source order and sampling inputs."""
    accepted = {SolType.NARROW_INT}
    decoder = (
        NovatelGpsDecoder(time_axes=[AXIS], accepted_position_types=accepted)
        if custom
        else NovatelGpsDecoder(time_axes=[AXIS])
    )
    accepted.clear()
    packet_types = [16, 50, 0xFFFFFFFF, 8, 71]
    packets = [
        bestpos_packet(ms=ms, position_type=code)
        for ms, code in zip([2000, 1000, 1000, 3000, 4000], packet_types, strict=True)
    ]
    sensor = Sensor(packets=Packets(packets), decoder=decoder, time_axis=AXIS)
    with closing(sensor.iter_batches(batch_size=2)) as batches:
        results = list(batches)
    expected = [False, True, False, False, False] if custom else [True, True, False, False, False]
    np.testing.assert_array_equal(
        np.concatenate([batch.position_valid for batch in results]), np.repeat(np.array(expected)[:, None], 3, axis=1)
    )
    np.testing.assert_array_equal(
        np.concatenate([batch.sensor_timestamps_ns for batch in results]),
        2265 * 604800 * 10**9 + np.array([2000, 1000, 1000, 3000, 4000]) * 10**6,
    )
    assert all(batch.clock == AXIS.clock for batch in results)
    assert sum(len(batch.latitude_deg) for batch in results) == len(packets)
    np.testing.assert_array_equal(
        np.concatenate([batch.fix_type for batch in results]),
        [GpsFixType.FIX_3D, GpsFixType.RTK_FIXED, *([GpsFixType.NO_FIX_OR_UNKNOWN] * 3)],
    )
