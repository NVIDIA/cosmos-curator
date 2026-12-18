# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for GPS nearest and ECEF-interpolated alignment."""

import attrs
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.sensors.geodesy import ecef_to_wgs84, wgs84_to_ecef
from cosmos_curator.sensors.sampling.gps import align_gps, align_gps_interpolated, align_gps_nearest
from cosmos_curator.sensors.sampling.nearest import nearest_timestamp_indices, timestamp_distance_ns
from cosmos_curator.sensors.sampling.policy import GpsInterpolationPolicy, NearestTimestampPolicy


@st.composite
def _gps_source_strategy(
    draw: st.DrawFn,
    *,
    min_fixes: int = 2,
    max_fixes: int = 12,
    constant_position: bool = False,
) -> GpsData:
    """Generate valid WGS-84 ellipsoidal GpsData batches with strictly increasing sensor timestamps."""
    n = draw(st.integers(min_value=min_fixes, max_value=max_fixes))
    origin = draw(st.integers(min_value=-(10**12), max_value=10**12))
    gaps = draw(st.lists(st.integers(min_value=1, max_value=10**9), min_size=n - 1, max_size=n - 1))
    sensor_ts = [origin]
    for g in gaps:
        sensor_ts.append(sensor_ts[-1] + g)
    sensor_arr = np.array(sensor_ts, dtype=np.int64)
    # Deliberately offset prior align_timestamps_ns so tests verify selection ignores previous alignment.
    align_arr = sensor_arr + np.int64(draw(st.integers(min_value=-1000, max_value=1000)))

    lat_s = st.floats(min_value=-85.0, max_value=85.0, allow_nan=False, allow_infinity=False)
    lon_s = st.floats(min_value=-180.0, max_value=180.0, allow_nan=False, allow_infinity=False)
    alt_s = st.floats(min_value=-500.0, max_value=10_000.0, allow_nan=False, allow_infinity=False)

    lats: npt.NDArray[np.float64]
    lons: npt.NDArray[np.float64]
    alts: npt.NDArray[np.float64]
    if constant_position:
        lat_val, lon_val, alt_val = draw(lat_s), draw(lon_s), draw(alt_s)
        lats = np.full(n, lat_val, dtype=np.float64)
        lons = np.full(n, lon_val, dtype=np.float64)
        alts = np.full(n, alt_val, dtype=np.float64)
    else:
        lats = np.array(draw(st.lists(lat_s, min_size=n, max_size=n)), dtype=np.float64)
        lons = np.array(draw(st.lists(lon_s, min_size=n, max_size=n)), dtype=np.float64)
        alts = np.array(draw(st.lists(alt_s, min_size=n, max_size=n)), dtype=np.float64)

    return GpsData(
        align_timestamps_ns=align_arr,
        sensor_timestamps_ns=sensor_arr,
        latitude_deg=lats,
        longitude_deg=lons,
        altitude_m=alts,
        position_valid=np.ones((n, 3), dtype=np.bool_),
        hdop=np.arange(n, dtype=np.float64) + 0.5,
        hdop_valid=np.ones(n, dtype=np.bool_),
        clock="gps_clock",
        altitude_reference="wgs84_ellipsoidal",
    )


@given(source=_gps_source_strategy(min_fixes=1, max_fixes=12), data=st.data())
def test_align_gps_nearest_copies_source_fixes_verbatim_and_enforces_max_delta(
    source: GpsData,
    data: st.DataObject,
) -> None:
    """Nearest GPS alignment copies source provenance/fields unchanged and obeys exact max_delta_ns boundaries."""
    low = int(source.sensor_timestamps_ns[0]) - 10**6
    high = int(source.sensor_timestamps_ns[-1]) + 10**6
    req = np.array(
        sorted(set(data.draw(st.lists(st.integers(min_value=low, max_value=high), min_size=1, max_size=16)))),
        dtype=np.int64,
    )
    expected_idx = nearest_timestamp_indices(source.sensor_timestamps_ns, req)
    worst_delta = int(np.max(timestamp_distance_ns(source.sensor_timestamps_ns[expected_idx], req)))

    aligned = align_gps(source, req, policy=NearestTimestampPolicy(max_delta_ns=worst_delta))
    np.testing.assert_array_equal(aligned.align_timestamps_ns, req)
    np.testing.assert_array_equal(aligned.sensor_timestamps_ns, source.sensor_timestamps_ns[expected_idx])
    np.testing.assert_array_equal(aligned.latitude_deg, source.latitude_deg[expected_idx])
    np.testing.assert_array_equal(aligned.longitude_deg, source.longitude_deg[expected_idx])
    np.testing.assert_array_equal(aligned.altitude_m, source.altitude_m[expected_idx])
    assert aligned.hdop is not None
    assert source.hdop is not None
    np.testing.assert_array_equal(aligned.hdop, source.hdop[expected_idx])

    if worst_delta > 0:
        with pytest.raises(AlignmentError) as exc_info:
            align_gps_nearest(source, req, policy=NearestTimestampPolicy(max_delta_ns=worst_delta - 1))
        assert exc_info.value.reason is AlignmentFailureReason.GPS_MAX_DELTA_EXCEEDED


@given(source=_gps_source_strategy(min_fixes=2, max_fixes=12), data=st.data())
def test_align_gps_interpolated_satisfies_tight_brackets_and_ecef_linearity(
    source: GpsData,
    data: st.DataObject,
) -> None:
    """Interpolated GPS records tight adjacent source brackets and matches linear ECEF interpolation."""
    src_ts = source.sensor_timestamps_ns
    low, high = int(src_ts[0]), int(src_ts[-1])
    req_points = set(data.draw(st.lists(st.integers(min_value=low, max_value=high), min_size=1, max_size=14)))
    exact_src_idx = data.draw(st.integers(min_value=0, max_value=len(src_ts) - 1))
    req_points.add(int(src_ts[exact_src_idx]))
    req = np.array(sorted(req_points), dtype=np.int64)

    aligned = align_gps(source, req, policy=GpsInterpolationPolicy(max_gap_ns=None))
    assert aligned.source_bracket_timestamps_ns is not None
    brackets = aligned.source_bracket_timestamps_ns
    np.testing.assert_array_equal(aligned.align_timestamps_ns, req)
    np.testing.assert_array_equal(aligned.sensor_timestamps_ns, req)
    assert aligned.hdop is None

    src_to_idx = {int(t): i for i, t in enumerate(src_ts.tolist())}
    out_x, out_y, out_z = wgs84_to_ecef(aligned.longitude_deg, aligned.latitude_deg, aligned.altitude_m)
    src_x, src_y, src_z = wgs84_to_ecef(source.longitude_deg, source.latitude_deg, source.altitude_m)

    for j, t in enumerate(req.tolist()):
        b0, b1 = int(brackets[j, 0]), int(brackets[j, 1])
        assert b0 in src_to_idx
        assert b1 in src_to_idx
        i0, i1 = src_to_idx[b0], src_to_idx[b1]
        if t in src_to_idx:
            assert b0 == b1 == t
            assert aligned.latitude_deg[j] == source.latitude_deg[i0]
            assert aligned.longitude_deg[j] == source.longitude_deg[i0]
            assert aligned.altitude_m[j] == source.altitude_m[i0]
        else:
            assert b0 < t < b1
            assert i1 == i0 + 1
            frac = (t - b0) / (b1 - b0)
            exp_x = src_x[i0] + frac * (src_x[i1] - src_x[i0])
            exp_y = src_y[i0] + frac * (src_y[i1] - src_y[i0])
            exp_z = src_z[i0] + frac * (src_z[i1] - src_z[i0])
            exp_lon, exp_lat, exp_alt = ecef_to_wgs84(
                np.array([exp_x], dtype=np.float64),
                np.array([exp_y], dtype=np.float64),
                np.array([exp_z], dtype=np.float64),
            )
            assert abs(float(aligned.latitude_deg[j]) - float(exp_lat[0])) <= 1e-12
            assert abs(float(aligned.longitude_deg[j]) - float(exp_lon[0])) <= 1e-12
            assert abs(float(aligned.altitude_m[j]) - float(exp_alt[0])) <= 1e-9
            # Near Earth's surface (non-deep-mantle chords), ECEF round-trip stays sub-millimeter.
            if abs(float(exp_alt[0])) < 50_000.0:
                assert abs(float(out_x[j]) - float(exp_x)) < 1e-3
                assert abs(float(out_y[j]) - float(exp_y)) < 1e-3
                assert abs(float(out_z[j]) - float(exp_z)) < 1e-3


@given(source=_gps_source_strategy(min_fixes=2, max_fixes=12), data=st.data())
def test_align_gps_interpolated_enforces_gap_bounds_no_extrapolation_and_support_guards(
    source: GpsData,
    data: st.DataObject,
) -> None:
    """Interpolation enforces exact max_gap_ns, refuses extrapolation, and rejects MSL or invalid support fixes."""
    src_ts = source.sensor_timestamps_ns
    low, high = int(src_ts[0]), int(src_ts[-1])
    req = np.array(
        sorted(set(data.draw(st.lists(st.integers(min_value=low, max_value=high), min_size=1, max_size=12)))),
        dtype=np.int64,
    )
    aligned = align_gps_interpolated(source, req, policy=GpsInterpolationPolicy(max_gap_ns=None))
    assert aligned.source_bracket_timestamps_ns is not None
    worst_gap = int(np.max(aligned.source_bracket_timestamps_ns[:, 1] - aligned.source_bracket_timestamps_ns[:, 0]))

    at_bound = align_gps_interpolated(source, req, policy=GpsInterpolationPolicy(max_gap_ns=worst_gap))
    np.testing.assert_array_equal(at_bound.latitude_deg, aligned.latitude_deg)
    if worst_gap > 0:
        with pytest.raises(AlignmentError) as exc_info:
            align_gps_interpolated(source, req, policy=GpsInterpolationPolicy(max_gap_ns=worst_gap - 1))
        assert exc_info.value.reason is AlignmentFailureReason.GPS_MAX_GAP_EXCEEDED

    for outside in (low - 1, high + 1):
        with pytest.raises(AlignmentError) as exc_info:
            align_gps_interpolated(
                source, np.array([outside], dtype=np.int64), policy=GpsInterpolationPolicy(max_gap_ns=None)
            )
        assert exc_info.value.reason is AlignmentFailureReason.GPS_MISSING_BRACKET

    msl_source = attrs.evolve(source, altitude_reference="mean_sea_level")
    with pytest.raises(AlignmentError) as exc_info:
        align_gps_interpolated(msl_source, req[:1], policy=GpsInterpolationPolicy(max_gap_ns=None))
    assert exc_info.value.reason is AlignmentFailureReason.GPS_INCOMPATIBLE_ALTITUDE_REFERENCE

    invalid_source = attrs.evolve(source, position_valid=np.zeros_like(source.position_valid))
    with pytest.raises(AlignmentError) as exc_info:
        align_gps_interpolated(invalid_source, req[:1], policy=GpsInterpolationPolicy(max_gap_ns=None))
    assert exc_info.value.reason is AlignmentFailureReason.GPS_INVALID_SUPPORT_POSITION


@given(source=_gps_source_strategy(min_fixes=2, max_fixes=8, constant_position=True), data=st.data())
def test_align_gps_interpolated_preserves_constant_position(
    source: GpsData,
    data: st.DataObject,
) -> None:
    """Interpolating between identical valid WGS-84 fixes preserves that exact position across all interior times."""
    low, high = int(source.sensor_timestamps_ns[0]), int(source.sensor_timestamps_ns[-1])
    req = np.array(
        sorted(set(data.draw(st.lists(st.integers(min_value=low, max_value=high), min_size=1, max_size=12)))),
        dtype=np.int64,
    )
    aligned = align_gps_interpolated(source, req, policy=GpsInterpolationPolicy(max_gap_ns=None))

    np.testing.assert_allclose(aligned.latitude_deg, source.latitude_deg[0], rtol=0.0, atol=1e-9)
    # Normalize longitude wrap at +/-180 deg before comparing.
    lon_diff = (aligned.longitude_deg - source.longitude_deg[0] + 180.0) % 360.0 - 180.0
    np.testing.assert_allclose(lon_diff, 0.0, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(aligned.altitude_m, source.altitude_m[0], rtol=0.0, atol=1e-5)
