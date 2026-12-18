# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for deterministic data-integrity evaluation."""

from typing import Any

import attrs
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.sensors.contracts import TimeAxis, TimestampSource
from cosmos_curator.sensors.data_integrity.evaluation import (
    EvaluationResult,
    EvaluationStatus,
    above_threshold,
    below_threshold,
    within_range,
)
from cosmos_curator.sensors.data_integrity.instruments import (
    NAME_GAP,
    NAME_GPS_INVALID_POSITION,
    NAME_GPS_MAX_SPEED,
    NAME_JITTER,
    NAME_ORDERING,
    NAME_RATE,
    NAME_REORDERING,
    NAME_SENSOR_OVERLAP,
    NAME_SENSOR_SPREAD,
    Thresholds,
    judge_metric,
)
from cosmos_curator.sensors.data_integrity.judge import judge
from cosmos_curator.sensors.data_integrity.metrics import (
    FrameReorderingPresentMeasurement,
    GpsInvalidPositionMeasurement,
    GpsMaxSpeedMeasurement,
    JitterMeasurement,
    MultiSensorOverlapMeasurement,
    MultiSensorSpreadMeasurement,
    RateMeasurement,
    TimestampGapMeasurement,
    TimestampOrderingMeasurement,
)
from cosmos_curator.sensors.data_integrity.results import (
    ExpectedHzSource,
    GroupMeasurements,
    NotMeasured,
    Outcome,
    OverallStatus,
    SensorMeasurements,
    SessionJudgment,
    SessionMeasurements,
    SessionTimestampSource,
)

# Finite floats bounded well clear of IEEE-754 overflow so differences never overflow to +/-inf.
_BOUNDED_FLOATS = st.floats(min_value=-1e12, max_value=1e12, allow_nan=False, allow_infinity=False)
_BOUNDED_INTS = st.integers(min_value=-(10**12), max_value=10**12)


@attrs.define(frozen=True)
class _ScalarMeasurement[T: (int, float)]:
    value: T

    @property
    def is_defined(self) -> bool:
        return True


def _get_value[T: (int, float)](measurement: _ScalarMeasurement[T]) -> T:
    return measurement.value


def _assert_threshold_invariants[T: (int, float)](
    value: T, threshold: T
) -> tuple[EvaluationResult[T], EvaluationResult[T]]:
    """Verify sign/margin contracts and negation duality for ``below_threshold`` and ``above_threshold``."""
    m = _ScalarMeasurement(value)
    below = below_threshold(threshold=threshold, measurement=m, accessor=_get_value)
    above = above_threshold(threshold=threshold, measurement=m, accessor=_get_value)

    assert below.margin == threshold - value
    assert (below.status is EvaluationStatus.PASS) is (value <= threshold) is (below.margin >= 0)
    assert (below.status is EvaluationStatus.FAIL) is (below.margin < 0)

    assert above.margin == value - threshold
    assert (above.status is EvaluationStatus.PASS) is (value >= threshold) is (above.margin >= 0)
    assert (above.status is EvaluationStatus.FAIL) is (above.margin < 0)

    assert below == above_threshold(threshold=-threshold, measurement=_ScalarMeasurement(-value), accessor=_get_value)
    return below, above


def _assert_within_range_invariants[T: (int, float)](value: T, bound_a: T, bound_b: T) -> EvaluationResult[T]:
    """Verify ``within_range`` matches ``above_threshold`` & ``below_threshold`` and rejects inverted bounds."""
    min_value, max_value = (bound_a, bound_b) if bound_a <= bound_b else (bound_b, bound_a)
    m = _ScalarMeasurement(value)
    result = within_range(min_value=min_value, max_value=max_value, measurement=m, accessor=_get_value)
    above = above_threshold(threshold=min_value, measurement=m, accessor=_get_value)
    below = below_threshold(threshold=max_value, measurement=m, accessor=_get_value)

    assert above.margin is not None
    assert below.margin is not None
    assert result.margin == min(above.margin, below.margin)
    assert (result.status is EvaluationStatus.PASS) is (
        above.status is EvaluationStatus.PASS and below.status is EvaluationStatus.PASS
    )
    assert (result.status is EvaluationStatus.PASS) is (result.margin >= 0)
    assert (result.status is EvaluationStatus.FAIL) is (result.margin < 0)

    if min_value < max_value:
        with pytest.raises(ValueError, match="min_value <= max_value"):
            within_range(min_value=max_value, max_value=min_value, measurement=m, accessor=_get_value)
    return result


@given(
    int_val=_BOUNDED_INTS,
    int_thresh=_BOUNDED_INTS,
    shift=_BOUNDED_INTS,
    float_val=_BOUNDED_FLOATS,
    float_thresh=_BOUNDED_FLOATS,
)
def test_threshold_evaluators_satisfy_margin_sign_duality_and_translation_invariance(
    int_val: int,
    int_thresh: int,
    shift: int,
    float_val: float,
    float_thresh: float,
) -> None:
    """below_threshold and above_threshold satisfy sign/margin contracts, duality, and int shift invariance."""
    below, above = _assert_threshold_invariants(int_val, int_thresh)
    shifted_m = _ScalarMeasurement(int_val + shift)
    assert below_threshold(threshold=int_thresh + shift, measurement=shifted_m, accessor=_get_value) == below
    assert above_threshold(threshold=int_thresh + shift, measurement=shifted_m, accessor=_get_value) == above

    _assert_threshold_invariants(float_val, float_thresh)


@given(
    int_val=_BOUNDED_INTS,
    int_a=_BOUNDED_INTS,
    int_b=_BOUNDED_INTS,
    shift=_BOUNDED_INTS,
    float_val=_BOUNDED_FLOATS,
    float_a=_BOUNDED_FLOATS,
    float_b=_BOUNDED_FLOATS,
)
def test_within_range_matches_conjunction_translates_and_rejects_inverted_bounds(
    int_val: int,
    int_a: int,
    int_b: int,
    shift: int,
    float_val: float,
    float_a: float,
    float_b: float,
) -> None:
    """within_range matches above_threshold & below_threshold, shifts cleanly on ints, and rejects inverted ranges."""
    int_min, int_max = (int_a, int_b) if int_a <= int_b else (int_b, int_a)
    int_res = _assert_within_range_invariants(int_val, int_min, int_max)
    shifted = within_range(
        min_value=int_min + shift,
        max_value=int_max + shift,
        measurement=_ScalarMeasurement(int_val + shift),
        accessor=_get_value,
    )
    assert shifted == int_res

    _assert_within_range_invariants(float_val, float_a, float_b)


@st.composite
def _thresholds_pair_strategy(draw: st.DrawFn) -> tuple[Thresholds, Thresholds]:
    """Generate a pair (tight, loose) of Thresholds where every limit in ``loose`` is at least as permissive."""
    v1 = draw(st.integers(min_value=0, max_value=20))
    r1 = draw(st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False))
    g1 = draw(st.integers(min_value=0, max_value=20))
    j1 = draw(st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False))
    b1 = draw(st.booleans())
    inv1 = draw(st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False))
    spd1 = draw(st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False))
    s1 = draw(st.integers(min_value=0, max_value=10**9))
    o1 = draw(st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False))

    tight = Thresholds(
        max_strict_violations=v1,
        max_rate_deviation_percent=r1,
        max_gaps=g1,
        max_jitter_percent=j1,
        allow_frame_reordering=b1,
        max_invalid_position_percent=inv1,
        max_gps_speed_m_s=spd1,
        max_sensor_spread_ns=s1,
        max_non_overlap_percent=o1,
    )
    loose = Thresholds(
        max_strict_violations=v1 + draw(st.integers(min_value=0, max_value=20)),
        max_rate_deviation_percent=r1
        + draw(st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False)),
        max_gaps=g1 + draw(st.integers(min_value=0, max_value=20)),
        max_jitter_percent=j1 + draw(st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False)),
        allow_frame_reordering=b1 or draw(st.booleans()),
        max_invalid_position_percent=min(
            100.0, inv1 + draw(st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False))
        ),
        max_gps_speed_m_s=spd1 + draw(st.floats(min_value=0.0, max_value=200.0, allow_nan=False, allow_infinity=False)),
        max_sensor_spread_ns=s1 + draw(st.integers(min_value=0, max_value=10**9)),
        max_non_overlap_percent=min(
            100.0, o1 + draw(st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False))
        ),
    )
    return tight, loose


def _draw_ordering(draw: st.DrawFn) -> TimestampOrderingMeasurement:
    ord_n = draw(st.integers(min_value=0, max_value=50))
    dec_n = draw(st.integers(min_value=0, max_value=25))
    dup_n = draw(st.integers(min_value=0, max_value=25))
    return TimestampOrderingMeasurement(
        decreasing_count=dec_n,
        duplicate_count=dup_n,
        first_decreasing_index=0 if dec_n else None,
        first_duplicate_index=0 if dup_n else None,
        num_samples=ord_n,
    )


@st.composite
def _session_measurements_strategy(draw: st.DrawFn) -> SessionMeasurements:
    """Generate multi-sensor SessionMeasurements covering all 9 instruments with mixed defined/skipped outcomes."""

    def maybe_skip(outcome: Outcome) -> Outcome:
        return NotMeasured(reason="not applicable") if draw(st.integers(min_value=0, max_value=4)) == 0 else outcome

    # Camera sensor outcomes across the 5 generic/video per-sensor metrics.
    camera_ordering = _draw_ordering(draw)

    rate_intervals = draw(st.integers(min_value=0, max_value=50))
    rate_dev = (
        float("nan")
        if rate_intervals == 0
        else draw(st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False))
    )
    rate = RateMeasurement(
        period_deviation_percent=rate_dev,
        expected_hz=30.0,
        expected_period_ns=33_333_333,
        actual_mean_hz=float("nan") if rate_intervals == 0 else 30.0,
        actual_mean_period_ns=float("nan") if rate_intervals == 0 else 33_333_333.0,
        num_samples=rate_intervals + (1 if rate_intervals else 0),
        num_intervals=rate_intervals,
        num_filtered=0,
    )

    gap_n = draw(st.integers(min_value=0, max_value=30))
    num_gaps = draw(st.integers(min_value=0, max_value=25))
    gap = TimestampGapMeasurement(
        max_gap_ns=0 if gap_n < 2 else 33_333_333,
        expected_period_ns=33_333_333,
        expected_hz=30.0,
        num_samples=gap_n,
        num_gaps=num_gaps,
        first_gap_index=0 if num_gaps else None,
    )

    jit_intervals = draw(st.integers(min_value=0, max_value=50))
    jit_pct = (
        float("nan")
        if jit_intervals < 2
        else draw(st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False))
    )
    jitter = JitterMeasurement(
        jitter_percent=jit_pct,
        expected_hz=30.0,
        num_samples=jit_intervals + (1 if jit_intervals else 0),
        num_intervals=jit_intervals,
        num_filtered=0,
    )

    reordering = FrameReorderingPresentMeasurement(has_reordering=draw(st.sampled_from((None, False, True))))

    camera_sensor = SensorMeasurements(
        sensor_name="front",
        sensor_type="camera",
        num_samples=camera_ordering.num_samples,
        start_ns=0,
        end_ns=1_000_000_000,
        timestamp_source=TimestampSource.SENSOR,
        time_axis=TimeAxis("eof_ns", "sensor_clock"),
        expected_hz=30.0,
        expected_hz_source=ExpectedHzSource.USER,
        outcomes={
            NAME_ORDERING: maybe_skip(camera_ordering),
            NAME_RATE: maybe_skip(rate),
            NAME_GAP: maybe_skip(gap),
            NAME_JITTER: maybe_skip(jitter),
            NAME_REORDERING: maybe_skip(reordering),
        },
    )

    # Second sensor (GPS) shares NAME_ORDERING with independent values and exercises the 2 GPS-specific metrics.
    gps_ordering = _draw_ordering(draw)
    gps_samples = draw(st.integers(min_value=0, max_value=40))
    gps_invalid_count = draw(st.integers(min_value=0, max_value=gps_samples))
    gps_invalid = GpsInvalidPositionMeasurement(
        num_samples=gps_samples,
        num_invalid=gps_invalid_count,
        num_marked_invalid=gps_invalid_count,
        num_non_finite=0,
        num_out_of_range=0,
        num_null_island=0,
        num_invalid_horizontal=gps_invalid_count,
        first_invalid_index=0 if gps_invalid_count else None,
    )
    gps_pairs = draw(st.integers(min_value=0, max_value=40))
    gps_speed = GpsMaxSpeedMeasurement(
        max_speed_m_s=(
            float("nan")
            if gps_pairs == 0
            else draw(st.floats(min_value=0.0, max_value=300.0, allow_nan=False, allow_infinity=False))
        ),
        num_samples=gps_pairs + (1 if gps_pairs else 0),
        num_pairs=gps_pairs,
        max_speed_index=1 if gps_pairs else None,
        max_speed_interval_ns=100_000_000 if gps_pairs else None,
    )
    gps_sensor = SensorMeasurements(
        sensor_name="gps",
        sensor_type="gps",
        num_samples=gps_samples,
        start_ns=0,
        end_ns=1_000_000_000,
        timestamp_source=TimestampSource.SENSOR,
        time_axis=TimeAxis("timestamp_ns", "gps_clock"),
        expected_hz=10.0,
        expected_hz_source=ExpectedHzSource.USER,
        outcomes={
            NAME_ORDERING: maybe_skip(gps_ordering),
            NAME_GPS_INVALID_POSITION: maybe_skip(gps_invalid),
            NAME_GPS_MAX_SPEED: maybe_skip(gps_speed),
        },
    )

    # Cross-sensor group outcomes.
    num_sensors = draw(st.integers(min_value=0, max_value=4))
    spread = MultiSensorSpreadMeasurement(
        start_spread_ns=draw(st.integers(min_value=0, max_value=2 * 10**9)),
        stop_spread_ns=draw(st.integers(min_value=0, max_value=2 * 10**9)),
        num_sensors=num_sensors,
    )
    non_overlap = (
        float("nan")
        if num_sensors < 2
        else draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False))
    )
    overlap = MultiSensorOverlapMeasurement(
        overlap_fraction=float("nan") if num_sensors < 2 else 1.0 - non_overlap,
        non_overlap_fraction=non_overlap,
        effective_duration_ns=0 if num_sensors < 2 else 500,
        total_duration_ns=0 if num_sensors < 2 else 1000,
        num_sensors=num_sensors,
    )
    group = GroupMeasurements(
        name="rig",
        sensors=("front", "gps"),
        timestamp_source=SessionTimestampSource.SENSOR,
        clock="sensor_clock",
        outcomes={
            NAME_SENSOR_SPREAD: maybe_skip(spread),
            NAME_SENSOR_OVERLAP: maybe_skip(overlap),
        },
    )
    return SessionMeasurements(sensors={"front": camera_sensor, "gps": gps_sensor}, groups={"rig": group})


_METRIC_THRESHOLD_FIELDS: tuple[tuple[str, str], ...] = (
    (NAME_ORDERING, "max_strict_violations"),
    (NAME_RATE, "max_rate_deviation_percent"),
    (NAME_GAP, "max_gaps"),
    (NAME_JITTER, "max_jitter_percent"),
    (NAME_REORDERING, "allow_frame_reordering"),
    (NAME_GPS_INVALID_POSITION, "max_invalid_position_percent"),
    (NAME_GPS_MAX_SPEED, "max_gps_speed_m_s"),
    (NAME_SENSOR_SPREAD, "max_sensor_spread_ns"),
    (NAME_SENSOR_OVERLAP, "max_non_overlap_percent"),
)


def _expected_threshold(metric_name: str, thresholds: Thresholds) -> int | float:
    """Independent oracle mapping each metric name to the threshold value applied by ``judge_metric``."""
    if metric_name == NAME_REORDERING:
        return 1 if thresholds.allow_frame_reordering else 0
    field_name = dict(_METRIC_THRESHOLD_FIELDS)[metric_name]
    value: int | float = getattr(thresholds, field_name)
    return value


def _flatten_verdicts(
    measurements: SessionMeasurements,
    judgment: SessionJudgment,
) -> dict[tuple[str, str, str], tuple[Outcome, EvaluationResult[Any]]]:
    flat: dict[tuple[str, str, str], tuple[Outcome, EvaluationResult[Any]]] = {}
    for sensor_name, sensor in measurements.sensors.items():
        for metric_name, outcome in sensor.outcomes.items():
            flat[("sensor", sensor_name, metric_name)] = (outcome, judgment.sensors[sensor_name][metric_name])
    for group_name, group in measurements.groups.items():
        for metric_name, outcome in group.outcomes.items():
            flat[("group", group_name, metric_name)] = (outcome, judgment.groups[group_name][metric_name])
    return flat


@given(
    measurements=_session_measurements_strategy(),
    pair=_thresholds_pair_strategy(),
    target_pair=st.sampled_from(_METRIC_THRESHOLD_FIELDS),
)
def test_session_judgment_is_deterministic_skips_undefined_wires_thresholds_and_is_monotonic(
    measurements: SessionMeasurements,
    pair: tuple[Thresholds, Thresholds],
    target_pair: tuple[str, str],
) -> None:
    """Judge is deterministic, SKIPs undefined metrics, isolates each threshold field, and is monotonic."""
    assert {field_name for _, field_name in _METRIC_THRESHOLD_FIELDS} == {f.name for f in attrs.fields(Thresholds)}

    tight, loose = pair
    j_tight = judge(measurements, tight)
    j_loose = judge(measurements, loose)

    # Pure determinism.
    assert j_tight == judge(measurements, tight)

    tight_flat = _flatten_verdicts(measurements, j_tight)
    loose_flat = _flatten_verdicts(measurements, j_loose)
    target_metric, target_field = target_pair
    single_loose = attrs.evolve(tight, **{target_field: getattr(loose, target_field)})
    single_flat = _flatten_verdicts(measurements, judge(measurements, single_loose))

    for key, (outcome, v_tight) in tight_flat.items():
        _, _, metric_name = key
        _, v_loose = loose_flat[key]
        _, v_single = single_flat[key]
        assert v_single == (v_loose if metric_name == target_metric else v_tight)
        assert v_tight == judge_metric(metric_name, outcome, tight)
        assert v_tight.reason != ""
        if isinstance(outcome, NotMeasured) or not outcome.is_defined:
            assert v_tight.status is EvaluationStatus.SKIPPED
            assert v_loose.status is EvaluationStatus.SKIPPED
            assert v_tight.margin is None
            assert v_loose.margin is None
            assert v_tight.threshold is None
        else:
            assert v_tight.status in (EvaluationStatus.PASS, EvaluationStatus.FAIL)
            assert v_loose.status in (EvaluationStatus.PASS, EvaluationStatus.FAIL)
            assert v_tight.threshold == _expected_threshold(metric_name, tight)
            assert v_loose.threshold == _expected_threshold(metric_name, loose)
            assert v_tight.margin is not None
            assert v_loose.margin is not None
            assert v_loose.margin >= v_tight.margin
            if v_tight.status is EvaluationStatus.PASS:
                assert v_loose.status is EvaluationStatus.PASS

    # Session rollup: FAIL iff any metric failed; SKIPPED never causes FAIL; loosening never turns PASS into FAIL.
    any_fail_tight = any(v.status is EvaluationStatus.FAIL for _, v in tight_flat.values())
    assert j_tight.status is (OverallStatus.FAIL if any_fail_tight else OverallStatus.PASS)
    if j_tight.status is OverallStatus.PASS:
        assert j_loose.status is OverallStatus.PASS
