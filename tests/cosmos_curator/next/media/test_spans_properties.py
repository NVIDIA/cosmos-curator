# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for integer-timeline span and rounding kernels."""

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.next.media.failures import InvalidMediaError
from cosmos_curator.next.media.spans import (
    Span,
    SpanTimeline,
    fixed_stride_spans,
    last_frame_end_ns,
    nanoseconds_to_ffmpeg_timestamp,
    nearest_integer_frame_rate,
    round_pts_to_ns,
    seconds_to_nanoseconds,
    validate_display_extent,
)

_NS_PER_SEC = 1_000_000_000
_DECIMAL_NS_PER_SEC = Decimal(_NS_PER_SEC)

# Standard media time bases plus arbitrary small positive rationals, including sub-nanosecond ticks.
_COMMON_TIME_BASES = (
    Fraction(1, 1_000),
    Fraction(1, 24_000),
    Fraction(1, 30_000),
    Fraction(1, 90_000),
    Fraction(1001, 24_000),
    Fraction(1001, 30_000),
    Fraction(1, 1_000_000_000),
    Fraction(1, 2_000_000_000),
    Fraction(1, 3_000_000_000),
    Fraction(3, 2),
)


@st.composite
def _time_base_strategy(draw: st.DrawFn) -> Fraction:
    """Generate positive rational time bases covering standard video streams and arbitrary fractions."""
    if draw(st.booleans()):
        return draw(st.sampled_from(_COMMON_TIME_BASES))
    num = draw(st.integers(min_value=1, max_value=10_000))
    den = draw(st.integers(min_value=1, max_value=4_000_000_000))
    return Fraction(num, den)


@st.composite
def _fixed_stride_params_strategy(draw: st.DrawFn) -> tuple[int, int, int, int]:
    """Generate valid ``fixed_stride_spans`` arguments with bounded span count for fast execution."""
    stride_ns = draw(st.integers(min_value=1, max_value=10 * _NS_PER_SEC))
    duration_ns = draw(st.integers(min_value=1, max_value=10 * _NS_PER_SEC))
    # The kernel walks every stride, even through a tail too short to keep.
    min_duration_ns = draw(st.integers(min_value=1, max_value=min(duration_ns, 60 * stride_ns)))

    # Mix general durations with exact tail-boundary values around k * stride + min_duration.
    mode = draw(st.integers(min_value=0, max_value=2))
    if mode == 0:
        source_duration_ns = draw(st.integers(min_value=0, max_value=min_duration_ns))
    elif mode == 1:
        k = draw(st.integers(min_value=0, max_value=60))
        delta = draw(st.integers(min_value=-1, max_value=1))
        source_duration_ns = max(0, k * stride_ns + min_duration_ns + delta)
    else:
        source_duration_ns = draw(st.integers(min_value=0, max_value=60 * stride_ns))

    return source_duration_ns, duration_ns, stride_ns, min_duration_ns


@given(
    start_ns=st.integers(min_value=0, max_value=10**14),
    length_ns=st.integers(min_value=1, max_value=10**14),
    non_positive_length=st.integers(min_value=-(10**12), max_value=0),
)
def test_span_requires_non_negative_start_and_positive_length(
    start_ns: int,
    length_ns: int,
    non_positive_length: int,
) -> None:
    """Span accepts non-empty half-open intervals and isolates each invalid boundary."""
    span = Span(start_ns=start_ns, end_ns=start_ns + length_ns)
    assert span.start_ns == start_ns
    assert span.end_ns == start_ns + length_ns
    assert span.duration_ns == length_ns > 0

    with pytest.raises(ValueError, match="must be >= 0"):
        Span(start_ns=-length_ns, end_ns=start_ns)
    with pytest.raises(ValueError, match="end_ns must be greater than start_ns"):
        Span(start_ns=start_ns, end_ns=start_ns)
    with pytest.raises(ValueError, match="end_ns must be greater than start_ns"):
        Span(start_ns=start_ns, end_ns=start_ns + non_positive_length)


@given(params=_fixed_stride_params_strategy())
def test_fixed_stride_spans_satisfy_exact_count_coverage_overlap_and_tail_bounds(
    params: tuple[int, int, int, int],
) -> None:
    """Keep every stride start with room for the minimum duration and clip ends to the source."""
    source_duration_ns, duration_ns, stride_ns, min_duration_ns = params
    spans = fixed_stride_spans(
        source_duration_ns,
        duration_ns=duration_ns,
        stride_ns=stride_ns,
        min_duration_ns=min_duration_ns,
    )

    starts = range(0, source_duration_ns - min_duration_ns + 1, stride_ns)
    assert spans == tuple(Span(start, min(start + duration_ns, source_duration_ns)) for start in starts)


@given(
    params=_fixed_stride_params_strategy(),
    extra_strides=st.integers(min_value=0, max_value=25),
    data=st.data(),
)
def test_fixed_stride_spans_are_monotonic_in_source_duration(
    params: tuple[int, int, int, int],
    extra_strides: int,
    data: st.DataObject,
) -> None:
    """Extending source_duration_ns never drops a span or shortens an existing span."""
    source_duration_ns, duration_ns, stride_ns, min_duration_ns = params
    extra_ns = extra_strides * stride_ns + data.draw(st.integers(min_value=0, max_value=stride_ns))
    base = fixed_stride_spans(
        source_duration_ns,
        duration_ns=duration_ns,
        stride_ns=stride_ns,
        min_duration_ns=min_duration_ns,
    )
    extended = fixed_stride_spans(
        source_duration_ns + extra_ns,
        duration_ns=duration_ns,
        stride_ns=stride_ns,
        min_duration_ns=min_duration_ns,
    )

    assert len(extended) >= len(base)
    for old_span, new_span in zip(base, extended, strict=False):
        assert new_span.start_ns == old_span.start_ns
        assert new_span.end_ns >= old_span.end_ns


@given(
    source_duration_ns=st.integers(min_value=0, max_value=1000),
    min_duration_ns=st.integers(min_value=1, max_value=100),
    duration_slack_ns=st.integers(min_value=0, max_value=100),
    stride_ns=st.integers(min_value=1, max_value=100),
    non_positive=st.integers(min_value=-1000, max_value=0),
    positive_delta=st.integers(min_value=1, max_value=1000),
)
def test_fixed_stride_spans_rejects_invalid_parameters(
    source_duration_ns: int,
    min_duration_ns: int,
    duration_slack_ns: int,
    stride_ns: int,
    non_positive: int,
    positive_delta: int,
) -> None:
    """Each invalid parameter guard raises ValueError in isolation."""
    duration_ns = min_duration_ns + duration_slack_ns

    with pytest.raises(ValueError, match="non-negative"):
        fixed_stride_spans(
            -positive_delta,
            duration_ns=duration_ns,
            stride_ns=stride_ns,
            min_duration_ns=min_duration_ns,
        )
    for bad_kwargs in (
        {"duration_ns": non_positive, "stride_ns": stride_ns, "min_duration_ns": min_duration_ns},
        {"duration_ns": duration_ns, "stride_ns": non_positive, "min_duration_ns": min_duration_ns},
        {"duration_ns": duration_ns, "stride_ns": stride_ns, "min_duration_ns": non_positive},
    ):
        with pytest.raises(ValueError, match="must all be positive"):
            fixed_stride_spans(source_duration_ns, **bad_kwargs)
    with pytest.raises(ValueError, match="cannot be greater than"):
        fixed_stride_spans(
            source_duration_ns,
            duration_ns=duration_ns,
            stride_ns=stride_ns,
            min_duration_ns=duration_ns + positive_delta,
        )


@given(k=st.integers(min_value=-(10**12), max_value=10**12))
def test_seconds_to_nanoseconds_enforces_round_half_even_on_exact_ties(k: int) -> None:
    """Halfway nanosecond values (k + 0.5) ns round to the even integer for Decimal and str inputs."""
    halfway_ns = Decimal(k) + Decimal("0.5")
    seconds = halfway_ns / _DECIMAL_NS_PER_SEC
    expected = k if k % 2 == 0 else k + 1

    assert seconds_to_nanoseconds(seconds) == expected
    assert seconds_to_nanoseconds(format(seconds, "f")) == expected


@given(
    a=st.decimals(
        min_value=Decimal(-(10**6)), max_value=Decimal(10**6), allow_nan=False, allow_infinity=False, places=12
    ),
    b=st.decimals(
        min_value=Decimal(-(10**6)), max_value=Decimal(10**6), allow_nan=False, allow_infinity=False, places=12
    ),
    shift_seconds=st.integers(min_value=-(10**5), max_value=10**5),
)
def test_seconds_to_nanoseconds_is_monotonic_odd_and_integer_second_translation_invariant(
    a: Decimal,
    b: Decimal,
    shift_seconds: int,
) -> None:
    """seconds_to_nanoseconds preserves order, odd symmetry, and exact integer-second shifts."""
    low, high = (a, b) if a <= b else (b, a)
    assert seconds_to_nanoseconds(low) <= seconds_to_nanoseconds(high)
    assert seconds_to_nanoseconds(-a) == -seconds_to_nanoseconds(a)
    # Integer seconds shift by an even number of nanoseconds (10^9 is even), so half-even ties stay invariant.
    assert seconds_to_nanoseconds(a + shift_seconds) == seconds_to_nanoseconds(a) + shift_seconds * _NS_PER_SEC


@given(ns=st.integers(min_value=-(10**15), max_value=10**15))
def test_nanoseconds_ffmpeg_timestamp_round_trips_without_scientific_notation(ns: int) -> None:
    """Integer nanoseconds format as exact fixed-point decimals and round-trip through seconds_to_nanoseconds."""
    formatted = nanoseconds_to_ffmpeg_timestamp(ns)
    assert "e" not in formatted
    assert "E" not in formatted
    assert Decimal(formatted) * _DECIMAL_NS_PER_SEC == Decimal(ns)
    assert seconds_to_nanoseconds(formatted) == ns


@given(
    pts=st.integers(min_value=-(10**9), max_value=10**9),
    delta_pts=st.integers(min_value=0, max_value=10**6),
    shift_cycles=st.integers(min_value=-1000, max_value=1000),
    time_base=_time_base_strategy(),
)
def test_round_pts_to_ns_is_half_even_monotonic_odd_and_translation_invariant(
    pts: int,
    delta_pts: int,
    shift_cycles: int,
    time_base: Fraction,
) -> None:
    """round_pts_to_ns obeys rational half-even rounding, monotonicity, odd symmetry, and exact shifts."""
    exact = pts * time_base * _NS_PER_SEC
    rounded = round_pts_to_ns(pts, time_base)

    assert abs(Fraction(rounded) - exact) <= Fraction(1, 2)
    if abs(Fraction(rounded) - exact) == Fraction(1, 2):
        assert rounded % 2 == 0

    assert round_pts_to_ns(-pts, time_base) == -rounded
    assert rounded <= round_pts_to_ns(pts + delta_pts, time_base)

    # Shifting by multiples of time_base.denominator adds an even integer number of nanoseconds.
    tick_shift = shift_cycles * time_base.denominator
    ns_shift = shift_cycles * time_base.numerator * _NS_PER_SEC
    assert round_pts_to_ns(pts + tick_shift, time_base) == rounded + ns_shift


@given(n=st.integers(min_value=-(10**6), max_value=10**6))
def test_nearest_integer_frame_rate_uses_half_to_even(n: int) -> None:
    """nearest_integer_frame_rate rounds exact halves to the even integer."""
    expected = n if n % 2 == 0 else n + 1
    assert nearest_integer_frame_rate(n + 0.5) == expected
    assert nearest_integer_frame_rate(float(n)) == n


@given(
    start_ns=st.integers(min_value=-(10**12), max_value=10**12),
    offset_a=st.integers(min_value=-(10**12), max_value=10**12),
    offset_delta=st.integers(min_value=0, max_value=10**12),
    origin_shift=st.integers(min_value=-(10**12), max_value=10**12),
    cycle_shift=st.integers(min_value=-1000, max_value=1000),
    time_base=_time_base_strategy(),
)
def test_span_timeline_first_tick_minimality_monotonicity_and_translation_invariance(
    start_ns: int,
    offset_a: int,
    offset_delta: int,
    origin_shift: int,
    cycle_shift: int,
    time_base: Fraction,
) -> None:
    """first_tick returns the smallest tick at or past start_ns + offset_ns and commutes with shifts."""
    timeline = SpanTimeline(start_ns=start_ns, time_base=time_base, keyframe_ticks=(0,))
    tick_a = timeline.first_tick(offset_a)
    instant_a = start_ns + offset_a

    # Exact minimality characterization.
    assert round_pts_to_ns(tick_a, time_base) >= instant_a
    assert round_pts_to_ns(tick_a - 1, time_base) < instant_a

    # Monotonicity in offset.
    tick_b = timeline.first_tick(offset_a + offset_delta)
    assert tick_a <= tick_b

    # Shifting start_ns and offset_ns oppositely targets the same instant.
    shifted_origin = SpanTimeline(start_ns=start_ns + origin_shift, time_base=time_base, keyframe_ticks=(0,))
    assert shifted_origin.first_tick(offset_a - origin_shift) == tick_a

    # Translating the timeline by an exact integer-second tick cycle shifts first_tick by the matching ticks.
    tick_shift = cycle_shift * time_base.denominator
    ns_shift = cycle_shift * time_base.numerator * _NS_PER_SEC
    translated = SpanTimeline(start_ns=start_ns + ns_shift, time_base=time_base, keyframe_ticks=(0,))
    assert translated.first_tick(offset_a) == tick_a + tick_shift


@given(
    keyframes=st.lists(st.integers(min_value=-(10**9), max_value=10**9), min_size=1, max_size=30, unique=True).map(
        lambda ks: tuple(sorted(ks))
    ),
    tick_a=st.integers(min_value=-(10**9) - 100, max_value=10**9 + 100),
    tick_delta=st.integers(min_value=0, max_value=10**9),
    shift=st.integers(min_value=-(10**9), max_value=10**9),
)
def test_keyframe_at_or_before_exact_predecessor_monotonicity_and_translation_invariance(
    keyframes: tuple[int, ...],
    tick_a: int,
    tick_delta: int,
    shift: int,
) -> None:
    """keyframe_at_or_before finds the greatest keyframe <= tick (clamping early queries) and commutes with shifts."""
    timeline = SpanTimeline(start_ns=0, time_base=Fraction(1, 1000), keyframe_ticks=keyframes)
    kf_a = timeline.keyframe_at_or_before(tick_a)
    kf_b = timeline.keyframe_at_or_before(tick_a + tick_delta)

    for tick in keyframes:
        assert timeline.keyframe_at_or_before(tick) == tick

    assert kf_a in keyframes
    assert kf_a <= kf_b
    if tick_a < keyframes[0]:
        assert kf_a == keyframes[0]
    else:
        assert kf_a == max(k for k in keyframes if k <= tick_a)

    shifted = SpanTimeline(
        start_ns=0,
        time_base=Fraction(1, 1000),
        keyframe_ticks=tuple(k + shift for k in keyframes),
    )
    assert shifted.keyframe_at_or_before(tick_a + shift) == kf_a + shift


@given(
    pts=st.lists(st.integers(min_value=-(10**12), max_value=10**12), min_size=1, max_size=40).map(sorted),
    slack_ns=st.integers(min_value=0, max_value=10**12),
    shortfall_ns=st.integers(min_value=1, max_value=10**12),
    shift=st.integers(min_value=-(10**12), max_value=10**12),
)
def test_validate_display_extent_boundary_and_translation_invariance(
    pts: list[int],
    slack_ns: int,
    shortfall_ns: int,
    shift: int,
) -> None:
    """validate_display_extent accepts duration >= span_ns, rejects below it, and commutes with shifts."""
    arr = np.array(pts, dtype=np.int64)
    shifted = np.array([value + shift for value in pts], dtype=np.int64)
    span_ns = pts[-1] - pts[0]

    for candidate in (arr, shifted):
        validate_display_extent(candidate, span_ns)
        validate_display_extent(candidate, span_ns + slack_ns)
        if span_ns > 0:
            with pytest.raises(InvalidMediaError):
                validate_display_extent(candidate, span_ns - 1)
            with pytest.raises(InvalidMediaError):
                validate_display_extent(candidate, max(0, span_ns - shortfall_ns))


@given(
    first_ts=st.integers(min_value=0, max_value=10**11),
    gaps=st.lists(st.integers(min_value=1, max_value=10**9), min_size=0, max_size=25),
    duration_offset=st.integers(min_value=-(10**9), max_value=2 * 10**9),
    source_frame_rate=st.floats(min_value=0.1, max_value=1000.0, allow_nan=False, allow_infinity=False),
    shift=st.integers(min_value=0, max_value=10**11),
)
def test_last_frame_end_ns_bounds_and_translation_invariance(
    first_ts: int,
    gaps: list[int],
    duration_offset: int,
    source_frame_rate: float,
    shift: int,
) -> None:
    """last_frame_end_ns keeps the final frame inside half-open bounds and commutes with timeline shifts."""
    timestamps = [first_ts]
    for gap in gaps:
        timestamps.append(timestamps[-1] + gap)
    arr = np.array(timestamps, dtype=np.int64)
    last_start = timestamps[-1]
    duration_ns = last_start + duration_offset

    if last_start >= duration_ns:
        with pytest.raises(InvalidMediaError):
            last_frame_end_ns(arr, duration_ns=duration_ns, source_frame_rate=source_frame_rate)
        return

    end_ns = last_frame_end_ns(arr, duration_ns=duration_ns, source_frame_rate=source_frame_rate)
    assert last_start < end_ns <= duration_ns

    expected_period = gaps[-1] if gaps else max(1, round(_NS_PER_SEC / source_frame_rate))
    assert end_ns == min(duration_ns, last_start + expected_period)

    # Shifting both timestamps and duration_ns translates the endpoint by the exact same offset.
    shifted_arr = np.array([value + shift for value in timestamps], dtype=np.int64)
    assert (
        last_frame_end_ns(shifted_arr, duration_ns=duration_ns + shift, source_frame_rate=source_frame_rate)
        == end_ns + shift
    )
