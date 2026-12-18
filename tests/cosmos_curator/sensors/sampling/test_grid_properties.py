# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for sensor sampling timestamp grids and half-open windows."""

import math
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.sensors.data._validation import INT64_MAX, INT64_MIN
from cosmos_curator.sensors.sampling.grid import (
    GridResolutionError,
    SamplingGrid,
    SamplingWindow,
    make_ts_grid,
    ts_grid_timestamp_count,
)

_NS_PER_SECOND = 1_000_000_000
_EPOCH_NS = 1_700_000_000_123_456_789
_EXACT_DIVISOR_RATES = (1.0, 10.0, 25.0, 50.0, 100.0, 1000.0)
_COMMON_RATES = (*_EXACT_DIVISOR_RATES, 24.0, 29.97, 30.0, 60.0)


@st.composite
def _ts_grid_params_strategy(draw: st.DrawFn) -> tuple[int, int, float]:
    """Generate ``(start_ns, inclusive_end_ns, sample_rate_hz)`` with bounded grid size."""
    start_ns = draw(
        st.one_of(
            st.integers(min_value=-(10**12), max_value=10**12),
            st.integers(min_value=_EPOCH_NS - 10**12, max_value=_EPOCH_NS + 10**12),
        )
    )
    if draw(st.booleans()):
        rate = draw(st.sampled_from(_COMMON_RATES))
    else:
        rate = draw(st.floats(min_value=0.1, max_value=1e6, allow_nan=False, allow_infinity=False))

    step_ns = _NS_PER_SECOND / rate
    k = draw(st.integers(min_value=0, max_value=120))
    # Mix exact step multiples (+/- 1 ns) with arbitrary offsets inside the step.
    mode = draw(st.integers(min_value=0, max_value=1))
    if mode == 0:
        delta = draw(st.integers(min_value=-1, max_value=1))
        span_ns = max(0, round(k * step_ns) + delta)
    else:
        span_ns = draw(st.integers(min_value=0, max_value=max(1, round(120 * step_ns))))
    return start_ns, start_ns + span_ns, rate


@given(params=_ts_grid_params_strategy())
def test_make_ts_grid_bounds_rational_accuracy_and_count_agreement(
    params: tuple[int, int, float],
) -> None:
    """Inclusive and exclusive grids agree, stay within 1 ns of the exact rational grid, and match count helper."""
    start_ns, inclusive_end_ns, rate = params
    exclusive_end_ns = inclusive_end_ns + 1

    inc_start, inc_out_end, inc_ts = make_ts_grid(start_ns, inclusive_end_ns, rate)
    exc_start, exc_out_end, exc_ts = make_ts_grid(start_ns, sample_rate_hz=rate, exclusive_end_ns=exclusive_end_ns)

    assert inc_start == start_ns == exc_start
    assert exc_out_end == exclusive_end_ns
    assert not inc_ts.flags.writeable
    assert not exc_ts.flags.writeable
    np.testing.assert_array_equal(inc_ts, exc_ts)

    assert len(inc_ts) >= 1
    assert int(inc_ts[0]) == start_ns
    assert np.all(np.diff(inc_ts) > 0)
    assert int(inc_ts[-1]) <= inclusive_end_ns < inc_out_end
    assert int(exc_ts[-1]) < exclusive_end_ns

    assert len(exc_ts) == ts_grid_timestamp_count(start_ns, sample_rate_hz=rate, exclusive_end_ns=exclusive_end_ns)

    # Every grid timestamp and the boundary marker lie within 1 ns of the exact rational grid
    # (0 ns for exact divisors of 1e9), confirming no sample was dropped or added past inclusive_end_ns.
    exact_step = Fraction(_NS_PER_SECOND) / Fraction(rate)
    tol = 0 if rate in _EXACT_DIVISOR_RATES else 1
    for k, value in enumerate([*inc_ts.tolist(), inc_out_end]):
        exact_ts = start_ns + round(exact_step * k)
        assert abs(value - exact_ts) <= tol


@given(
    params=_ts_grid_params_strategy(),
    shift=st.one_of(
        st.integers(min_value=-(10**12), max_value=10**12),
        st.integers(min_value=_EPOCH_NS, max_value=_EPOCH_NS + 10**12),
    ),
    extra_steps=st.integers(min_value=0, max_value=30),
)
def test_make_ts_grid_is_translation_invariant_and_prefix_monotonic(
    params: tuple[int, int, float],
    shift: int,
    extra_steps: int,
) -> None:
    """Shifting bounds translates timestamps verbatim; extending end preserves earlier timestamps as a prefix."""
    start_ns, inclusive_end_ns, rate = params
    base_start, base_end, base_ts = make_ts_grid(start_ns, inclusive_end_ns, rate)

    # Keep shifted grid well within int64 bounds.
    if INT64_MIN // 2 < start_ns + shift < INT64_MAX // 2 and INT64_MIN // 2 < base_end + shift < INT64_MAX // 2:
        s_start, s_end, s_ts = make_ts_grid(start_ns + shift, inclusive_end_ns + shift, rate)
        assert s_start == base_start + shift
        assert s_end == base_end + shift
        np.testing.assert_array_equal(s_ts, base_ts + np.int64(shift))

    extra_ns = round(extra_steps * (_NS_PER_SECOND / rate))
    _, _, extended_ts = make_ts_grid(start_ns, inclusive_end_ns + extra_ns, rate)
    assert len(extended_ts) >= len(base_ts)
    np.testing.assert_array_equal(extended_ts[: len(base_ts)], base_ts)


@given(
    start_ns=st.integers(min_value=-1000, max_value=1000),
    shortfall=st.integers(min_value=1, max_value=1000),
    bad_rate=st.floats(min_value=-1000.0, max_value=0.0, allow_nan=False, allow_infinity=False),
    sub_ns_rate=st.floats(min_value=1.5e9, max_value=1e12, allow_nan=False, allow_infinity=False),
)
def test_make_ts_grid_rejects_invalid_arguments_and_resolution_overflows(
    start_ns: int,
    shortfall: int,
    bad_rate: float,
    sub_ns_rate: float,
) -> None:
    """Invalid bounds/rates raise ValueError; sub-nanosecond collisions and int64 overflow raise GridResolutionError."""
    with pytest.raises(ValueError, match="sample_rate_hz"):
        make_ts_grid(start_ns, start_ns + 100, bad_rate)
    with pytest.raises(ValueError, match="end_ns must be greater than or equal to start_ns"):
        make_ts_grid(start_ns, start_ns - shortfall, 10.0)
    with pytest.raises(ValueError, match="exclusive_end_ns must be greater than start_ns"):
        make_ts_grid(start_ns, sample_rate_hz=10.0, exclusive_end_ns=start_ns)
    with pytest.raises(ValueError, match="exactly one"):
        make_ts_grid(start_ns, start_ns + 100, 10.0, exclusive_end_ns=start_ns + 101)
    with pytest.raises(ValueError, match="exactly one"):
        make_ts_grid(start_ns, sample_rate_hz=10.0)
    with pytest.raises(GridResolutionError):
        make_ts_grid(start_ns, start_ns + 10, sub_ns_rate)
    with pytest.raises(GridResolutionError):
        make_ts_grid(INT64_MAX - 10, INT64_MAX, 10.0)


@st.composite
def _sampling_grid_strategy(
    draw: st.DrawFn,
    *,
    equal_stride_duration: bool = False,
) -> SamplingGrid:
    """Generate valid regular or irregular SamplingGrid instances with bounded window counts."""
    start_ns = draw(
        st.one_of(
            st.integers(min_value=-(10**9), max_value=10**9),
            st.integers(min_value=_EPOCH_NS, max_value=_EPOCH_NS + 10**9),
        )
    )
    stride_ns = draw(st.integers(min_value=1, max_value=10**6))
    duration_ns = stride_ns if equal_stride_duration else draw(st.integers(min_value=1, max_value=3 * stride_ns))
    total_span = draw(st.integers(min_value=1, max_value=40 * stride_ns))
    exclusive_end_ns = start_ns + total_span

    # Mix arbitrary interior points with exact window boundary timestamps to hammer half-open exclusion.
    interior: list[int] = []
    if total_span > 1:
        interior_count = draw(st.integers(min_value=0, max_value=30))
        interior = draw(
            st.lists(
                st.integers(min_value=start_ns + 1, max_value=exclusive_end_ns - 1),
                min_size=0,
                max_size=interior_count,
            )
        )
    if total_span > stride_ns:
        max_k = (total_span - 1) // stride_ns
        boundary_ks = draw(st.lists(st.integers(min_value=1, max_value=max_k), min_size=0, max_size=5))
        interior.extend(start_ns + k * stride_ns for k in boundary_ks)

    timestamps = np.array(sorted({start_ns, *interior}), dtype=np.int64)
    return SamplingGrid(
        start_ns=start_ns,
        exclusive_end_ns=exclusive_end_ns,
        timestamps_ns=timestamps,
        stride_ns=stride_ns,
        duration_ns=duration_ns,
    )


@given(grid=_sampling_grid_strategy())
def test_sampling_grid_windows_satisfy_half_open_bounds_and_exact_membership(
    grid: SamplingGrid,
) -> None:
    """Every yielded window has exact nominal half-open bounds and contains exactly the timestamps in [start, end)."""
    windows = list(grid)
    expected_count = math.ceil((grid.exclusive_end_ns - grid.start_ns) / grid.stride_ns)
    assert len(windows) == expected_count

    for k, window in enumerate(windows):
        expected_start = grid.start_ns + k * grid.stride_ns
        expected_end = min(expected_start + grid.duration_ns, grid.exclusive_end_ns)
        assert window.start_ns == expected_start
        assert window.exclusive_end_ns == expected_end
        assert window.start_ns < window.exclusive_end_ns
        assert not window.timestamps_ns.flags.writeable

        mask = (grid.timestamps_ns >= expected_start) & (grid.timestamps_ns < expected_end)
        np.testing.assert_array_equal(window.timestamps_ns, grid.timestamps_ns[mask])
        if len(window):
            assert window.start_ns <= int(window.timestamps_ns[0])
            assert int(window.timestamps_ns[-1]) < window.exclusive_end_ns

    # Whenever stride <= duration, the windows cover every timestamp on the grid without gaps.
    if grid.stride_ns <= grid.duration_ns:
        covered = set()
        for window in windows:
            covered.update(window.timestamps_ns.tolist())
        assert covered == set(grid.timestamps_ns.tolist())


@given(
    grid=_sampling_grid_strategy(equal_stride_duration=True), shift=st.integers(min_value=-(10**12), max_value=10**12)
)
def test_contiguous_sampling_grid_partitions_timestamps_and_commutes_with_shifts(
    grid: SamplingGrid,
    shift: int,
) -> None:
    """Contiguous windows (stride == duration) partition timestamps cleanly and commute with shifts."""
    windows = list(grid)
    concatenated = np.concatenate([w.timestamps_ns for w in windows]) if windows else np.empty(0, dtype=np.int64)
    np.testing.assert_array_equal(concatenated, grid.timestamps_ns)

    # Adjacent windows touch with zero gap and zero overlap.
    for prev, nxt in pairwise(windows):
        assert prev.exclusive_end_ns == nxt.start_ns

    # Translation invariance + mutation isolation of constructor input array.
    mutable_ts = grid.timestamps_ns + np.int64(shift)
    shifted = SamplingGrid(
        start_ns=grid.start_ns + shift,
        exclusive_end_ns=grid.exclusive_end_ns + shift,
        timestamps_ns=mutable_ts,
        stride_ns=grid.stride_ns,
        duration_ns=grid.duration_ns,
    )
    mutable_ts[:] = 0
    shifted_windows = list(shifted)
    assert len(shifted_windows) == len(windows)
    for base_w, shifted_w in zip(windows, shifted_windows, strict=True):
        assert shifted_w.start_ns == base_w.start_ns + shift
        assert shifted_w.exclusive_end_ns == base_w.exclusive_end_ns + shift
        np.testing.assert_array_equal(shifted_w.timestamps_ns, base_w.timestamps_ns + np.int64(shift))


@given(
    origin=st.integers(min_value=-(10**12), max_value=_EPOCH_NS),
    stride_ns=st.integers(min_value=1, max_value=10**6),
    duration_ns=st.integers(min_value=1, max_value=10**6),
)
def test_empty_span_sampling_grid_yields_single_empty_window(
    origin: int,
    stride_ns: int,
    duration_ns: int,
) -> None:
    """A zero-width SamplingGrid yields exactly one empty SamplingWindow at origin."""
    grid = SamplingGrid(
        start_ns=origin,
        exclusive_end_ns=origin,
        timestamps_ns=np.empty(0, dtype=np.int64),
        stride_ns=stride_ns,
        duration_ns=duration_ns,
    )
    windows = list(grid)
    assert len(windows) == 1
    assert isinstance(windows[0], SamplingWindow)
    assert windows[0].start_ns == origin
    assert windows[0].exclusive_end_ns == origin
    assert len(windows[0]) == 0
