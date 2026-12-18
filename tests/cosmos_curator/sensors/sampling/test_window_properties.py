# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for half-open window position selection."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.sensors.data._validation import INT64_MAX, INT64_MIN
from cosmos_curator.sensors.sampling.window import window_positions

_SMALL_TS = st.integers(min_value=-50, max_value=50)
_WIDE_TS = st.integers(min_value=INT64_MIN, max_value=INT64_MAX)


@st.composite
def _window_inputs_strategy(draw: st.DrawFn) -> tuple[list[int], int, int]:
    """Generate arbitrary (possibly unsorted, with duplicates) timestamps and valid half-open bounds."""
    ts_strat = _SMALL_TS if draw(st.booleans()) else _WIDE_TS
    timestamps = draw(st.lists(ts_strat, min_size=0, max_size=40))
    a = draw(ts_strat)
    b = draw(ts_strat)
    start_ns, exclusive_end_ns = (a, b) if a <= b else (b, a)
    return timestamps, start_ns, exclusive_end_ns


@given(inputs=_window_inputs_strategy(), data=st.data())
def test_window_positions_matches_half_open_membership_and_splits_cleanly(
    inputs: tuple[list[int], int, int],
    data: st.DataObject,
) -> None:
    """Without brackets, window_positions returns source indices with start <= t < end and splits additively."""
    timestamps, start_ns, exclusive_end_ns = inputs
    arr = np.array(timestamps, dtype=np.int64)
    got = window_positions(arr, start_ns, exclusive_end_ns, include_brackets=False)

    expected = [idx for idx, t in enumerate(timestamps) if start_ns <= t < exclusive_end_ns]
    assert got.dtype == np.int64
    assert got.tolist() == expected
    assert np.all(np.diff(got) > 0)

    # Half-open additivity: splitting [start, end) at any mid partitions the selected indices.
    mid = data.draw(st.integers(min_value=start_ns, max_value=exclusive_end_ns))
    left = window_positions(arr, start_ns, mid, include_brackets=False)
    right = window_positions(arr, mid, exclusive_end_ns, include_brackets=False)
    assert set(left.tolist()).isdisjoint(right.tolist())
    assert sorted(left.tolist() + right.tolist()) == got.tolist()


@given(inputs=_window_inputs_strategy())
def test_window_positions_with_brackets_selects_nearest_outside_neighbors_breaking_ties_earliest(
    inputs: tuple[list[int], int, int],
) -> None:
    """With include_brackets=True, adds only the closest left (< start) and right (>= end) first-occurrence indices."""
    timestamps, start_ns, exclusive_end_ns = inputs
    arr = np.array(timestamps, dtype=np.int64)
    interior = window_positions(arr, start_ns, exclusive_end_ns, include_brackets=False)
    bracketed = window_positions(arr, start_ns, exclusive_end_ns, include_brackets=True)

    expected_set = set(interior.tolist())
    before = [(idx, t) for idx, t in enumerate(timestamps) if t < start_ns]
    after = [(idx, t) for idx, t in enumerate(timestamps) if t >= exclusive_end_ns]
    if before:
        max_before = max(t for _, t in before)
        left_idx = min(idx for idx, t in before if t == max_before)
        expected_set.add(left_idx)
    if after:
        min_after = min(t for _, t in after)
        right_idx = min(idx for idx, t in after if t == min_after)
        expected_set.add(right_idx)

    assert bracketed.dtype == np.int64
    assert bracketed.tolist() == sorted(expected_set)
    assert len(bracketed) <= len(interior) + 2


@given(
    timestamps=st.lists(st.integers(min_value=-(10**12), max_value=10**12), min_size=0, max_size=30),
    bound_a=st.integers(min_value=-(10**12), max_value=10**12),
    bound_b=st.integers(min_value=-(10**12), max_value=10**12),
    shift=st.integers(min_value=-(10**12), max_value=10**12),
    include_brackets=st.booleans(),
)
def test_window_positions_is_translation_invariant_and_rejects_inverted_bounds(
    timestamps: list[int],
    bound_a: int,
    bound_b: int,
    shift: int,
    *,
    include_brackets: bool,
) -> None:
    """Shifting timestamps and bounds preserves selected indices identically; inverted bounds raise ValueError."""
    start_ns, exclusive_end_ns = (bound_a, bound_b) if bound_a <= bound_b else (bound_b, bound_a)
    arr = np.array(timestamps, dtype=np.int64)
    shifted = arr + np.int64(shift)

    np.testing.assert_array_equal(
        window_positions(arr, start_ns, exclusive_end_ns, include_brackets=include_brackets),
        window_positions(shifted, start_ns + shift, exclusive_end_ns + shift, include_brackets=include_brackets),
    )

    if start_ns < exclusive_end_ns:
        with pytest.raises(ValueError, match="at least start_ns"):
            window_positions(arr, exclusive_end_ns, start_ns, include_brackets=include_brackets)
