# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for nearest-timestamp distance and selection kernels."""

from itertools import pairwise

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.sensors.data._validation import INT64_MAX, INT64_MIN
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.sensors.sampling.nearest import (
    NearestTimestampSampler,
    nearest_timestamp_indices,
    timestamp_distance_ns,
)
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy

_FULL_INT64 = st.integers(min_value=INT64_MIN, max_value=INT64_MAX)


@given(
    a=st.lists(_FULL_INT64, min_size=0, max_size=30),
    data=st.data(),
)
def test_timestamp_distance_ns_is_exact_overflow_free_metric_across_full_int64(
    a: list[int],
    data: st.DataObject,
) -> None:
    """timestamp_distance_ns matches arbitrary-precision |a - b| and obeys all metric axioms without int64 wrap."""
    n = len(a)
    b = data.draw(st.lists(_FULL_INT64, min_size=n, max_size=n))
    c = data.draw(st.lists(_FULL_INT64, min_size=n, max_size=n))

    arr_a = np.array(a, dtype=np.int64)
    arr_b = np.array(b, dtype=np.int64)
    arr_c = np.array(c, dtype=np.int64)

    d_ab = timestamp_distance_ns(arr_a, arr_b)
    d_ba = timestamp_distance_ns(arr_b, arr_a)
    d_ac = timestamp_distance_ns(arr_a, arr_c)
    d_bc = timestamp_distance_ns(arr_b, arr_c)

    assert d_ab.dtype == np.uint64
    np.testing.assert_array_equal(d_ab, d_ba)

    for i in range(n):
        exact = abs(a[i] - b[i])
        assert int(d_ab[i]) == exact
        assert (int(d_ab[i]) == 0) is (a[i] == b[i])
        assert int(d_ac[i]) <= int(d_ab[i]) + int(d_bc[i])


@st.composite
def _strictly_increasing_pair_strategy(
    draw: st.DrawFn,
    *,
    min_value: int = INT64_MIN,
    max_value: int = INT64_MAX,
) -> tuple[list[int], list[int]]:
    """Generate strictly increasing source and requested int64 lists, including exact midpoints."""
    src = sorted(
        draw(st.lists(st.integers(min_value=min_value, max_value=max_value), min_size=1, max_size=25, unique=True))
    )
    req_set = set(
        draw(st.lists(st.integers(min_value=min_value, max_value=max_value), min_size=1, max_size=20, unique=True))
    )
    # Inject exact midpoints between adjacent source samples when they are even-spaced.
    for left, right in pairwise(src):
        if (right - left) % 2 == 0 and draw(st.integers(min_value=0, max_value=3)) == 0:
            req_set.add(left + (right - left) // 2)
    return src, sorted(req_set)


@given(pair=_strictly_increasing_pair_strategy())
def test_nearest_timestamp_indices_is_optimal_earlier_tie_breaking_and_monotonic_across_int64(
    pair: tuple[list[int], list[int]],
) -> None:
    """Select the globally closest source index (breaking midpoint ties earlier), monotonically across full int64."""
    source, requested = pair
    src_arr = np.array(source, dtype=np.int64)
    req_arr = np.array(requested, dtype=np.int64)

    indices = nearest_timestamp_indices(src_arr, req_arr)
    assert indices.dtype == np.int64
    assert len(indices) == len(requested)
    assert np.all(np.diff(indices) >= 0)

    for req_ts, chosen_idx in zip(requested, indices.tolist(), strict=True):
        assert 0 <= chosen_idx < len(source)
        chosen_dist = abs(req_ts - source[chosen_idx])
        for k, src_ts in enumerate(source):
            dist = abs(req_ts - src_ts)
            assert chosen_dist <= dist
            if k < chosen_idx:
                assert chosen_dist < dist

    # Self-alignment is the identity permutation.
    np.testing.assert_array_equal(nearest_timestamp_indices(src_arr, src_arr), np.arange(len(source), dtype=np.int64))


@given(
    pair=_strictly_increasing_pair_strategy(min_value=-(10**12), max_value=10**12),
    shift=st.integers(min_value=-(10**12), max_value=10**12),
)
def test_nearest_timestamp_indices_is_translation_invariant(
    pair: tuple[list[int], list[int]],
    shift: int,
) -> None:
    """Translating both source and requested timelines yields identical selected indices."""
    source, requested = pair
    src_arr = np.array(source, dtype=np.int64)
    req_arr = np.array(requested, dtype=np.int64)
    np.testing.assert_array_equal(
        nearest_timestamp_indices(src_arr, req_arr),
        nearest_timestamp_indices(src_arr + np.int64(shift), req_arr + np.int64(shift)),
    )


@given(pair=_strictly_increasing_pair_strategy(min_value=-(10**12), max_value=10**12))
def test_nearest_timestamp_sampler_enforces_exact_max_delta_boundary(
    pair: tuple[list[int], list[int]],
) -> None:
    """NearestTimestampSampler accepts max_delta_ns == worst_delta and rejects worst_delta - 1."""
    source, requested = pair
    src_arr = np.array(source, dtype=np.int64)
    req_arr = np.array(requested, dtype=np.int64)
    sampler = NearestTimestampSampler()

    # Empty references always succeed with an empty selection.
    assert len(sampler.select(src_arr, np.empty(0, dtype=np.int64), policy=NearestTimestampPolicy(max_delta_ns=0))) == 0

    unbounded = sampler.select(src_arr, req_arr, policy=NearestTimestampPolicy(max_delta_ns=None))
    worst_delta = int(np.max(timestamp_distance_ns(src_arr[unbounded], req_arr)))

    at_boundary = sampler.select(src_arr, req_arr, policy=NearestTimestampPolicy(max_delta_ns=worst_delta))
    np.testing.assert_array_equal(at_boundary, unbounded)

    if worst_delta > 0:
        with pytest.raises(AlignmentError) as exc_info:
            sampler.select(src_arr, req_arr, policy=NearestTimestampPolicy(max_delta_ns=worst_delta - 1))
        assert exc_info.value.reason is AlignmentFailureReason.TOLERANCE_EXCEEDED
