# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for bounded piecewise-linear integer clock mappings."""

from fractions import Fraction

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.sensors.clocks import ClockMap, ClockMapChain

_INT64_MIN = int(np.iinfo(np.int64).min)
_INT64_MAX = int(np.iinfo(np.int64).max)
_EPOCH_NS = 1_700_000_000_000_000_001


def _exact_clock_map_value(mapping: ClockMap, query_ns: int) -> Fraction:
    """Interpolate or extrapolate one query in exact rational nanoseconds."""
    src = mapping.source_timestamps_ns
    tgt = mapping.target_timestamps_ns
    if query_ns <= int(src[0]):
        seg = 0
    elif query_ns >= int(src[-1]):
        seg = len(src) - 2
    else:
        seg = int(np.searchsorted(src, query_ns, side="right")) - 1
    s0, s1 = int(src[seg]), int(src[seg + 1])
    t0, t1 = int(tgt[seg]), int(tgt[seg + 1])
    return t0 + Fraction((query_ns - s0) * (t1 - t0), s1 - s0)


@st.composite
def _clock_map_strategy(
    draw: st.DrawFn,
    *,
    source_clock: str = "src",
    target_clock: str = "tgt",
    require_non_contracting: bool = False,
    allow_extrapolation: bool = True,
) -> ClockMap:
    """Generate valid ClockMap instances exercising small, medium, and wide-span overflow fallback paths."""
    num_knots = draw(st.integers(min_value=2, max_value=8))
    scale_mode = draw(st.integers(min_value=0, max_value=2))

    if scale_mode == 0:
        # Small spans hit exact half-integer rounding ties frequently.
        src_origin = draw(st.integers(min_value=-1000, max_value=1000))
        tgt_origin = draw(st.integers(min_value=-1000, max_value=1000))
        span_strategy = st.integers(min_value=1, max_value=40)
    elif scale_mode == 1:
        # Epoch-scale origins with realistic nanosecond spans.
        src_origin = draw(st.integers(min_value=_EPOCH_NS - 10**9, max_value=_EPOCH_NS + 10**9))
        tgt_origin = draw(st.integers(min_value=-(10**12), max_value=_EPOCH_NS + 10**9))
        span_strategy = st.integers(min_value=1, max_value=10**9)
    else:
        # Wide spans where delta * abs(target_span - source_span) exceeds INT64_MAX (overflow fallback path).
        src_origin = draw(st.integers(min_value=-(10**14), max_value=10**14))
        tgt_origin = draw(st.integers(min_value=-(10**14), max_value=10**14))
        span_strategy = st.integers(min_value=10**10, max_value=10**13)

    src_gaps = draw(st.lists(span_strategy, min_size=num_knots - 1, max_size=num_knots - 1))
    if require_non_contracting:
        tgt_gaps = [g + draw(st.integers(min_value=0, max_value=max(1, g))) for g in src_gaps]
    else:
        tgt_gaps = draw(st.lists(span_strategy, min_size=num_knots - 1, max_size=num_knots - 1))

    src = [src_origin]
    tgt = [tgt_origin]
    for sg, tg in zip(src_gaps, tgt_gaps, strict=True):
        src.append(src[-1] + sg)
        tgt.append(tgt[-1] + tg)

    max_extrap = 0
    if allow_extrapolation and draw(st.booleans()):
        # Bound extrapolation proportionally to edge spans so extrapolated targets stay well inside int64.
        edge_bound = min(src_gaps[0], src_gaps[-1], 10**6)
        max_extrap = draw(st.integers(min_value=1, max_value=max(1, edge_bound)))

    return ClockMap(
        source_clock,
        target_clock,
        np.array(src, dtype=np.int64),
        np.array(tgt, dtype=np.int64),
        max_extrapolation_ns=max_extrap,
    )


def _queries_in_support(data: st.DataObject, support: tuple[int, int], *, max_size: int = 24) -> list[int]:
    """Generate query timestamps covering support endpoints, interior points, and edge neighbors."""
    low, high = support
    points = data.draw(st.lists(st.integers(min_value=low, max_value=high), min_size=0, max_size=max_size))
    return [low, high, *points]


@given(mapping=_clock_map_strategy(), data=st.data())
def test_clock_map_matches_exact_rational_half_even_oracle_and_is_monotonic(
    mapping: ClockMap,
    data: st.DataObject,
) -> None:
    """Every interior, overflow-fallback, and extrapolated query matches exact rational half-even rounding."""
    knots = [int(v) for v in mapping.source_timestamps_ns]
    low = max(_INT64_MIN, knots[0] - mapping.max_extrapolation_ns)
    high = min(_INT64_MAX, knots[-1] + mapping.max_extrapolation_ns)
    assert mapping.source_support_ns == (low, high)

    raw_queries = _queries_in_support(data, (low, high))
    # Include all correspondence knots and neighbors around them within support.
    for k in knots:
        raw_queries.append(k)
        if k - 1 >= low:
            raw_queries.append(k - 1)
        if k + 1 <= high:
            raw_queries.append(k + 1)

    queries = np.array(raw_queries, dtype=np.int64)
    mapped = mapping.map(queries)

    for q, got in zip(raw_queries, mapped.tolist(), strict=True):
        assert got == round(_exact_clock_map_value(mapping, q))

    # Knots map exactly, and target_support_ns equals mapped source_support_ns endpoints.
    np.testing.assert_array_equal(mapping.map(mapping.source_timestamps_ns), mapping.target_timestamps_ns)
    assert mapping.target_support_ns == (
        int(mapping.map(np.array([low], dtype=np.int64))[0]),
        int(mapping.map(np.array([high], dtype=np.int64))[0]),
    )

    # Monotonicity across sorted queries.
    sorted_queries = np.sort(queries)
    sorted_mapped = mapping.map(sorted_queries)
    assert np.all(np.diff(sorted_mapped) >= 0)

    # Strict enforcement of support bounds.
    if low > _INT64_MIN:
        with pytest.raises(ValueError, match="clock support"):
            mapping.map(np.array([low - 1], dtype=np.int64))
    if high < _INT64_MAX:
        with pytest.raises(ValueError, match="clock support"):
            mapping.map(np.array([high + 1], dtype=np.int64))


@given(mapping=_clock_map_strategy(), data=st.data())
def test_clock_map_preserves_shape_order_and_snapshot_immutability(
    mapping: ClockMap,
    data: st.DataObject,
) -> None:
    """Map preserves 0D/1D/2D/empty shapes and unsorted query order without mutating inputs."""
    low, high = mapping.source_support_ns
    rows = data.draw(st.integers(min_value=1, max_value=4))
    cols = data.draw(st.integers(min_value=1, max_value=5))
    flat = data.draw(st.lists(st.integers(min_value=low, max_value=high), min_size=rows * cols, max_size=rows * cols))
    arr_2d = np.array(flat, dtype=np.int64).reshape(rows, cols)
    before = arr_2d.copy()

    mapped_2d = mapping.map(arr_2d)
    assert mapped_2d.shape == (rows, cols)
    np.testing.assert_array_equal(arr_2d, before)
    np.testing.assert_array_equal(mapped_2d.reshape(-1), mapping.map(np.array(flat, dtype=np.int64)))

    scalar = np.array(flat[0], dtype=np.int64)
    assert mapping.map(scalar).shape == ()
    assert int(mapping.map(scalar)) == int(mapped_2d[0, 0])
    assert mapping.map(np.empty((0, cols), dtype=np.int64)).shape == (0, cols)

    # Mutating caller-owned constructor arrays cannot change a freshly built ClockMap.
    src_copy = mapping.source_timestamps_ns.copy()
    tgt_copy = mapping.target_timestamps_ns.copy()
    fresh = ClockMap("a", "b", src_copy, tgt_copy, max_extrapolation_ns=mapping.max_extrapolation_ns)
    src_copy[:] = 0
    tgt_copy[:] = 0
    np.testing.assert_array_equal(fresh.map(arr_2d), mapped_2d)


@given(
    mapping=_clock_map_strategy(require_non_contracting=True, allow_extrapolation=False),
    data=st.data(),
)
def test_clock_map_inverse_is_exact_left_inverse_when_non_contracting(
    mapping: ClockMap,
    data: st.DataObject,
) -> None:
    """Non-contracting maps are strictly increasing and their inverse recovers every interior query."""
    inv = mapping.inverse()
    assert inv.source_clock == mapping.target_clock
    assert inv.target_clock == mapping.source_clock

    low, high = mapping.source_support_ns
    unique_queries = np.array(
        sorted(set(data.draw(st.lists(st.integers(min_value=low, max_value=high), min_size=1, max_size=24)))),
        dtype=np.int64,
    )
    mapped = mapping.map(unique_queries)
    assert np.all(np.diff(mapped) > 0)
    np.testing.assert_array_equal(inv.map(mapped), unique_queries)
    np.testing.assert_array_equal(mapping.map(inv.map(mapping.target_timestamps_ns)), mapping.target_timestamps_ns)


@given(
    mapping=_clock_map_strategy(allow_extrapolation=True),
    source_shift=st.integers(min_value=-(10**12), max_value=10**12),
    half_target_shift=st.integers(min_value=-(10**12), max_value=10**12),
    data=st.data(),
)
def test_clock_map_translation_invariance_under_source_and_even_target_shifts(
    mapping: ClockMap,
    source_shift: int,
    half_target_shift: int,
    data: st.DataObject,
) -> None:
    """Shifting source knots + queries leaves output unchanged; even target shifts commute with half-even rounding."""
    even_target_shift = 2 * half_target_shift
    low, high = mapping.source_support_ns
    # Keep shifted arrays comfortably inside int64.
    if (
        low + source_shift <= _INT64_MIN // 2
        or high + source_shift >= _INT64_MAX // 2
        or mapping.target_support_ns[0] + even_target_shift <= _INT64_MIN // 2
        or mapping.target_support_ns[1] + even_target_shift >= _INT64_MAX // 2
    ):
        return

    queries = np.array(_queries_in_support(data, (low, high), max_size=16), dtype=np.int64)
    base = mapping.map(queries)

    shifted = ClockMap(
        mapping.source_clock,
        mapping.target_clock,
        mapping.source_timestamps_ns + np.int64(source_shift),
        mapping.target_timestamps_ns + np.int64(even_target_shift),
        max_extrapolation_ns=mapping.max_extrapolation_ns,
    )
    np.testing.assert_array_equal(shifted.map(queries + np.int64(source_shift)), base + np.int64(even_target_shift))


@st.composite
def _connected_chain_strategy(draw: st.DrawFn) -> tuple[ClockMap, ...]:
    """Generate a 2- or 3-hop ClockMapChain guaranteed to share nonempty common support."""
    num_hops = draw(st.integers(min_value=2, max_value=3))
    first = draw(_clock_map_strategy(source_clock="c0", target_clock="c1", allow_extrapolation=True))
    maps: list[ClockMap] = [first]

    # Track one guaranteed reachable anchor through every hop so common support is non-empty.
    anchor = int(first.source_timestamps_ns[0])
    current = int(first.map(np.array([anchor], dtype=np.int64))[0])

    for hop in range(1, num_hops):
        # Build next map whose source interval covers ``current`` (plus random overlap on each side).
        left_pad = draw(st.integers(min_value=0, max_value=50))
        right_pad = draw(st.integers(min_value=1, max_value=50))
        num_knots = draw(st.integers(min_value=2, max_value=5))
        src_start = current - left_pad
        src_gaps = draw(
            st.lists(st.integers(min_value=1, max_value=40), min_size=num_knots - 1, max_size=num_knots - 1)
        )
        if sum(src_gaps) < left_pad + right_pad:
            src_gaps[-1] += left_pad + right_pad - sum(src_gaps)
        tgt_origin = draw(st.integers(min_value=-10_000, max_value=10_000))
        tgt_gaps = draw(
            st.lists(st.integers(min_value=1, max_value=40), min_size=num_knots - 1, max_size=num_knots - 1)
        )

        src = [src_start]
        tgt = [tgt_origin]
        for sg, tg in zip(src_gaps, tgt_gaps, strict=True):
            src.append(src[-1] + sg)
            tgt.append(tgt[-1] + tg)

        max_extrap = draw(st.integers(min_value=0, max_value=min(10, src_gaps[0], src_gaps[-1])))
        edge = ClockMap(
            f"c{hop}",
            f"c{hop + 1}",
            np.array(src, dtype=np.int64),
            np.array(tgt, dtype=np.int64),
            max_extrapolation_ns=max_extrap,
        )
        maps.append(edge)
        current = int(edge.map(np.array([current], dtype=np.int64))[0])

    return tuple(maps)


def _sequential_map(maps: tuple[ClockMap, ...], queries: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    result = queries
    for edge in maps:
        result = edge.map(result)
    return result


@given(maps=_connected_chain_strategy(), data=st.data())
def test_clock_map_chain_computes_exact_common_support_and_composes_monotonically(
    maps: tuple[ClockMap, ...],
    data: st.DataObject,
) -> None:
    """ClockMapChain matches hop-by-hop composition, is monotonic, and computes the exact tight common support."""
    chain = ClockMapChain(maps)
    low, high = chain.source_support_ns
    assert low <= high
    assert chain.source_clock == maps[0].source_clock
    assert chain.target_clock == maps[-1].target_clock

    queries = np.array(_queries_in_support(data, (low, high), max_size=20), dtype=np.int64)
    got = chain.map(queries)
    expected = _sequential_map(maps, queries)
    np.testing.assert_array_equal(got, expected)

    sorted_queries = np.sort(queries)
    assert np.all(np.diff(chain.map(sorted_queries)) >= 0)
    assert chain.target_support_ns == (
        int(chain.map(np.array([low], dtype=np.int64))[0]),
        int(chain.map(np.array([high], dtype=np.int64))[0]),
    )

    # Tightness: stepping 1 ns outside common support must be rejected both by chain and by sequential hops.
    first_low, first_high = maps[0].source_support_ns
    if low > _INT64_MIN:
        with pytest.raises(ValueError, match="common clock support"):
            chain.map(np.array([low - 1], dtype=np.int64))
        if low > first_low:
            with pytest.raises(ValueError, match="clock support"):
                _sequential_map(maps, np.array([low - 1], dtype=np.int64))
    if high < _INT64_MAX:
        with pytest.raises(ValueError, match="common clock support"):
            chain.map(np.array([high + 1], dtype=np.int64))
        if high < first_high:
            with pytest.raises(ValueError, match="clock support"):
                _sequential_map(maps, np.array([high + 1], dtype=np.int64))
