# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measured clock conversion preserves precision, order and declared support."""

from fractions import Fraction

import numpy as np
import pytest

from cosmos_curator.sensors.clocks import ClockMap, ClockMapChain


def test_epoch_precision_shapes_order_and_snapshot() -> None:
    """Large epochs retain individual ns and caller mutations cannot change maps."""
    epoch = 1_700_000_000_000_000_001
    source = np.array([epoch, epoch + 10, epoch + 20], dtype=np.int64)
    target = np.array([101, 112, 121], dtype=np.int64)
    mapping = ClockMap("device", "trajectory", source, target)
    source[:] = 0
    target[:] = 0
    queries = epoch + np.array([[20, 1, 0], [10, 10, 9]], dtype=np.int64)
    np.testing.assert_array_equal(mapping.map(queries), [[121, 102, 101], [112, 112, 111]])
    assert mapping.map(np.array(epoch, dtype=np.int64)).shape == ()
    assert mapping.map(np.empty((0, 3), dtype=np.int64)).shape == (0, 3)
    assert mapping.source_support_ns == (epoch, epoch + 20)
    assert mapping.target_support_ns == (101, 121)


@pytest.mark.parametrize(
    ("source_span", "target_span"),
    [(2, 3), (3, 2), (10, 11), (11, 10), (10**12, 10**12 - 13), (10**12, 5 * 10**11 + 3)],
)
def test_rounding_matches_exact_rational_arithmetic(source_span: int, target_span: int) -> None:
    """Integer interpolation agrees with exact fractions, including overflow fallback."""
    source_origin, target_origin = -101, 1_700_000_000_000_000_001
    mapping = ClockMap(
        "a",
        "b",
        np.array([source_origin, source_origin + source_span]),
        np.array([target_origin, target_origin + target_span]),
    )
    delta = np.unique(np.linspace(0, source_span, min(source_span + 1, 101), dtype=np.int64))
    expected = [round(Fraction(target_origin) + Fraction(int(d) * target_span, source_span)) for d in delta]
    np.testing.assert_array_equal(mapping.map(source_origin + delta), expected)


@pytest.mark.parametrize(
    ("source", "target"), [([0], [0]), ([0, 0], [1, 2]), ([1, 0], [1, 2]), ([0, 1], [2, 1]), ([0, 1], [2, 2])]
)
def test_invalid_correspondences_rejected(source: list[int], target: list[int]) -> None:
    """Insufficient, repeated or reversed clock anchors cannot define a map."""
    with pytest.raises(ValueError, match="correspondences"):
        ClockMap("a", "b", np.array(source), np.array(target))


def test_support_and_query_dtype_are_enforced() -> None:
    """No implicit extrapolation or floating query conversion is allowed."""
    mapping = ClockMap("a", "b", np.array([10, 20]), np.array([10, 20]))
    for value in (9, 21):
        with pytest.raises(ValueError, match="clock support"):
            mapping.map(np.array([value]))
    with pytest.raises(TypeError, match="int64"):
        mapping.map(np.array([10.0]))
    np.testing.assert_array_equal(mapping.map(np.array([20, 10, 10])), [20, 10, 10])


def test_explicit_clock_chain_intersects_support_and_retains_internal_knots() -> None:
    """Two clocks with drift retain each map's interpolation and exact supported endpoints."""
    first = ClockMap("gps", "utc", np.array([0, 10, 20]), np.array([100, 120, 130]))
    second = ClockMap("utc", "host", np.array([110, 125]), np.array([1000, 1015]))
    chain = ClockMapChain((first, second))
    assert chain.source_support_ns == (5, 15)
    assert chain.target_support_ns == (1000, 1015)
    values = np.array([5, 10, 15])
    np.testing.assert_array_equal(chain.map(values), [1000, 1010, 1015])
    np.testing.assert_array_equal(second.inverse().map(second.map(np.array([110, 125]))), [110, 125])
    with pytest.raises(ValueError, match="common clock support"):
        chain.map(np.array([4, 16]))
    with pytest.raises(ValueError, match="connected clocks"):
        ClockMapChain((second, first))
    outside = ClockMap("utc", "host", np.array([200, 210]), np.array([0, 10]))
    with pytest.raises(ValueError, match="no representable common support"):
        ClockMapChain((first, outside))


def test_bounded_extrapolation_uses_edge_slopes_and_exact_rounding() -> None:
    """Both ends retain their measured slope, shape, query order, and half-even rounding."""
    mapping = ClockMap("a", "b", np.array([10, 20, 40]), np.array([101, 116, 126]), max_extrapolation_ns=3)
    values = np.array([[43, 7, 41], [9, 10, 42], [20, 8, 40]], dtype=np.int64)
    np.testing.assert_array_equal(mapping.map(values), [[128, 96, 126], [100, 101, 127], [116, 98, 126]])
    assert mapping.source_support_ns == (7, 43)
    assert mapping.target_support_ns == (96, 128)
    assert mapping.map(np.array(7, dtype=np.int64)).shape == ()
    assert mapping.map(np.empty((0, 3), dtype=np.int64)).shape == (0, 3)
    for value in (6, 44):
        with pytest.raises(ValueError, match="clock support"):
            mapping.map(np.array([value], dtype=np.int64))


@pytest.mark.parametrize("bound", [-1, True, 1.5, 2**63])
def test_invalid_extrapolation_bounds_are_rejected(bound: object) -> None:
    """Only nonnegative signed-int64 integer durations can authorize extrapolation."""
    with pytest.raises((TypeError, ValueError), match="max_extrapolation_ns"):
        ClockMap("a", "b", np.array([0, 10]), np.array([100, 110]), max_extrapolation_ns=bound)  # type: ignore[arg-type]


@pytest.mark.parametrize("edge", [np.iinfo(np.int64).min, np.iinfo(np.int64).max])
def test_extrapolation_rejects_unrepresentable_target_endpoints(edge: int) -> None:
    """An authorized interval must not wrap around the target's signed-int64 range."""
    target = [edge, edge + 10] if edge < 0 else [edge - 10, edge]
    with pytest.raises(OverflowError, match="int64"):
        ClockMap("a", "b", np.array([0, 10]), np.array(target, dtype=np.int64), max_extrapolation_ns=1)


def test_chain_and_inverse_retain_explicit_extrapolation_bounds() -> None:
    """A chain uses only the interval permitted by every edge, including extrapolated ends."""
    first = ClockMap("a", "b", np.array([10, 20]), np.array([110, 120]), max_extrapolation_ns=5)
    second = ClockMap("b", "c", np.array([112, 118]), np.array([212, 218]), max_extrapolation_ns=3)
    inverse = first.inverse()
    assert inverse.max_extrapolation_ns == 5
    np.testing.assert_array_equal(inverse.map(np.array([105, 125])), [5, 25])
    chain = ClockMapChain((first, second))
    assert chain.source_support_ns == (9, 21)
    assert chain.target_support_ns == (209, 221)
    np.testing.assert_array_equal(chain.map(np.array([21, 9, 15])), [221, 209, 215])
    for value in (8, 22):
        with pytest.raises(ValueError, match="common clock support"):
            chain.map(np.array([value]))
