# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for multimodal-split clip grid kernels."""

from decimal import Decimal
from itertools import pairwise

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split.config import (
    MultimodalSplitClipConfig,
    ResolvedMultimodalSplitConfig,
)
from cosmos_curator.next.recipes.multimodal_split.grids import (
    clip_duration_ns,
    plan_clip_spans,
    timeline_end_ns,
)

_NS_PER_SECOND = 1_000_000_000
_EPOCH_NS = 1_700_000_000_000_000_000

_BASE_CONFIG = ResolvedMultimodalSplitConfig.model_validate(
    {
        "schema_version": 2,
        "kind": "multimodal-split",
        "input": {
            "input_path_prefix": "/data/recordings",
            "mp4_index_uri": "/data/recordings/mp4_index.lance",
        },
        "sensors": {
            "front": {
                "sensor_type": "camera",
                "uri_pattern": "camera/front.mp4",
                "time_axis": {"field": "eof_ns", "clock": "sensor_clock"},
            },
        },
        "output": {"path": "/data/output"},
        "clip": {"duration_s": 10.0},
    }
)


@st.composite
def _clip_interval_strategy(draw: st.DrawFn) -> tuple[int, int, int]:
    """Generate valid ``plan_clip_spans`` arguments with bounded span count."""
    start_ns = draw(
        st.one_of(
            st.integers(min_value=0, max_value=10**12),
            st.integers(min_value=_EPOCH_NS, max_value=_EPOCH_NS + 10**12),
        )
    )
    duration_ns = draw(st.integers(min_value=1, max_value=60 * _NS_PER_SECOND))
    mode = draw(st.integers(min_value=0, max_value=2))
    if mode == 0:
        # Exact boundary around k * duration_ns (-1, 0, +1 ns).
        k = draw(st.integers(min_value=0, max_value=50))
        delta = draw(st.integers(min_value=-1, max_value=1))
        span_ns = max(0, k * duration_ns + delta)
    elif mode == 1:
        span_ns = draw(st.integers(min_value=0, max_value=duration_ns))
    else:
        span_ns = draw(st.integers(min_value=0, max_value=50 * duration_ns))
    return start_ns, start_ns + span_ns, duration_ns


@given(params=_clip_interval_strategy())
def test_plan_clip_spans_satisfies_exact_tiling_coverage_and_tail_bounds(
    params: tuple[int, int, int],
) -> None:
    """Emit contiguous full-length half-open spans and discard only a strictly shorter tail."""
    start_ns, end_ns, duration_ns = params
    spans = plan_clip_spans(start_ns=start_ns, end_ns=end_ns, duration_ns=duration_ns)
    total_ns = end_ns - start_ns
    expected_count = total_ns // duration_ns

    assert len(spans) == expected_count
    assert spans == tuple(
        Span(start_ns=start_ns + i * duration_ns, end_ns=start_ns + (i + 1) * duration_ns)
        for i in range(expected_count)
    )

    for prev, nxt in pairwise(spans):
        assert prev.end_ns == nxt.start_ns
    for span in spans:
        assert span.duration_ns == duration_ns > 0
        assert start_ns <= span.start_ns < span.end_ns <= end_ns

    covered_end = spans[-1].end_ns if spans else start_ns
    tail_ns = end_ns - covered_end
    assert 0 <= tail_ns < duration_ns
    assert tail_ns == total_ns % duration_ns


@given(
    params=_clip_interval_strategy(),
    shift=st.one_of(
        st.integers(min_value=0, max_value=10**12),
        st.integers(min_value=_EPOCH_NS, max_value=_EPOCH_NS + 10**12),
    ),
)
def test_plan_clip_spans_is_translation_invariant(
    params: tuple[int, int, int],
    shift: int,
) -> None:
    """Shifting both endpoints shifts every planned span by the exact same offset."""
    start_ns, end_ns, duration_ns = params
    base = plan_clip_spans(start_ns=start_ns, end_ns=end_ns, duration_ns=duration_ns)
    shifted = plan_clip_spans(start_ns=start_ns + shift, end_ns=end_ns + shift, duration_ns=duration_ns)

    assert shifted == tuple(Span(start_ns=s.start_ns + shift, end_ns=s.end_ns + shift) for s in base)


@given(
    params=_clip_interval_strategy(),
    extra_clips=st.integers(min_value=0, max_value=20),
    data=st.data(),
)
def test_plan_clip_spans_preserves_prefix_when_extending_end(
    params: tuple[int, int, int],
    extra_clips: int,
    data: st.DataObject,
) -> None:
    """Extending end_ns never alters or drops previously planned full clips."""
    start_ns, end_ns, duration_ns = params
    extra_ns = extra_clips * duration_ns + data.draw(st.integers(min_value=0, max_value=duration_ns))
    base = plan_clip_spans(start_ns=start_ns, end_ns=end_ns, duration_ns=duration_ns)
    extended = plan_clip_spans(start_ns=start_ns, end_ns=end_ns + extra_ns, duration_ns=duration_ns)

    assert extended[: len(base)] == base


@given(
    start_ns=st.integers(min_value=0, max_value=10**12),
    shortfall_ns=st.integers(min_value=1, max_value=10**12),
    duration_ns=st.integers(min_value=1, max_value=10**12),
    non_positive_duration=st.integers(min_value=-1000, max_value=0),
)
def test_plan_clip_spans_rejects_invalid_bounds_and_duration(
    start_ns: int,
    shortfall_ns: int,
    duration_ns: int,
    non_positive_duration: int,
) -> None:
    """Inverted intervals and non-positive durations raise ValueError."""
    with pytest.raises(ValueError, match="greater than or equal to start_ns"):
        plan_clip_spans(start_ns=start_ns, end_ns=start_ns - shortfall_ns, duration_ns=duration_ns)
    with pytest.raises(ValueError, match="must all be positive"):
        plan_clip_spans(start_ns=start_ns, end_ns=start_ns + duration_ns, duration_ns=non_positive_duration)


@given(
    t0=st.integers(min_value=-(10**15), max_value=2 * _EPOCH_NS),
    shift=st.integers(min_value=-(10**15), max_value=10**15),
)
def test_timeline_end_ns_single_frame_extends_by_one_ns_and_translates(t0: int, shift: int) -> None:
    """A single timestamp cannot show a period, so its exclusive end is t0 + 1."""
    single = np.array([t0], dtype=np.int64)
    shifted = np.array([t0 + shift], dtype=np.int64)
    assert timeline_end_ns(single) == t0 + 1
    assert timeline_end_ns(shifted) == timeline_end_ns(single) + shift


@given(
    t0=st.one_of(
        st.integers(min_value=0, max_value=10**12),
        st.integers(min_value=_EPOCH_NS, max_value=_EPOCH_NS + 10**12),
    ),
    gaps=st.lists(st.integers(min_value=1, max_value=10**9), min_size=1, max_size=40),
    shift=st.integers(min_value=-(10**12), max_value=10**12),
    data=st.data(),
)
def test_timeline_end_ns_strictly_extends_is_translation_invariant_and_endpoint_determined(
    t0: int,
    gaps: list[int],
    shift: int,
    data: st.DataObject,
) -> None:
    """Multi-frame timelines strictly exceed the last timestamp, commute with shifts, and ignore interior jitter."""
    timestamps = [t0]
    for gap in gaps:
        timestamps.append(timestamps[-1] + gap)
    arr = np.array(timestamps, dtype=np.int64)
    end_ns = timeline_end_ns(arr)

    assert end_ns > timestamps[-1]
    assert timeline_end_ns(arr + np.int64(shift)) == end_ns + shift

    # Permuting interior gaps preserves endpoints and count, so timeline_end_ns stays identical.
    if len(gaps) > 1:
        permuted_gaps = data.draw(st.permutations(gaps))
        rebuilt = [t0]
        for gap in permuted_gaps:
            rebuilt.append(rebuilt[-1] + gap)
        assert timeline_end_ns(np.array(rebuilt, dtype=np.int64)) == end_ns


@given(
    t0=st.one_of(
        st.integers(min_value=0, max_value=10**12),
        st.integers(min_value=_EPOCH_NS, max_value=_EPOCH_NS + 10**12),
    ),
    power=st.integers(min_value=1, max_value=6),
    odd_k=st.integers(min_value=1, max_value=10**7).map(lambda x: 2 * x + 1),
)
def test_timeline_end_ns_enforces_round_half_even_on_exact_ties(
    t0: int,
    power: int,
    odd_k: int,
) -> None:
    """When n * span / (n - 1) is an exact half-integer (power-of-two denominator), round half-to-even."""
    # n - 1 = 2**power; span = odd_k * 2**(power - 1) so span / (n - 1) = odd_k / 2 (exact in float64)
    # and n * span / (n - 1) = (2**power + 1) * odd_k / 2 = floor + 0.5.
    denom = 1 << power
    n = denom + 1
    span = odd_k * (1 << (power - 1))
    # Build strictly increasing timestamps from t0 to t0 + span with n elements (requires span >= denom).
    if span < denom:
        return
    base_step, rem = divmod(span, denom)
    timestamps = [t0]
    for idx in range(denom):
        timestamps.append(timestamps[-1] + base_step + (1 if idx < rem else 0))

    half_floor = (n * odd_k) // 2
    expected_offset = half_floor if half_floor % 2 == 0 else half_floor + 1
    assert timeline_end_ns(np.array(timestamps, dtype=np.int64)) == t0 + expected_offset


@given(
    t0=st.one_of(
        st.integers(min_value=0, max_value=10**12),
        st.integers(min_value=_EPOCH_NS, max_value=_EPOCH_NS + 10**12),
    ),
    fps=st.sampled_from((24, 25, 30, 50, 60)),
    seconds=st.integers(min_value=1, max_value=120),
    clip_seconds=st.integers(min_value=1, max_value=20),
)
def test_timeline_end_ns_recovers_exact_duration_for_rounded_integer_fps_cameras(
    t0: int,
    fps: int,
    seconds: int,
    clip_seconds: int,
) -> None:
    """Rounded nanosecond timestamps at standard integer FPS recover exact whole-second ends without dropping clips."""
    n = seconds * fps
    timestamps = np.array([t0 + round(k * _NS_PER_SECOND / fps) for k in range(n)], dtype=np.int64)
    end_ns = timeline_end_ns(timestamps)

    assert end_ns == t0 + seconds * _NS_PER_SECOND
    spans = plan_clip_spans(start_ns=t0, end_ns=end_ns, duration_ns=clip_seconds * _NS_PER_SECOND)
    assert len(spans) == seconds // clip_seconds


@given(
    tenths=st.integers(min_value=1, max_value=100_000),
    scale_exp=st.integers(min_value=0, max_value=6),
)
def test_clip_duration_ns_matches_exact_decimal_nanoseconds(tenths: int, scale_exp: int) -> None:
    """Decimal seconds convert to integer nanoseconds without binary floating-point truncation drift."""
    exact_decimal = Decimal(tenths) / (Decimal(10) ** scale_exp)
    duration_s = float(exact_decimal)
    config = _BASE_CONFIG.model_copy(update={"clip": MultimodalSplitClipConfig(duration_s=duration_s)})
    expected = int(Decimal(str(duration_s)) * _NS_PER_SECOND)

    assert clip_duration_ns(config) == expected
    # For values with <= 6 decimal places and <= 5 significant digits, float(d) round-trips through str() exactly.
    assert clip_duration_ns(config) == int(exact_decimal * _NS_PER_SECOND)
