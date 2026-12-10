# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Timeline rounding, keyframe lookup, display-extent checks, and final-frame extents.

Final-frame extents are measured on a first-frame-relative timeline and capped by the probed duration.
"""

from fractions import Fraction

import numpy as np
import pytest

from cosmos_curator.next.media.failures import InvalidMediaError
from cosmos_curator.next.media.spans import (
    SpanTimeline,
    last_frame_end_ns,
    nearest_integer_frame_rate,
    validate_display_extent,
)

_FINAL_START_NS = 1_000_000_000


@pytest.mark.parametrize(("frame_rate", "expected"), [(24.5, 24), (25.5, 26)])
def test_nearest_integer_frame_rate_uses_halves_to_even(frame_rate: float, expected: int) -> None:
    """Frame-rate comparisons share Python's nearest-integer ties-to-even rule."""
    assert nearest_integer_frame_rate(frame_rate) == expected


def test_keyframe_lookup_before_first_keyframe_returns_the_first() -> None:
    """Clamp an early query to the first keyframe instead of wrapping to the last."""
    timeline = SpanTimeline(start_ns=0, time_base=Fraction(1, 1_000_000_000), keyframe_ticks=(100, 200))
    assert timeline.keyframe_at_or_before(99) == 100


@pytest.mark.parametrize("duration_ns", [_FINAL_START_NS - 1, _FINAL_START_NS])
def test_final_frame_starting_at_or_past_the_probed_duration_is_refused(duration_ns: int) -> None:
    """No end within the probed duration lets a half-open span contain this final frame."""
    timestamps_ns = np.array([0, _FINAL_START_NS], dtype=np.int64)
    with pytest.raises(InvalidMediaError, match="not before the probed duration"):
        last_frame_end_ns(timestamps_ns, duration_ns=duration_ns, source_frame_rate=1.0)


def test_cap_one_nanosecond_past_the_final_start_keeps_the_final_frame() -> None:
    """The probed duration still caps the end when it leaves the final frame a positive interval."""
    timestamps_ns = np.array([0, _FINAL_START_NS], dtype=np.int64)
    end_ns = last_frame_end_ns(timestamps_ns, duration_ns=_FINAL_START_NS + 1, source_frame_rate=1.0)
    assert end_ns == _FINAL_START_NS + 1


def test_display_extent_accepts_a_span_equal_to_the_probed_duration() -> None:
    """Accept equality because indexed timestamps floor while decoded timestamps round."""
    validate_display_extent(np.array([10, 20], dtype=np.int64), 10)


def test_display_extent_refuses_one_nanosecond_past_the_probed_duration() -> None:
    """Refuse the first display span outside the probed duration."""
    with pytest.raises(InvalidMediaError, match="Source frames span 11 ns, past the probed duration of 10 ns"):
        validate_display_extent(np.array([10, 21], dtype=np.int64), 10)


def test_display_extent_refuses_an_empty_timeline() -> None:
    """Refuse a consumer that has no displayable frame to plan from."""
    with pytest.raises(InvalidMediaError, match="Source has no displayable frames in its packet index"):
        validate_display_extent(np.array([], dtype=np.int64), 10)
