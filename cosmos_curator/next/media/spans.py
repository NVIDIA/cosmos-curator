# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic integer-timeline span contracts for Curator Next media.

Video, robot action, and AV remain independent streams during incubation.
Each recipe using these helpers owns its output and recovery compatibility.
Changes to rounding, interval boundaries, or tail retention require reviewing
affected callers and their respective contract versions. Video-cut's
``behavior_version`` applies to its own cutting contract.
"""

import bisect
import math
from decimal import ROUND_HALF_EVEN, Decimal
from fractions import Fraction

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.next.media.failures import InvalidMediaError

_NANOSECONDS_PER_SECOND = Decimal(1_000_000_000)


@attrs.define(frozen=True)
class Span:
    """Inclusive start and exclusive end on a source video's timeline."""

    start_ns: int = attrs.field(validator=attrs.validators.ge(0))
    end_ns: int

    def __attrs_post_init__(self) -> None:
        """Require a nonempty half-open interval."""
        if self.end_ns <= self.start_ns:
            msg = f"Span.end_ns must be greater than start_ns, got end_ns={self.end_ns} <= start_ns={self.start_ns}"
            raise ValueError(msg)

    @property
    def duration_ns(self) -> int:
        """Return the span duration in integer nanoseconds."""
        return self.end_ns - self.start_ns


@attrs.define(frozen=True)
class SpanTimeline:
    """Place span offsets on the tick grid of a source's first video stream.

    Spans are offsets from ``start_ns``, the first decoded frame's presentation time. Every frame
    PTS is a whole, possibly negative, number of ``time_base`` ticks, ``time_base`` is positive, and a frame sits at
    ``round_pts_to_ns(pts, time_base)`` nanoseconds, so a span holds the frames whose times fall in
    ``[start_ns + span.start_ns, start_ns + span.end_ns)``. ``keyframe_ticks`` holds the stream's
    keyframe PTS in ``time_base`` ticks, ascending in presentation order and never empty.
    """

    start_ns: int
    time_base: Fraction
    keyframe_ticks: tuple[int, ...]

    def first_tick(self, offset_ns: int) -> int:
        """Return the first tick whose rounded nanosecond time is at least ``start_ns + offset_ns``."""
        instant_ns = self.start_ns + offset_ns
        tick_ns = self.time_base * 1_000_000_000
        tick = math.ceil(instant_ns / tick_ns)
        # A frame time rounded up to the instant (such as a span bound placed on a frame) is a tick below the ceiling.
        while round_pts_to_ns(tick - 1, self.time_base) >= instant_ns:
            tick -= 1
        return tick

    def keyframe_at_or_before(self, tick: int) -> int:
        """Return the last keyframe tick at or before ``tick``, or the first if none precedes it."""
        index = bisect.bisect_right(self.keyframe_ticks, tick) - 1
        # A tick before the first keyframe gets that keyframe: no sample decoded before it decodes
        # correctly, and a negative index would wrap to the last keyframe.
        return self.keyframe_ticks[max(index, 0)]


def seconds_to_nanoseconds(seconds: float | str | Decimal) -> int:
    """Convert config/probe seconds to integer nanoseconds with one defined rounding rule."""
    value = (seconds if isinstance(seconds, Decimal) else Decimal(str(seconds))) * _NANOSECONDS_PER_SECOND
    return int(value.to_integral_value(rounding=ROUND_HALF_EVEN))


def nearest_integer_frame_rate(frame_rate: float) -> int:
    """Round to nearest with halves to even: 24.5 becomes 24 and 25.5 becomes 26."""
    return round(frame_rate)


def validate_display_extent(display_pts_ns: npt.NDArray[np.int64], duration_ns: int) -> None:
    """Refuse a display timeline that cannot fit its probed duration."""
    # An index builder that refuses empty timestamps can still index an
    # all-discard stream, which leaves an extent with no display frame.
    if len(display_pts_ns) == 0:
        msg = "Source has no displayable frames in its packet index"
        raise InvalidMediaError(msg)
    span_ns = int(display_pts_ns[-1]) - int(display_pts_ns[0])
    # Index timestamps floor while decoded timestamps round, so equality must
    # pass even though the two representations may differ by one nanosecond.
    if span_ns > duration_ns:
        msg = f"Source frames span {span_ns} ns, past the probed duration of {duration_ns} ns"
        raise InvalidMediaError(msg)


def round_pts_to_ns(pts: int, time_base: Fraction) -> int:
    """Convert a stream PTS to nanoseconds, with halves rounded to even.

    The sensor index's ``pts_to_ns`` floors instead, so an index time can sit
    1 ns below this value, enough to place one frame on opposite sides of the
    probed duration.
    """
    return round(pts * time_base * 1_000_000_000)


def nanoseconds_to_ffmpeg_timestamp(nanoseconds: int) -> str:
    """Render integer nanoseconds as an exact decimal timestamp accepted by FFmpeg."""
    seconds = Decimal(nanoseconds) / _NANOSECONDS_PER_SECOND
    return format(seconds, "f")


def last_frame_end_ns(
    timestamps_ns: npt.NDArray[np.int64],
    *,
    duration_ns: int,
    source_frame_rate: float,
) -> int:
    """Return the final frame's exclusive end, capped by the probed duration.

    The timestamps are strictly increasing frame starts relative to the first
    observed frame. For multiple frames, the final observed spacing supplies
    the last frame's duration and follows the stream's variable cadence. A
    single frame has no observed spacing, so its probed frame rate supplies the
    period. The cap preserves a shorter probed endpoint when the spacing-derived
    end is later.

    Raises:
        InvalidMediaError: If the final frame starts at or after ``duration_ns``.

    """
    last_start_ns = int(timestamps_ns[-1])
    # Spans are half-open: an end at or before the final frame's start leaves
    # that frame outside every span, and an end past the probed duration would
    # contradict the probe, so such a source has no consistent extent.
    if last_start_ns >= duration_ns:
        msg = f"Final frame starts at {last_start_ns} ns, not before the probed duration of {duration_ns} ns"
        raise InvalidMediaError(msg)
    # A probed duration can retain container zero and overstate this relative
    # timeline; frame-start timestamps alone omit the final frame's duration.
    frame_period_ns = (
        int(timestamps_ns[-1] - timestamps_ns[-2])
        if len(timestamps_ns) > 1
        else max(1, round(1_000_000_000 / source_frame_rate))
    )
    return min(duration_ns, last_start_ns + frame_period_ns)


def fixed_stride_spans(
    source_duration_ns: int,
    *,
    duration_ns: int,
    stride_ns: int,
    min_duration_ns: int,
) -> tuple[Span, ...]:
    """Generate deterministic fixed-stride spans, retaining a sufficiently long tail.

    Starts advance by ``stride_ns`` while they remain inside the extent. Each
    end clips to that extent, so a tail at least ``min_duration_ns`` remains
    and a shorter one is omitted.
    """
    if source_duration_ns < 0:
        msg = f"source_duration_ns must be non-negative, got {source_duration_ns}"
        raise ValueError(msg)
    if duration_ns <= 0 or stride_ns <= 0 or min_duration_ns <= 0:
        msg = "duration_ns, stride_ns, and min_duration_ns must all be positive"
        raise ValueError(msg)
    if min_duration_ns > duration_ns:
        msg = "min_duration_ns cannot be greater than duration_ns"
        raise ValueError(msg)

    spans: list[Span] = []
    start_ns = 0
    while start_ns < source_duration_ns:
        end_ns = min(start_ns + duration_ns, source_duration_ns)
        if end_ns - start_ns >= min_duration_ns:
            spans.append(Span(start_ns=start_ns, end_ns=end_ns))
        start_ns += stride_ns
    return tuple(spans)
