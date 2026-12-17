# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Probe-metadata gates: strict bounds, the measured bit rate, frame-rate rounding, orientation and order."""

import dataclasses

import pytest

from cosmos_curator.next.filters.contracts import GateReason
from cosmos_curator.next.filters.gates import SourceGatesConfig, bit_rate_rejection, metadata_rejection
from cosmos_curator.next.media.ffmpeg import VideoMetadata


@pytest.fixture
def metadata() -> VideoMetadata:
    """Return probed metadata that passes every gate configured in this module."""
    return VideoMetadata(
        duration_ns=10_000_000_000,
        width=1920,
        height=1080,
        frame_rate=30.0,
        frame_count=300,
        video_codec="h264",
    )


@pytest.mark.parametrize(
    ("duration_ns", "expected"),
    [
        (2_000_000_000, None),
        (1_999_999_999, GateReason.MIN_DURATION),
        (60_000_000_000, None),
        (60_000_000_001, GateReason.MAX_DURATION),
    ],
    ids=["at-minimum", "below-minimum", "at-maximum", "above-maximum"],
)
def test_duration_bounds_are_strict(metadata: VideoMetadata, duration_ns: int, expected: GateReason | None) -> None:
    """A source exactly at a bound passes, and one nanosecond past it is rejected."""
    gates = SourceGatesConfig(min_duration_s=2.0, max_duration_s=60.0)
    assert metadata_rejection(dataclasses.replace(metadata, duration_ns=duration_ns), gates) is expected


@pytest.mark.parametrize(
    ("gates", "duration_ns", "expected"),
    [
        (SourceGatesConfig(min_duration_s=2.0), 1_999_999_999, GateReason.MIN_DURATION),
        (SourceGatesConfig(min_duration_s=2.0), 10**15, None),
        (SourceGatesConfig(max_duration_s=60.0), 60_000_000_001, GateReason.MAX_DURATION),
        (SourceGatesConfig(max_duration_s=60.0), 1, None),
    ],
    ids=["min-only-rejects", "min-only-ignores-length", "max-only-rejects", "max-only-ignores-shortness"],
)
def test_one_duration_bound_checks_only_that_bound(
    metadata: VideoMetadata, gates: SourceGatesConfig, duration_ns: int, expected: GateReason | None
) -> None:
    """A duration bound set alone is evaluated alone, however far the source lies past the other side."""
    assert metadata_rejection(dataclasses.replace(metadata, duration_ns=duration_ns), gates) is expected


@pytest.mark.parametrize(
    ("video_bit_rate", "expected"),
    [
        (4_096_000, None),
        (4_095_999, GateReason.MIN_BIT_RATE),
        (None, None),
        (800, GateReason.MIN_BIT_RATE),
    ],
    ids=["at-minimum", "below-minimum", "unmeasured", "rate-below-1024-is-compared"],
)
def test_bit_rate_rejection_compares_the_indexed_video_rate(
    video_bit_rate: int | None, expected: GateReason | None
) -> None:
    """The indexed video rate decides as reported, while an unmeasured rate passes."""
    gates = SourceGatesConfig(min_bit_rate_bps=1024 * 4000)
    assert bit_rate_rejection(video_bit_rate, gates) is expected


def test_a_source_reporting_no_bit_rate_passes() -> None:
    """A missing rate passes a minimum above the 4,096,000 bit/s that earlier splitters substituted for it."""
    gates = SourceGatesConfig(min_bit_rate_bps=8_000_000)
    assert bit_rate_rejection(None, gates) is None
    assert bit_rate_rejection(7_999_999, gates) is GateReason.MIN_BIT_RATE


@pytest.mark.parametrize(
    ("frame_rate", "rounded", "other"),
    [(23.976, 24, 23), (29.97, 30, 29), (24.5, 24, 25), (25.5, 26, 25)],
)
def test_frame_rate_gate_compares_the_rate_rounded_half_to_even(
    metadata: VideoMetadata, frame_rate: float, rounded: int, other: int
) -> None:
    """The probed rate is accepted by its rounded value and rejected by the neighbouring integer."""
    source = dataclasses.replace(metadata, frame_rate=frame_rate)
    assert metadata_rejection(source, SourceGatesConfig(frame_rates=(rounded,))) is None
    assert metadata_rejection(source, SourceGatesConfig(frame_rates=(other,))) is GateReason.FRAME_RATE


@pytest.mark.parametrize(
    ("frame_rate", "expected"),
    [(24.0, None), (25.0, None), (30.0, None), (26.0, GateReason.FRAME_RATE)],
    ids=["first-listed", "inner-listed", "last-listed", "between-listed"],
)
def test_frame_rate_gate_accepts_every_listed_rate(
    metadata: VideoMetadata, frame_rate: float, expected: GateReason | None
) -> None:
    """Membership decides: an inner listed rate passes, and an unlisted rate inside the listed range is rejected."""
    gates = SourceGatesConfig(frame_rates=(24, 25, 30))
    assert metadata_rejection(dataclasses.replace(metadata, frame_rate=frame_rate), gates) is expected


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (1280, 720, None),
        (720, 1280, None),
        (1920, 1080, None),
        (1080, 1920, None),
        (1279, 720, GateReason.MIN_RESOLUTION),
        (720, 1279, GateReason.MIN_RESOLUTION),
        (1280, 719, GateReason.MIN_RESOLUTION),
        (719, 1280, GateReason.MIN_RESOLUTION),
    ],
)
def test_resolution_gate_compares_long_and_short_sides(
    metadata: VideoMetadata, width: int, height: int, expected: GateReason | None
) -> None:
    """Either orientation is judged by its sides, so a portrait 720x1280 source passes a 1280x720 minimum."""
    gates = SourceGatesConfig(min_long_side=1280, min_short_side=720)
    assert metadata_rejection(dataclasses.replace(metadata, width=width, height=height), gates) is expected


@pytest.mark.parametrize(
    ("gates", "width", "height", "expected"),
    [
        (SourceGatesConfig(min_long_side=1280), 1280, 1, None),
        (SourceGatesConfig(min_long_side=1280), 1, 1279, GateReason.MIN_RESOLUTION),
        (SourceGatesConfig(min_short_side=720), 720, 720, None),
        (SourceGatesConfig(min_short_side=720), 5000, 719, GateReason.MIN_RESOLUTION),
    ],
    ids=["long-only-passes", "long-only-rejects", "short-only-passes", "short-only-rejects"],
)
def test_one_side_minimum_checks_only_that_side(
    metadata: VideoMetadata, gates: SourceGatesConfig, width: int, height: int, expected: GateReason | None
) -> None:
    """An unset side minimum is not evaluated, however small that side is."""
    assert metadata_rejection(dataclasses.replace(metadata, width=width, height=height), gates) is expected


def test_unset_gates_are_not_evaluated(metadata: VideoMetadata) -> None:
    """A source that would fail every other gate passes when only a gate it meets is set."""
    source = dataclasses.replace(metadata, duration_ns=1, frame_rate=1.0, width=1, height=1)
    assert metadata_rejection(source, SourceGatesConfig(max_duration_s=60.0)) is None


def test_the_first_failing_probe_gate_in_reason_order_is_reported(metadata: VideoMetadata) -> None:
    """Each probe-metadata failure is reported only once every earlier cheap gate passes."""
    gates = SourceGatesConfig(
        min_duration_s=2.0,
        max_duration_s=60.0,
        min_bit_rate_bps=4_096_000,
        frame_rates=(30,),
        min_long_side=1280,
        min_short_side=720,
    )
    source = dataclasses.replace(metadata, duration_ns=1, frame_rate=24.0, width=640, height=360)
    repairs: list[dict[str, object]] = [
        {"duration_ns": 61_000_000_000},
        {"duration_ns": 10_000_000_000},
        {"frame_rate": 30.0},
        {"width": 1280, "height": 720},
    ]
    reported = [metadata_rejection(source, gates)]
    for repair in repairs:
        source = dataclasses.replace(source, **repair)
        reported.append(metadata_rejection(source, gates))
    assert reported == [
        GateReason.MIN_DURATION,
        GateReason.MAX_DURATION,
        GateReason.FRAME_RATE,
        GateReason.MIN_RESOLUTION,
        None,
    ]


@pytest.mark.parametrize(
    ("duration_ns", "duration_failure"),
    [(999_999_999, GateReason.MIN_DURATION), (1_000_000_000, None), (2_000_000_001, GateReason.MAX_DURATION)],
)
@pytest.mark.parametrize(("frame_rate", "rate_failure"), [(30.0, None), (24.0, GateReason.FRAME_RATE)])
@pytest.mark.parametrize(("width", "resolution_failure"), [(1280, None), (1279, GateReason.MIN_RESOLUTION)])
def test_probe_gate_precedence_for_every_failure_subset(
    metadata: VideoMetadata,
    duration_ns: int,
    duration_failure: GateReason | None,
    frame_rate: float,
    rate_failure: GateReason | None,
    width: int,
    resolution_failure: GateReason | None,
) -> None:
    """Report the first failing gate in declaration order for every feasible combination."""
    gates = SourceGatesConfig(min_duration_s=1.0, max_duration_s=2.0, frame_rates=(30,), min_long_side=1280)
    source = dataclasses.replace(metadata, duration_ns=duration_ns, width=width, height=720, frame_rate=frame_rate)
    failures = {duration_failure, rate_failure, resolution_failure}
    expected = next((reason for reason in GateReason if reason in failures), None)
    assert metadata_rejection(source, gates) is expected
