# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frame-start membership on indexed video timelines."""

from collections.abc import Callable
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock

import av
import numpy as np
import pytest

from cosmos_curator.next.media import video_timeline
from cosmos_curator.next.media.failures import InvalidMediaError, ProbeError
from cosmos_curator.next.media.packet_index import PacketIndex
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.media.video_timeline import IndexedSpanTimeline
from cosmos_curator.sensors.containers.mp4 import box_probe
from cosmos_curator.sensors.containers.mp4.errors import InvalidFrameByteRangeError, NoKeyframeError
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as rf

type TimelineFactory = Callable[[int, Fraction, tuple[int, ...]], IndexedSpanTimeline]


@pytest.fixture
def timeline_factory() -> TimelineFactory:
    """Build an indexed timeline with test-owned display PTS."""

    def build(start_ns: int, time_base: Fraction, display_pts: tuple[int, ...]) -> IndexedSpanTimeline:
        return IndexedSpanTimeline(
            start_ns=start_ns,
            time_base=time_base,
            keyframe_ticks=(round(start_ns / (time_base * 1_000_000_000)),),
            display_pts_stream=display_pts,
        )

    return build


def test_frame_at_span_start_is_held(timeline_factory: TimelineFactory) -> None:
    """Treat a frame exactly on the inclusive lower bound as part of the span."""
    timeline = timeline_factory(0, Fraction(1, 1_000), (1,))
    assert timeline.holds_frame(Span(start_ns=1_000_000, end_ns=2_000_000))


def test_frame_at_span_end_is_not_held(timeline_factory: TimelineFactory) -> None:
    """Treat a frame exactly on the exclusive upper bound as outside the span."""
    timeline = timeline_factory(0, Fraction(1, 1_000), (0, 2))
    assert not timeline.holds_frame(Span(start_ns=1_000_000, end_ns=2_000_000))


def test_frames_only_around_span_are_not_held(timeline_factory: TimelineFactory) -> None:
    """Reject frames only before and after the interval as evidence of membership."""
    timeline = timeline_factory(0, Fraction(1, 1_000), (0, 3))
    assert not timeline.holds_frame(Span(start_ns=1_000_000, end_ns=2_000_000))


def test_membership_applies_nonzero_first_frame_zero(timeline_factory: TimelineFactory) -> None:
    """Add span offsets to the first decoded frame's source time."""
    timeline = timeline_factory(1_000_000_000, Fraction(1, 1_000), (1_000,))
    assert timeline.holds_frame(Span(start_ns=0, end_ns=1))


@pytest.mark.parametrize(("start_ns", "pts"), [(1, 4), (2, 5)])
def test_membership_uses_decoded_frame_rounding(timeline_factory: TimelineFactory, start_ns: int, pts: int) -> None:
    """Use the decoded-frame rounding rule for sub-nanosecond ticks."""
    timeline = timeline_factory(start_ns, Fraction(1, 3_000_000_000), (pts,))
    assert timeline.holds_frame(Span(start_ns=0, end_ns=1))


def test_span_after_last_display_tick_is_not_held(timeline_factory: TimelineFactory) -> None:
    """Reject a span whose lower bound follows the final display tick."""
    timeline = timeline_factory(0, Fraction(1, 1_000), (0, 1))
    assert not timeline.holds_frame(Span(start_ns=2_000_000, end_ns=3_000_000))


def test_first_frame_without_decoder_context_fails_the_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing decoder context alone is not a permanent source refusal."""
    container = Mock()
    container.streams.video = [Mock(codec_context=None)]
    monkeypatch.setattr(av, "open", Mock(return_value=nullcontext(container)))
    with pytest.raises(ProbeError, match="no decoder context"):
        video_timeline.probe_video(Path("source.mp4"))


def test_probe_returns_canonical_codec_for_decoder_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Return the canonical AV1 name when the packet index reports the decoder alias."""
    source = tmp_path / "source.mp4"
    source.touch()
    ticks = np.zeros(1, dtype=np.int64)
    index = PacketIndex(Fraction(1, 1_000), ticks, ticks, ticks, codec_name="libdav1d", bit_rate_bps=1_000_000)
    monkeypatch.setattr(video_timeline, "_first_frame_time", Mock(return_value=(0, Fraction(1, 1_000))))
    monkeypatch.setattr(video_timeline, "index_packets", Mock(return_value=index))

    assert video_timeline.probe_video(source).video_codec == "av1"


def test_probe_follows_the_decoders_timeline_through_a_mid_frame_edit(tmp_path: Path) -> None:
    """Libav restarts an edit beginning mid-frame at zero; display and keyframe ticks follow it."""
    source = tmp_path / "source.mp4"
    source.write_bytes(
        rf.with_edit(rf.lead_in_clip(), segment_duration=100_000, media_time=12 * rf.CLIP_FRAME_TICKS + 200)
    )
    with av.open(str(source)) as container:
        decoded_pts = tuple(frame.pts for frame in container.decode(container.streams.video[0]))

    timeline = video_timeline.probe_video(source).timeline

    assert decoded_pts[0] == 0
    assert (timeline.start_ns, timeline.display_pts_stream) == (0, decoded_pts)
    # The clip's only keyframe opens the 13-frame lead-in the edit leaves unpresented.
    assert timeline.keyframe_ticks == (-13 * rf.CLIP_FRAME_TICKS,)


@pytest.mark.parametrize(
    "refusal",
    [
        NoKeyframeError("stream has no keyframes"),
        InvalidFrameByteRangeError("sample extends past EOF"),
        av.error.InvalidDataError(0, "corrupt packet"),
    ],
    ids=["no-keyframe", "out-of-eof-sample", "pyav-invalid-data"],
)
def test_index_timeline_maps_typed_media_refusals_to_invalid_media(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refusal: Exception,
) -> None:
    """Convert typed sensor refusals and PyAV InvalidDataError to InvalidMediaError."""
    source = tmp_path / "source.mp4"
    source.write_bytes(rf.CLIP.read_bytes())

    def fail_index(*_args: object, **_kwargs: object) -> object:
        raise refusal

    monkeypatch.setattr(box_probe, "probe_open_video_stream", fail_index)
    with pytest.raises(InvalidMediaError, match="Source cannot be packet-indexed"):
        video_timeline._index_timeline(source)


@pytest.mark.parametrize(
    "fault",
    [ValueError("unexpected caller bug"), OSError("temporary read failure")],
    ids=["plain-value-error", "os-error"],
)
def test_index_timeline_propagates_non_media_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: Exception,
) -> None:
    """Leave plain ValueError and OS failures unclassified so they stop the attempt."""
    source = tmp_path / "source.mp4"
    source.write_bytes(rf.CLIP.read_bytes())

    def fail_index(*_args: object, **_kwargs: object) -> object:
        raise fault

    monkeypatch.setattr(box_probe, "probe_open_video_stream", fail_index)
    with pytest.raises(type(fault), match=str(fault)):
        video_timeline._index_timeline(source)
