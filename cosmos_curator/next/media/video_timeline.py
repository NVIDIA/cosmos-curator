# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Presentation timeline helpers relative to a source's first decoded video frame.

Changes to the packet index, ``holds_frame``, or the probe's media-error classification
require reviewing affected callers' contract versions.
"""

import bisect
from fractions import Fraction
from pathlib import Path
from typing import cast

import attrs
import av
from av.codec.codec import Codec

from cosmos_curator.next.media.failures import InvalidMediaError, ProbeError
from cosmos_curator.next.media.packet_index import index_packets
from cosmos_curator.next.media.spans import Span, SpanTimeline, round_pts_to_ns

# The shared packet index lists every video packet from the MP4 boxes, with exact presentation times. That makes
# holds_frame exact for the packets the index can represent. Its source bit rate divides those packets'
# bytes by the time from the first to the last packet start plus the last start-to-start spacing, so time
# a final frame is held beyond that spacing is not counted. A header-only index would supply decode-order
# times: using them as display times can misclassify a span as frameless and distort the measured packet
# rate. Indexing reads only the staged file's boxes, without another download or pixel decode.


@attrs.define(frozen=True)
class IndexedSpanTimeline(SpanTimeline):
    """Add the packet index's display ticks to a span timeline.

    Attributes:
        display_pts_stream: Exact presentation-ordered stream ticks for every
            video sample a decode presents after libav applies the edit list,
            as the packet index lists them. Keeping them allows span membership
            checks without decoding. The repr leaves this packet-scale array out,
            but equality still compares it. The timeline
            covers only packets present in the indexed file and assumes each listed
            packet decodes to one frame.

    """

    display_pts_stream: tuple[int, ...] = attrs.field(repr=False)

    def holds_frame(self, span: Span) -> bool:
        """Report whether a span holds at least one display-frame start.

        A frame belongs when ``round_pts_to_ns(pts, time_base)`` falls in
        ``[start_ns + span.start_ns, start_ns + span.end_ns)``. The bounds are
        relative to the first decoded frame, and the upper bound is exclusive.
        """
        # Positive time bases make round_pts_to_ns monotonic over presentation-ordered ticks, so
        # first_tick lets us binary-search the stream ticks directly. The index and PyAV-decoded
        # frames share the video stream's time base, so membership uses the same bounds as trim.
        # Another conversion could classify a different frame set.
        index = bisect.bisect_left(self.display_pts_stream, self.first_tick(span.start_ns))
        return index < len(self.display_pts_stream) and self.display_pts_stream[index] < self.first_tick(span.end_ns)


@attrs.define(frozen=True)
class ProbedVideo:
    """Bundle an indexed span timeline with source video metadata.

    Attributes:
        video_codec: Canonical codec name from the packet index, never the decoder name.
        video_bit_rate: Packet-index video bit rate in bits per second, or None if absent or zero.

    """

    timeline: IndexedSpanTimeline
    video_codec: str
    video_bit_rate: int | None


def probe_video(path: Path) -> ProbedVideo:
    """Return the indexed timeline anchored at the first decoded frame and the source video metadata.

    Keyframe ticks, display PTS, video bit rate, and canonical codec come from the
    stream's shared packet index, read without decoding.

    Raises:
        InvalidMediaError: When the source has no video stream, no decodable frame, or invalid data, or
            the sensor refuses its packet index (for example, no keyframe or duplicate timestamps).
        ProbeError: PyAV has no decoder context for the first video stream.

    """
    # The zero is decoded because SpanTimeline counts spans from the first decoded frame; the
    # packet index is a second read because it opens its own container.
    start_ns, time_base = _first_frame_time(path)
    keyframe_ticks, video_bit_rate, video_codec, display_pts_stream = _index_timeline(path)
    timeline = IndexedSpanTimeline(
        start_ns=start_ns,
        time_base=time_base,
        keyframe_ticks=keyframe_ticks,
        display_pts_stream=display_pts_stream,
    )
    return ProbedVideo(timeline=timeline, video_codec=video_codec, video_bit_rate=video_bit_rate)


def _first_frame_time(path: Path) -> tuple[int, Fraction]:
    """Return the first decoded video frame's time in nanoseconds and its stream's time base."""
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                msg = "Source has no video stream"
                raise InvalidMediaError(msg)
            stream = container.streams.video[0]
            # PyAV's stub omits None, returned when libav cannot find the stream's decoder.
            context = cast("av.VideoCodecContext | None", stream.codec_context)
            if context is None:
                # A missing decoder on this worker does not prove the source is invalid.
                msg = "PyAV has no decoder context for the first video stream"
                raise ProbeError(msg)
            context.thread_count = 1
            # The zero is this first decoded frame, not the container start time: FFmpeg takes that from
            # the earliest stream, so it precedes the first video frame when audio starts first.
            for frame in container.decode(stream):
                time_base = frame.time_base
                if frame.pts is None or not time_base:
                    msg = "Decoded video frame has no presentation timestamp"
                    raise InvalidMediaError(msg)
                frame_time_base = Fraction(time_base.numerator, time_base.denominator)
                return round_pts_to_ns(frame.pts, frame_time_base), frame_time_base
    except av.error.InvalidDataError as exc:
        msg = "Source contains invalid video data"
        raise InvalidMediaError(msg) from exc
    msg = "Source contains no decodable video frames"
    raise InvalidMediaError(msg)


def _index_timeline(path: Path) -> tuple[tuple[int, ...], int | None, str, tuple[int, ...]]:
    """Return keyframe ticks, measured bit rate, codec, and display PTS from the first video stream."""
    index = index_packets(path)
    video_codec = Codec(index.codec_name, "r").canonical_name
    # Keep the packet-index rate beside its codec identity. The codec is canonical
    # (av1), never the decoder name (libdav1d) that opened the stream.
    video_bit_rate = index.bit_rate_bps or None
    # Keyframes use the same stream time base as display PTS and decoded frames.
    keyframe_ticks = tuple(index.keyframe_ticks.tolist())
    # The packet index refuses repeated PTS, so display PTS strictly increase, which holds_frame
    # relies on for binary search. They exclude discarded packets: decoders may consume them as
    # references, but no rendered clip contains them.
    display_pts_stream = tuple(index.display_pts_stream.tolist())
    return keyframe_ticks, video_bit_rate, video_codec, display_pts_stream
