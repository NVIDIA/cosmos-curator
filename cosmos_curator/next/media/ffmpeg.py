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

"""Typed FFprobe and FFmpeg contracts for cutting video spans into MP4 clips.

A span is a time range on one source video. Each span becomes one MP4 clip that
holds exactly the source frames the span covers. The encoder uses its initial
picture dimensions; a source that keeps its resolution is not resized.

    source --+--> probe -> size, codec, frame rate, duration; bad media is told
             |             apart from a failure a retry may fix
             +--> one FFmpeg run, the source given once per span:
                    seek to the last keyframe at or before the span start
                      -> decoding starts on a complete picture
                    cut at the span bounds, snapped to the stream's ticks
                      -> exactly the span's frames, none before or after it
                    retime to an integer rate R (optional)
                      -> frames renumbered k/R, none repeated or dropped
                    first audio stream, if any, copied or re-encoded
                      -> kept as context, never re-aligned to the video
                    encode -> one MP4 per span; a failed run leaves none

Spans are offsets on a ``SpanTimeline`` (defined in ``spans``; ``video_timeline.probe_video``
measures one from a source): its zero is
the first decoded video frame and it carries the stream's tick grid and
keyframes, so a span names the same frames for every reader of that timeline.
The spans of one run encode side by side, and each seeks on its own to the
last keyframe at or before its start and decodes from there; for a span that
starts before the source's second keyframe, that is the first keyframe.
"""

import json
import math
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, Self

import attrs

from cosmos_curator.next.media.failures import InvalidMediaError, MediaError, ProbeError, UnsupportedMediaError
from cosmos_curator.next.media.spans import (
    Span,
    SpanTimeline,
    nanoseconds_to_ffmpeg_timestamp,
    seconds_to_nanoseconds,
)

_DECODER_THREADS = 1
_FILTER_THREADS = 1
# libavutil/error.h: AVERROR_INVALIDDATA = FFERRTAG('I', 'N', 'D', 'A').
_AVERROR_INVALIDDATA = -1094995529


class TranscodeSettings(Protocol):
    """Structural settings required by the reusable FFmpeg transcoder.

    These are the settings that decide what the output media *is*, which is why
    callers may fold them into a clip identity. Scheduling knobs that only
    decide how fast it is produced -- thread counts, timeouts -- are passed
    separately so they stay out of that identity.
    """

    @property
    def video_encoder(self) -> str:
        """Return the FFmpeg video encoder name."""
        ...

    @property
    def video_bitrate(self) -> str:
        """Return the FFmpeg target video bitrate."""
        ...

    @property
    def audio_mode(self) -> str:
        """Return the optional audio stream handling mode."""
        ...

    @property
    def frame_rate(self) -> int | None:
        """Return the integer rate R that retimes kept frame k to k/R seconds, or None to keep source timing."""
        ...


@dataclass(frozen=True)
class VideoMetadata:
    """Media fields FFprobe reports for the first video stream of a source or clip."""

    duration_ns: int
    width: int
    height: int
    frame_rate: float
    frame_count: int | None
    video_codec: str


class TranscodeError(MediaError):
    """Raised when FFmpeg cannot produce one planned clip."""


@lru_cache(maxsize=8)
def assert_video_encoder_available(encoder: str) -> None:
    """Fail fast when the requested FFmpeg encoder is absent.

    Memoized so workers can call this per task without re-spawning FFmpeg. The
    driver-side call only proves the driver's FFmpeg build; a heterogeneous
    cluster needs the same assertion where the transcoding actually happens.
    """
    command = ["ffmpeg", "-hide_banner", "-encoders"]
    try:
        result = subprocess.run(  # noqa: S603
            command, check=True, capture_output=True, timeout=30, stdin=subprocess.DEVNULL
        )
    except (subprocess.SubprocessError, FileNotFoundError) as exc:
        msg = f"Failed to query FFmpeg encoders: {exc}"
        raise RuntimeError(msg) from exc
    output = result.stdout.decode("utf-8", errors="replace")
    if any(len(tokens := line.split(maxsplit=2)) > 1 and tokens[1] == encoder for line in output.splitlines()):
        return
    msg = f"FFmpeg does not expose required video encoder {encoder!r}"
    raise RuntimeError(msg)


def probe_video_bytes(video_bytes: bytes) -> VideoMetadata:
    """Probe the first video stream in an in-memory media object."""
    with tempfile.TemporaryDirectory(prefix="curator_next_probe_") as tmp_dir:
        path = Path(tmp_dir) / "media"
        path.write_bytes(video_bytes)
        return probe_video_path(path)


def probe_video_path(path: Path, *, timeout_s: int = 120) -> VideoMetadata:
    """Probe a worker-local media path."""
    return probe_video_source(path, timeout_s=timeout_s)


def probe_video_source(source: str | Path, *, timeout_s: int = 120) -> VideoMetadata:
    """Probe a complete local source or authenticated range-capable HTTP source."""
    source_text = str(source)
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
    ]
    if _is_http_source(source_text):
        command.extend(("-seekable", "1"))
    command.append(source_text)
    try:
        result = subprocess.run(  # noqa: S603
            command, check=True, capture_output=True, timeout=timeout_s, stdin=subprocess.DEVNULL
        )
    except subprocess.TimeoutExpired as exc:
        msg = f"FFprobe timed out after {exc.timeout}s on <source>"
        raise ProbeError(msg) from exc
    except subprocess.CalledProcessError as exc:
        raise _probe_failure(exc, source_text) from exc
    try:
        payload = json.loads(result.stdout)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        msg = "FFprobe returned invalid JSON"
        raise ProbeError(msg) from exc
    if not isinstance(payload, dict):
        msg = "FFprobe returned a non-object payload"
        raise ProbeError(msg)
    return _metadata_from_ffprobe(payload)


def _probe_failure(error: subprocess.CalledProcessError, source: str) -> ProbeError | InvalidMediaError:
    """Recognize local invalid data from FFprobe's structured error, never stderr."""
    diagnostic = _redacted_diagnostic(error.stderr, source)
    # A killed process is inconclusive even if it emitted an error before dying.
    if error.returncode > 0 and not _is_http_source(source):
        try:
            payload = json.loads(error.stdout or b"")
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
        else:
            detail = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(detail, dict) and detail.get("code") == _AVERROR_INVALIDDATA:
                return InvalidMediaError(diagnostic or "FFprobe reported invalid media data")
    return ProbeError(diagnostic or f"FFprobe exited with status {error.returncode}")


def transcode_spans_to_paths(  # noqa: PLR0913
    source: str | Path,
    outputs: Sequence[tuple[Span, Path]],
    config: TranscodeSettings,
    *,
    timeline: SpanTimeline,
    encoder_threads: int = 1,
    timeout_s: int = 120,
) -> None:
    """Transcode several independently seekable spans in one FFmpeg process.

    Spans are offsets on ``timeline``, the first video stream's zero and tick grid;
    each span decodes from the timeline's last keyframe at or before its start, or from
    the first keyframe when none precedes it.
    Decoder and simple-filter parallelism stay single-threaded per clip because
    the batch already supplies clip-level concurrency. ``encoder_threads`` only
    controls each output encoder.

    Without ``frame_rate`` each frame the span keeps is written once at its source
    time measured from the first tick whose rounded nanosecond label reaches the
    span start, with that tick's exact time floored to a whole microsecond. The
    physical tick may precede the bound if it rounds up to it; the native MP4 edit
    list floors the first frame's offset from that origin to a whole millisecond.

    An integer ``frame_rate`` R retimes the clip instead of resampling it: kept
    frame k is written once at exactly k/R seconds and lasts 1/R seconds. A
    constant-rate source at r plays R/r as fast; variable source intervals are
    replaced by equal periods. Resampling to R with ``fps=R`` or ``-r`` fills a 1/R output
    grid from source time, so a source slower than R gains repeated frames and a
    faster one loses frames, instead of writing each kept frame once. Audio,
    copied or re-encoded, keeps source time. Compare frame k's source PTS relative
    to the clip origin with k/R. At constant rate r, this difference grows by
    n * (1/r - 1/R) seconds over n frame periods; that drift is accepted.

    One 50-frame span of a 24.4 fps source taken to R = 24 both ways:

        source  frame i     28     29     30     31     32  ...  49
                at i/r (s)  1.148  1.189  1.230  1.270  1.311    2.008
                            |      |      |      |      |        |
                            |      |      +--+---+      |        |
                            v      v         v          v        v
        fps=R   slot k      28     29        30         31  ...  48
                at k/R (s)  1.167  1.208     1.250      1.292    2.000
                shows i     28     29        31         32       49

        retime  frame i     28     29     30     31     32  ...  49
                at k/R (s)  1.167  1.208  1.250  1.292  1.333    2.042

    ``fps=R`` fills slots from source time: each frame lands in the 1/R slot
    nearest its time, the later of two frames in one slot wins, and a slot no
    frame lands in repeats the one before it. Here frames 30 and 31 share slot
    30, so frame 30 is dropped and 50 frames become 49; when r < R the opposite
    happens and repeated slots can yield more output frames than the span kept.
    The retime renumbers instead, k = i, so every frame is written exactly once.
    Its cost is time, not frames: the clip plays R/r as fast, so frame 49 shows
    at 2.042 s instead of 2.008 s, while the audio recorded with it still plays
    at 2.008 s.

    Both modes rely on two video output options. ``-enc_time_base filter``
    writes each frame at its filter time: k/R after the retime, otherwise its
    source time from that tick. Without it the encoder time base is one
    over the filter link's frame rate, which stays the source's guessed rate r
    even after the retime, so the encoder rounds frame times back onto the
    source's 1/r grid: retimed frames miss k/R by up to half a source frame
    interval, which breaks readers that look frame k up at k/R; a native-rate
    span starting between frames moves every frame by up to half a frame
    interval; and MP4's default variable-rate sync moves frames closer together
    than one tick later or drops them. ``-fps_mode passthrough`` hands every
    frame on unchanged, so keeping each frame does not rest on the default sync
    mode, which follows the muxer: constant frame rate, which repeats or drops
    frames to hold the source rate, unless the muxer accepts variable rates.

    Raises:
        ValueError: ``outputs`` is empty or repeats a destination.
        TranscodeError: FFmpeg timed out, failed, or skipped an output; every
            destination is removed before raising, so a failed run leaves no clip.

    """
    jobs = tuple(outputs)
    if not jobs:
        msg = "At least one span and destination are required"
        raise ValueError(msg)

    destinations = tuple(destination for _, destination in jobs)
    if len(set(destinations)) != len(destinations):
        msg = "FFmpeg output destinations must be unique"
        raise ValueError(msg)

    source_text = str(source)
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.unlink(missing_ok=True)

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-filter_threads",
        str(_FILTER_THREADS),
        "-y",
    ]

    cuts = tuple(_SpanCut.of(span, timeline) for span, _ in jobs)
    input_options = ["-seekable", "1"] if _is_http_source(source_text) else []
    retime_filters = ""
    retime_options: tuple[str, ...] = ()
    if (rate := config.frame_rate) is not None:
        # Reinitialization on a picture format change would restart the setpts frame counter.
        input_options.extend(("-reinit_filter:v:0", "0"))
        # Keep the initial dimensions even when later frames change size. Without scale,
        # the encoder reads the changed pictures as if their geometry had stayed the same.
        retime_filters = f",scale=eval=init,settb=1/{rate},setpts=N"
        # setpts retimes starts, not durations. Set the last sample's period too, preserving
        # separate PTS and DTS: setts defaults both to DTS, which breaks reordered B-frames.
        # The MP4 edit list also needs whole movie ticks per frame, including for reordered
        # pictures. Keep at least the default millisecond precision for audio edits.
        movie_timescale = rate * (1 + 999 // rate)
        retime_options = (
            "-bsf:v",
            f"setts=pts=PTS:dts=DTS:duration=1/({rate}*TB)",
            "-movie_timescale",
            str(movie_timescale),
        )

    # Repeat the input so every output gets independent input-side seeking.
    # This is load-bearing for ranged cloud access and lets each span decode
    # from its own keyframe; a span that starts before the source's second
    # keyframe still decodes from the first.
    for cut in cuts:
        # MP4 seeks by decode time; seeking directly to the start can lose open-GOP leading
        # pictures that reference the previous GOP. Choose the keyframe by presentation time,
        # then shift the floored start to zero so the edit list still presents copied audio from there.
        command.extend(
            (
                "-threads",
                str(_DECODER_THREADS),
                # Without this flag FFmpeg adds the container start time to -ss; these seek times are
                # already absolute, and that start is non-zero when every stream starts late.
                "-seek_timestamp",
                "1",
                "-ss",
                nanoseconds_to_ffmpeg_timestamp(cut.seek_ns),
                "-itsoffset",
                nanoseconds_to_ffmpeg_timestamp(cut.seek_ns - cut.origin_ns),
                "-t",
                nanoseconds_to_ffmpeg_timestamp(cut.input_duration_ns),
                *input_options,
                "-i",
                source_text,
            )
        )

    for input_index, (cut, (_, destination)) in enumerate(zip(cuts, jobs, strict=True)):
        # Input -t bounds audio but counts from the first kept frame, so an inexact start can
        # let video overrun. Trim on the shifted tick grid, then retime only the kept frames.
        # Never append fps=R: it repeats or drops frames (see the docstring). Resizing all
        # clips to a target resolution is a separate step.
        vf = f"trim=start_pts={cut.start_pts}:end_pts={cut.end_pts}{retime_filters}"
        # Keep filter timestamps and one output per kept frame in both modes (see the
        # docstring). Scope both options to video so audio keeps its own time base.
        command.extend(
            (
                "-map",
                f"{input_index}:v:0",
                "-vf",
                vf,
                "-fps_mode:v",
                "passthrough",
                "-enc_time_base:v",
                "filter",
                "-c:v",
                config.video_encoder,
                "-b:v",
                config.video_bitrate,
                "-threads",
                str(encoder_threads),
                *retime_options,
                # The first audio stream rides along as context and is never aligned to the
                # video: no filter retimes it, so after a retime it drifts from the frames,
                # which is accepted. It also starts and ends on the span's video tick bounds,
                # so playback loses up to one tick of audio, or gains at most about a
                # microsecond, at the requested start, and may run up to one tick past the
                # requested end.
                # "?" keeps a source without audio valid.
                "-map",
                f"{input_index}:a:0?",
                "-c:a",
                config.audio_mode,
                "-movflags",
                "+faststart",
                str(destination),
            )
        )

    try:
        subprocess.run(  # noqa: S603
            command, check=True, capture_output=True, timeout=timeout_s, stdin=subprocess.DEVNULL
        )
    except subprocess.TimeoutExpired as exc:
        _remove_destinations(destinations)
        msg = f"FFmpeg timed out after {exc.timeout}s on <source>"
        raise TranscodeError(msg) from exc
    except subprocess.CalledProcessError as exc:
        _remove_destinations(destinations)
        diagnostic = _redacted_diagnostic(exc.stderr, source_text)
        msg = diagnostic or f"FFmpeg exited with status {exc.returncode}"
        raise TranscodeError(msg) from exc

    missing_count = sum(not destination.is_file() for destination in destinations)
    if missing_count:
        _remove_destinations(destinations)
        msg = f"FFmpeg completed without creating {missing_count} of {len(destinations)} expected MP4s"
        raise TranscodeError(msg)


def _remove_destinations(destinations: Sequence[Path]) -> None:
    for destination in destinations:
        destination.unlink(missing_ok=True)


def _is_http_source(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def _microseconds_to_ticks(microseconds: int, time_base: Fraction) -> int:
    """Return ``microseconds`` in whole ``time_base`` ticks, rounded as FFmpeg rescales a parsed time."""
    ticks = Fraction(microseconds, 1_000_000) / time_base
    # FFmpeg rounds to the nearest tick with halves away from zero; round() would take halves to even.
    nearest = math.floor(abs(ticks) + Fraction(1, 2))
    return nearest if ticks >= 0 else -nearest


@attrs.define(frozen=True)
class _SpanCut:
    """The FFmpeg input and trim bounds that keep exactly one span's frames.

    Attributes:
        seek_ns: ``-ss``: the exact time of the last keyframe at or before the start tick (or the first
            keyframe if none precedes it), floored to a whole microsecond.
        origin_ns: The span's first tick floored to a whole microsecond. FFmpeg shifts every frame by minus
            this time, rounded to the nearest tick.
        start_pts: The span's first tick on the shifted timeline, which trim keeps.
        end_pts: The first tick after the span on the shifted timeline, which trim drops.
        input_duration_ns: ``-t``: ``end_pts`` ticks rounded up to a whole microsecond.

    """

    seek_ns: int
    origin_ns: int
    start_pts: int
    end_pts: int
    input_duration_ns: int

    @classmethod
    def of(cls, span: Span, timeline: SpanTimeline) -> Self:
        """Return the cut of ``span``, an offset on ``timeline``."""
        start_tick = timeline.first_tick(span.start_ns)
        # FFmpeg parses -ss, -itsoffset and -t to microseconds, truncating toward zero:
        # -ss -0.0000001 parses as 0, so a source whose clip zero is -100 ns would lose its
        # first frame below time 0. The seek and the origin it is offset from are therefore
        # floored to whole microseconds, which FFmpeg parses exactly in either sign, so the
        # input shift is minus the origin. FFmpeg rounds that shift to the nearest tick, which
        # lands the start frame on exactly 0 while a tick exceeds 2 us and never before 0 on
        # finer bases. That holds only for an origin floored from the start tick's exact time:
        # on a tick under 1 ns, converting that time to integer nanoseconds can round up onto
        # a whole microsecond just after the frame's exact time. Floor the seek keyframe's
        # exact tick time, like the origin, to avoid rounding the seek forward.
        origin_us = math.floor(start_tick * timeline.time_base * 1_000_000)
        shift = _microseconds_to_ticks(-origin_us, timeline.time_base)
        # On finer ticks the span start can land a few ticks after the shifted zero, so a bound
        # measured from the span start, or truncated to microseconds, moves a frame near it
        # across the bound. trim therefore takes integer ticks: the first whose rounded nanosecond
        # label reaches each span bound, moved by the same shift FFmpeg applies to every frame.
        end_pts = timeline.first_tick(span.end_ns) + shift
        # Input -t counts from the first frame kept at or after the shifted zero, so a -t of at
        # least end_pts ticks never cuts a frame trim keeps. FFmpeg rounds -t to the nearest
        # tick, so it is rounded UP to a whole microsecond: truncated, it could end up to a
        # microsecond before end_pts.
        input_duration_us = math.ceil(end_pts * timeline.time_base * 1_000_000)
        # -ss only picks where decoding starts. Accurate seek drops frames before the shifted zero, the origin,
        # so a frame the span holds that is shown before this keyframe but decoded after it stays in the clip.
        keyframe = timeline.keyframe_at_or_before(start_tick)
        seek_us = math.floor(keyframe * timeline.time_base * 1_000_000)
        return cls(
            seek_ns=seek_us * 1_000,
            origin_ns=origin_us * 1_000,
            start_pts=start_tick + shift,
            end_pts=end_pts,
            input_duration_ns=input_duration_us * 1_000,
        )


def _redacted_diagnostic(stderr: bytes | None, source: str) -> str:
    diagnostic = (stderr or b"").decode("utf-8", errors="replace").strip()
    return diagnostic.replace(source, "<source>")


def _metadata_from_ffprobe(payload: dict[str, Any]) -> VideoMetadata:
    streams = payload.get("streams")
    if not isinstance(streams, list):
        msg = "FFprobe payload does not contain a streams list"
        raise ProbeError(msg)
    video_stream = next(
        (stream for stream in streams if isinstance(stream, dict) and stream.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        msg = "No video stream found"
        raise UnsupportedMediaError(msg)

    format_payload = payload.get("format")
    format_duration = format_payload.get("duration") if isinstance(format_payload, dict) else None
    raw_frame_count = video_stream.get("nb_frames")
    try:
        duration_ns = _first_valid_duration_ns(video_stream.get("duration"), format_duration)
        frame_rate = _first_valid_frame_rate(video_stream.get("avg_frame_rate"), video_stream.get("r_frame_rate"))
        # Left unknown rather than estimated from duration and frame rate:
        # the published column is nullable precisely so a container that
        # does not carry a frame count says so instead of guessing. A
        # fragmented MP4 whose moov lists only its first fragment declares
        # that fragment's sample count, which falls short of the stream's
        # duration; a count more than one frame below duration * frame_rate
        # is treated as unknown so partial header counts cannot stand in
        # for the full stream.
        frame_count = int(raw_frame_count) if isinstance(raw_frame_count, str) and raw_frame_count.isdigit() else None
        if frame_count is not None and frame_count + 1 < Fraction(duration_ns, 1_000_000_000) * frame_rate:
            frame_count = None
        return VideoMetadata(
            duration_ns=duration_ns,
            width=int(video_stream["width"]),
            height=int(video_stream["height"]),
            frame_rate=float(frame_rate),
            frame_count=frame_count,
            video_codec=str(video_stream["codec_name"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        msg = f"FFprobe reported an unusable video stream: {exc}"
        raise UnsupportedMediaError(msg) from exc


def _first_valid_duration_ns(*values: Any) -> int:  # noqa: ANN401
    for value in values:
        if value is None:
            continue
        try:
            duration_ns = seconds_to_nanoseconds(str(value))
        except (ArithmeticError, ValueError):
            continue
        if duration_ns >= 0:
            return duration_ns
    msg = "FFprobe did not report a valid source duration"
    raise UnsupportedMediaError(msg)


def _first_valid_frame_rate(*values: Any) -> Fraction:  # noqa: ANN401
    for value in values:
        if not isinstance(value, str):
            continue
        try:
            rate = Fraction(value)
        except (ValueError, ZeroDivisionError):
            continue
        if rate > 0:
            return rate
    msg = "FFprobe did not report a valid positive frame rate"
    raise UnsupportedMediaError(msg)
