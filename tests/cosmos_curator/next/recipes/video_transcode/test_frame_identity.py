# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration checks that transcoded clips keep video-cut span frame identity.

Every source frame is two flat colours, one per half, that together name its index (one colour while
the index is below 256), so a decoded clip frame names its source index. A span's expected frames are
the ones video-cut's own decoded timeline places in it, and spans come from the production planners:
fixed-stride tiling and TransNetV2 scene tiling.
"""

import json
import math
import shutil
import struct
import subprocess
from collections.abc import Callable
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import attrs
import av
import numpy as np
import pytest

from cosmos_curator.next.media import ffmpeg
from cosmos_curator.next.media.spans import (
    Span,
    SpanTimeline,
    fixed_stride_spans,
    round_pts_to_ns,
    seconds_to_nanoseconds,
)
from cosmos_curator.next.media.video_timeline import ProbedVideo, probe_video
from cosmos_curator.next.recipes.video_cut import transnetv2
from cosmos_curator.next.recipes.video_cut.config import TransNetV2Config
from cosmos_curator.next.recipes.video_transcode.config import SourceTranscodeSettings, TranscodeConfig

pytestmark = pytest.mark.integration

_W = _H = 64
_STRIDES = (53, 97, 151)
_NUM_FRAMES = 120
_MIN_SPAN_S = 0.2
# Not a whole number of frames at 25, 30, or 30000/1001 fps, so spans start between frames.
_BETWEEN_FRAME_STRIDE_S = 0.97
# Scenes start at frames 34 and 70; at 30000/1001 their nanosecond times round up past their ticks.
_TRANSITION_FRAMES = (32, 33, 69)
_FIXTURE_NAMES = (
    "aligned_30_audio",
    "gap_500ms",
    "delayed_streams_500ms",
    "native_25",
    "coarse_tb_25",
    "ntsc_30000_1001",
    "mpeg4_bframes_cgop",
    "mpeg4_bframes_open_gop",
    "mpeg4_open_gop_tb30",
    "mpegts_gap_21ms",
)
_OPEN_GOP_FIXTURES = ("mpeg4_bframes_open_gop", "mpeg4_open_gop_tb30")
# Integer-rate sources long enough that a stride span outruns one 256-frame colour cycle and, at
# 30000/1001, the 500 frames from which resampling with fps=30 repeats a frame.
# 29.97 rounds up to 30 and 24.4 rounds down to 24, so one retime speeds the video up and the other slows it down.
_LONG_NUM_FRAMES = 700
_LONG_STRIDE_S = 20.5
_LONG_RATES = {
    "ntsc_long": Fraction(30000, 1001),
    "rate_24_4": Fraction(122, 5),
}
# Frame N's tick on a 1/90000 time base: 30 fps, then ten frames 7 ms apart, then 30 fps again. FFmpeg
# still guesses 30 fps for the stream, and a 7 ms step is under half of a 1/30 s frame interval.
_VFR_NUM_FRAMES = 45
_VFR_TICKS = "if(lt(N\\,20)\\,3000*N\\,if(lt(N\\,30)\\,60000+630*(N-20)\\,65670+3000*(N-29)))"


def _require(tool: str) -> str:
    path = shutil.which(tool)
    assert path is not None, f"{tool} not on PATH"
    return path


def _colour(index: int) -> tuple[int, int, int]:
    return (index * _STRIDES[0] % 256, index * _STRIDES[1] % 256, index * _STRIDES[2] % 256)


def _frame_colours(index: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return the top- and bottom-half colours of frame ``index``.

    ``_colour`` repeats every 256 frames, so the bottom half moves one extra stride per cycle; the pair
    stays unique up to 65,536 frames and both halves match below 256.
    """
    return _colour(index), _colour(index + index // 256)


def _fps_text(fps: Fraction) -> str:
    return f"{fps.numerator}/{fps.denominator}" if fps.denominator != 1 else str(fps.numerator)


def _build_indexed_mp4(
    destination: Path,
    *,
    num_frames: int,
    fps: Fraction,
    video_delay_s: float = 0.0,
    audio_delay_s: float = 0.0,
    with_audio: bool = True,
    encoder: str = "libopenh264",
    extra_video_args: list[str] | None = None,
    mux_format: str | None = None,
) -> None:
    ffmpeg_bin = _require("ffmpeg")
    if encoder == "libopenh264":
        ffmpeg.assert_video_encoder_available(encoder)
    raw = destination.with_suffix(".rgb")
    with raw.open("wb") as handle:
        for index in range(num_frames):
            frame = np.empty((_H, _W, 3), dtype=np.uint8)
            frame[: _H // 2], frame[_H // 2 :] = _frame_colours(index)
            handle.write(frame.tobytes())
    command = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
    if with_audio:
        command.extend(["-f", "lavfi", "-t", str(num_frames / float(fps) + video_delay_s + 1), "-i", "anullsrc"])
    command.extend(
        [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{_W}x{_H}",
            "-r",
            _fps_text(fps),
            "-i",
            str(raw),
        ]
    )
    if video_delay_s:
        command.extend(["-vf", f"setpts=PTS+{video_delay_s}/TB"])
    if with_audio and audio_delay_s:
        command.extend(["-af", f"asetpts=PTS+{audio_delay_s}/TB"])
    command.extend(["-c:v", encoder])
    if extra_video_args:
        command.extend(extra_video_args)
    command.extend(["-pix_fmt", "yuv420p"])
    if with_audio:
        command.extend(["-c:a", "aac", "-shortest"])
    if mux_format == "mpegts":
        command.extend(["-f", "mpegts"])
    else:
        command.append("-movflags")
        command.append("+faststart")
    command.append(str(destination))
    subprocess.run(command, check=True, capture_output=True, timeout=120)  # noqa: S603


def _ts_to_mp4(ts_path: Path, mp4_path: Path) -> None:
    ffmpeg_bin = _require("ffmpeg")
    subprocess.run(  # noqa: S603
        [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(ts_path), "-c", "copy", str(mp4_path)],
        check=True,
        capture_output=True,
        timeout=120,
    )


_MP4_SAMPLE_TABLE_PATH = frozenset({b"moov", b"trak", b"mdia", b"minf", b"stbl"})


def _mp4_box_offsets(data: bytearray, kind: bytes, start: int = 0, end: int | None = None) -> list[int]:
    """Return the offset of every ``kind`` box on the movie, track, media and sample-table path."""
    end = len(data) if end is None else end
    offsets: list[int] = []
    while start + 8 <= end:
        size, box = struct.unpack_from(">I4s", data, start)
        if size < 8:
            break
        if box == kind:
            offsets.append(start)
        elif box in _MP4_SAMPLE_TABLE_PATH:
            offsets.extend(_mp4_box_offsets(data, kind, start + 8, start + size))
        start += size
    return offsets


def _present_first_sample_at(path: Path, first_pts: int) -> None:
    """Shift the only track's composition offsets so its first sample, a keyframe, is shown at ``first_pts``.

    FFmpeg's MP4 muxer moves a negative start to 0 or hides it behind an edit list, so a source whose first
    decoded frame has a negative time needs signed (version 1) ``ctts`` offsets and no edit list.
    """
    data = bytearray(path.read_bytes())
    (ctts,) = _mp4_box_offsets(data, b"ctts")
    (entry_count,) = struct.unpack_from(">I", data, ctts + 12)
    entries = ctts + 16
    # The first sample decodes at time 0, so its offset is its presentation time.
    shift = struct.unpack_from(">i", data, entries + 4)[0] - first_pts
    for index in range(entry_count):
        sample_count, offset = struct.unpack_from(">Ii", data, entries + 8 * index)
        struct.pack_into(">Ii", data, entries + 8 * index, sample_count, offset - shift)
    data[ctts + 8] = 1
    path.write_bytes(data)


def _ffprobe_entry(path: Path, entry: str) -> str:
    return subprocess.run(  # noqa: S603
        [
            _require("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            entry,
            "-of",
            "csv=p=0",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()


def _frame_times(path: Path) -> list[Fraction]:
    """Return each decoded video frame's presentation time in seconds, in decode output order."""
    with av.open(str(path)) as container:
        return [frame.pts * frame.time_base for frame in container.decode(video=0)]


@attrs.define(frozen=True)
class SourceFixture:
    """One synthetic source with video-cut's decoded timeline and the planner inputs production derives."""

    name: str
    path: Path
    num_frames: int
    timestamps_ns: np.ndarray
    probed: ProbedVideo
    duration_ns: int
    source_frame_rate: float
    stride_s: float


def _decoded_frame_ids(clip: Path, *, num_frames: int) -> list[int]:
    ffmpeg_bin = _require("ffmpeg")
    payload = subprocess.run(  # noqa: S603
        [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(clip),
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    if not payload:
        return []
    frames = np.frombuffer(payload, dtype=np.uint8).reshape(-1, _H, _W, 3)
    means = np.stack((frames[:, : _H // 2].mean(axis=(1, 2)), frames[:, _H // 2 :].mean(axis=(1, 2))), axis=1)
    colours = np.array([_frame_colours(index) for index in range(num_frames)], dtype=np.float64)
    distances = ((means[:, None] - colours[None]) ** 2).sum(axis=(2, 3))
    return [int(index) for index in distances.argmin(axis=1)]


def _expected_frame_indices(timestamps_ns: np.ndarray, span: Span) -> list[int]:
    start = int(np.searchsorted(timestamps_ns, span.start_ns, side="left"))
    end = int(np.searchsorted(timestamps_ns, span.end_ns, side="left"))
    return list(range(start, end))


def _leading_picture_times_ns(fixture: SourceFixture) -> set[int]:
    """Return timeline times of frames decoded after a keyframe but shown before it: open-GOP leading pictures."""
    leading: set[int] = set()
    with av.open(str(fixture.path)) as container:
        stream = container.streams.video[0]
        keyframe_pts: int | None = None
        for packet in container.demux(stream):
            if packet.pts is None:
                continue
            if packet.is_keyframe:
                keyframe_pts = packet.pts
            elif keyframe_pts is not None and packet.pts < keyframe_pts:
                leading.add(round(packet.pts * packet.time_base * 1_000_000_000) - fixture.probed.timeline.start_ns)
    return leading


def _starts_strictly_between_frames(timestamps_ns: np.ndarray, span: Span) -> bool:
    if len(timestamps_ns) < 2 or span.start_ns <= 0:
        return False
    index = int(np.searchsorted(timestamps_ns, span.start_ns, side="left"))
    if index <= 0 or index >= len(timestamps_ns):
        return False
    return bool(timestamps_ns[index - 1] < span.start_ns < timestamps_ns[index])


def _plan_stride_spans(fixture: SourceFixture) -> tuple[Span, ...]:
    stride_ns = seconds_to_nanoseconds(fixture.stride_s)
    return fixed_stride_spans(
        fixture.duration_ns,
        duration_ns=stride_ns,
        stride_ns=stride_ns,
        min_duration_ns=seconds_to_nanoseconds(_MIN_SPAN_S),
    )


def _plan_scene_spans(fixture: SourceFixture) -> tuple[Span, ...]:
    transitions = np.zeros(len(fixture.timestamps_ns), dtype=np.bool_)
    transitions[list(_TRANSITION_FRAMES)] = True
    return transnetv2.scene_spans(
        transitions,
        fixture.timestamps_ns,
        duration_ns=fixture.duration_ns,
        source_frame_rate=fixture.source_frame_rate,
        split=TransNetV2Config(min_duration_s=_MIN_SPAN_S, max_duration_s=fixture.stride_s),
    )


_PLANNERS: dict[str, Callable[[SourceFixture], tuple[Span, ...]]] = {
    "fixed_stride": _plan_stride_spans,
    "scene": _plan_scene_spans,
}


def _transcode_all(
    fixture: SourceFixture,
    spans: tuple[Span, ...],
    settings: SourceTranscodeSettings,
    directory: Path,
    *,
    timeline: SpanTimeline | None = None,
) -> dict[Path, list[int]]:
    """Transcode every span in one batched FFmpeg call and return each clip's frame indices in span order."""
    outputs = [(span, directory / f"{fixture.name}_{index}.mp4") for index, span in enumerate(spans)]
    ffmpeg.transcode_spans_to_paths(fixture.path, outputs, settings, timeline=timeline or fixture.probed.timeline)
    return {clip: _decoded_frame_ids(clip, num_frames=fixture.num_frames) for _, clip in outputs}


def _make_fixture(
    name: str,
    path: Path,
    *,
    source_frame_rate: Fraction,
    stride_s: float = _BETWEEN_FRAME_STRIDE_S,
    num_frames: int = _NUM_FRAMES,
) -> SourceFixture:
    decoded = transnetv2.decode_source_frames(path, threads=1, collector=None)
    fixture = SourceFixture(
        name=name,
        path=path,
        num_frames=num_frames,
        timestamps_ns=decoded.pts_ns,
        probed=probe_video(path),
        duration_ns=ffmpeg.probe_video_path(path).duration_ns,
        source_frame_rate=float(source_frame_rate),
        stride_s=stride_s,
    )
    # The colour decoder must name every source frame before it can judge a clip.
    assert _decoded_frame_ids(path, num_frames=num_frames) == list(range(num_frames))
    return fixture


@pytest.fixture(scope="module")
def fixture_matrix(tmp_path_factory: pytest.TempPathFactory) -> dict[str, SourceFixture]:
    """Build every integration source once per module."""
    ffmpeg.assert_video_encoder_available("libopenh264")
    root = tmp_path_factory.mktemp("frame_identity_sources")
    fixtures: dict[str, SourceFixture] = {}
    fps30 = Fraction(30, 1)

    together = root / "aligned_30.mp4"
    _build_indexed_mp4(together, num_frames=_NUM_FRAMES, fps=fps30)
    fixtures["aligned_30_audio"] = _make_fixture("aligned_30_audio", together, source_frame_rate=fps30)

    gap = root / "gap_500ms.mp4"
    _build_indexed_mp4(gap, num_frames=_NUM_FRAMES, fps=fps30, video_delay_s=0.5)
    fixtures["gap_500ms"] = _make_fixture("gap_500ms", gap, source_frame_rate=fps30)
    assert fixtures["gap_500ms"].probed.timeline.start_ns > 0

    # Audio delayed with the video moves the container start time off 0, the only case where
    # -seek_timestamp changes the seek; every other fixture has an audio stream starting at 0.
    delayed = root / "delayed_streams_500ms.mp4"
    _build_indexed_mp4(delayed, num_frames=_NUM_FRAMES, fps=fps30, video_delay_s=0.5, audio_delay_s=0.5)
    fixtures["delayed_streams_500ms"] = _make_fixture("delayed_streams_500ms", delayed, source_frame_rate=fps30)
    assert float(_ffprobe_entry(delayed, "format=start_time")) > 0

    fps25 = Fraction(25, 1)
    native25 = root / "native_25.mp4"
    _build_indexed_mp4(native25, num_frames=_NUM_FRAMES, fps=fps25)
    fixtures["native_25"] = _make_fixture("native_25", native25, source_frame_rate=fps25)

    # A tick of one frame period: FFmpeg's nearest-tick rounding can move a between-frame bound one frame early.
    coarse = root / "coarse_tb_25.mp4"
    _build_indexed_mp4(coarse, num_frames=_NUM_FRAMES, fps=fps25, extra_video_args=["-video_track_timescale", "25"])
    fixtures["coarse_tb_25"] = _make_fixture("coarse_tb_25", coarse, source_frame_rate=fps25)
    assert fixtures["coarse_tb_25"].probed.timeline.time_base == Fraction(1, 25)

    ntsc_fps = Fraction(30000, 1001)
    ntsc = root / "ntsc_30000_1001.mp4"
    _build_indexed_mp4(ntsc, num_frames=_NUM_FRAMES, fps=ntsc_fps)
    fixtures["ntsc_30000_1001"] = _make_fixture("ntsc_30000_1001", ntsc, source_frame_rate=ntsc_fps, stride_s=1.0)

    # Closed GOPs keep decode-order reordering under test with no leading pictures; the open-GOP
    # fixtures below put span starts among them.
    bframe = root / "mpeg4_bframes_cgop.mp4"
    _build_indexed_mp4(
        bframe,
        num_frames=_NUM_FRAMES,
        fps=fps30,
        encoder="mpeg4",
        extra_video_args=["-bf", "2", "-flags", "+cgop", "-sc_threshold", "1000000000"],
    )
    fixtures["mpeg4_bframes_cgop"] = _make_fixture("mpeg4_bframes_cgop", bframe, source_frame_rate=fps30)
    assert int(_ffprobe_entry(bframe, "stream=has_b_frames")) > 0

    # Open GOPs: B-frames after each keyframe in decode order are shown before it and reference the
    # previous GOP, so a seek that lands on that keyframe cannot decode them. The built-in mpeg4
    # encoder makes them on every platform; a 1/30 track timescale adds one-frame-period ticks.
    open_gop_args = ["-bf", "2", "-sc_threshold", "1000000000"]
    open_gop = root / "mpeg4_bframes_open_gop.mp4"
    _build_indexed_mp4(open_gop, num_frames=_NUM_FRAMES, fps=fps30, encoder="mpeg4", extra_video_args=open_gop_args)
    fixtures["mpeg4_bframes_open_gop"] = _make_fixture("mpeg4_bframes_open_gop", open_gop, source_frame_rate=fps30)
    open_gop_tb30 = root / "mpeg4_open_gop_tb30.mp4"
    _build_indexed_mp4(
        open_gop_tb30,
        num_frames=_NUM_FRAMES,
        fps=fps30,
        encoder="mpeg4",
        extra_video_args=[*open_gop_args, "-video_track_timescale", "30"],
    )
    fixtures["mpeg4_open_gop_tb30"] = _make_fixture("mpeg4_open_gop_tb30", open_gop_tb30, source_frame_rate=fps30)
    assert fixtures["mpeg4_open_gop_tb30"].probed.timeline.time_base == Fraction(1, 30)

    ts_raw = root / "ts_gap.ts"
    _build_indexed_mp4(
        ts_raw,
        num_frames=_NUM_FRAMES,
        fps=fps30,
        video_delay_s=0.021,
        mux_format="mpegts",
    )
    ts_mp4 = root / "ts_gap.mp4"
    _ts_to_mp4(ts_raw, ts_mp4)
    fixtures["mpegts_gap_21ms"] = _make_fixture("mpegts_gap_21ms", ts_mp4, source_frame_rate=fps30)
    assert fixtures["mpegts_gap_21ms"].probed.timeline.start_ns != 0

    return fixtures


@pytest.fixture(scope="module")
def long_fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, SourceFixture]:
    """Build one long source per non-integer rate once per module."""
    root = tmp_path_factory.mktemp("frame_identity_long_sources")
    fixtures: dict[str, SourceFixture] = {}
    for name, fps in _LONG_RATES.items():
        path = root / f"{name}.mp4"
        _build_indexed_mp4(path, num_frames=_LONG_NUM_FRAMES, fps=fps)
        fixtures[name] = _make_fixture(
            name, path, source_frame_rate=fps, stride_s=_LONG_STRIDE_S, num_frames=_LONG_NUM_FRAMES
        )
    return fixtures


def _sub_microsecond_source(directory: Path, first_pts: int) -> SourceFixture:
    """Build a 25 fps source on 100 ns ticks whose first keyframe is shown at tick ``first_pts`` (negative)."""
    fps = Fraction(25, 1)
    source = directory / f"first_pts_minus_{-first_pts}.mp4"
    _build_indexed_mp4(
        source,
        num_frames=_NUM_FRAMES,
        fps=fps,
        with_audio=False,
        encoder="mpeg4",
        extra_video_args=["-bf", "2", "-video_track_timescale", "10000000", "-use_editlist", "0"],
    )
    _present_first_sample_at(source, first_pts)
    fixture = _make_fixture(source.stem, source, source_frame_rate=fps)
    timeline = fixture.probed.timeline
    assert timeline.time_base == Fraction(1, 10_000_000), "fixture: a tick must be 100 ns"
    assert timeline.start_ns < 0, "fixture: the first frame must be shown before time 0"
    assert timeline.start_ns % 1_000, "fixture: the clip zero must not be a whole microsecond"
    assert round_pts_to_ns(timeline.keyframe_ticks[0], timeline.time_base) == timeline.start_ns, (
        "fixture: a keyframe must sit at the clip zero"
    )
    return fixture


@pytest.fixture(scope="module")
def sub_microsecond_sources(tmp_path_factory: pytest.TempPathFactory) -> dict[int, SourceFixture]:
    """Build the 100 ns-tick sources whose first frame is shown 100 ns and 300 ns before 0, keyed by its PTS."""
    root = tmp_path_factory.mktemp("sub_microsecond_sources")
    return {first_pts: _sub_microsecond_source(root, first_pts) for first_pts in (-1, -3)}


@pytest.fixture(scope="module")
def sub_nanosecond_source(tmp_path_factory: pytest.TempPathFactory) -> SourceFixture:
    """Build a 25 fps source on 0.5 ns ticks whose first keyframe, like every frame, is shown one tick early."""
    fps = Fraction(25, 1)
    source = tmp_path_factory.mktemp("sub_nanosecond_source") / "half_nanosecond_ticks.mp4"
    _build_indexed_mp4(
        source,
        num_frames=_NUM_FRAMES,
        fps=fps,
        with_audio=False,
        encoder="mpeg4",
        extra_video_args=["-bf", "2", "-video_track_timescale", "2000000000", "-use_editlist", "0"],
    )
    _present_first_sample_at(source, -1)
    fixture = _make_fixture(source.stem, source, source_frame_rate=fps)
    assert fixture.probed.timeline.time_base == Fraction(1, 2_000_000_000), "fixture: a tick must be 0.5 ns"
    assert fixture.probed.timeline.start_ns == 0, "fixture: the first frame, 0.5 ns before 0, must round to 0 ns"
    frame_times = _frame_times(source)
    half_ns = Fraction(1, 2_000_000_000)
    assert frame_times[0] == -half_ns, "fixture: the first frame must be shown 0.5 ns before 0"
    assert frame_times[12] == Fraction(12, 25) - half_ns, "fixture: frame 12 must be shown 0.5 ns before 0.48 s"
    return fixture


def test_timeline_carries_measured_rate_and_canonical_codec(
    fixture_matrix: dict[str, SourceFixture],
) -> None:
    """The probe returns the packet index's measured video rate and canonical codec name."""
    probed = fixture_matrix["aligned_30_audio"].probed
    assert probed.video_bit_rate is not None
    assert probed.video_bit_rate > 0
    assert probed.video_codec == "h264"


def test_timeline_indexes_sidx_fragments_beyond_hybrid_moov(tmp_path: Path) -> None:
    """Index every decoded frame when a hybrid MP4's moov covers only its first GOP."""
    source = tmp_path / "hybrid_global_sidx.mp4"
    # Put the sidx-addressed fragment beyond AUTO's bounded composition probe. Passing that
    # probe does not prove header completeness; full demux must index the later frames too.
    _build_indexed_mp4(
        source,
        num_frames=330,
        fps=Fraction(30, 1),
        with_audio=False,
        extra_video_args=[
            "-vf",
            "drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill",
            "-bf",
            "0",
            "-g",
            "310",
            "-movflags",
            "+frag_keyframe+global_sidx+default_base_moof",
        ],
    )
    data = bytearray(source.read_bytes())
    (stsz,) = _mp4_box_offsets(data, b"stsz")
    # The sample count follows the box header, version and flags, and default sample size.
    (moov_samples,) = struct.unpack_from(">I", data, stsz + 16)
    assert moov_samples == 310, "fixture: the moov sample table must end at the first GOP"
    with av.open(str(source)) as container:
        decoded_pts = tuple(frame.pts for frame in container.decode(video=0))
    assert len(decoded_pts) == 330, "fixture: the fragment must decode the frames the moov omits"
    assert probe_video(source).timeline.display_pts_stream == decoded_pts


def _transcode_and_check_planned_frames(
    fixture: SourceFixture,
    planner: str,
    tmp_path: Path,
    *,
    integer_frame_rate: bool,
) -> tuple[SourceTranscodeSettings, tuple[Path, ...]]:
    spans = _PLANNERS[planner](fixture)
    assert spans
    config = TranscodeConfig(integer_frame_rate=integer_frame_rate)
    settings = config.resolve_for_source(
        source_frame_rate=fixture.source_frame_rate,
        source_video_codec=fixture.probed.video_codec,
        source_video_bit_rate=fixture.probed.video_bit_rate,
    )
    clips = _transcode_all(fixture, spans, settings, tmp_path)
    expected = [_expected_frame_indices(fixture.timestamps_ns, span) for span in spans]
    assert list(clips.values()) == expected
    return settings, tuple(clips)


@pytest.mark.parametrize("planner", list(_PLANNERS))
@pytest.mark.parametrize("fixture_name", _FIXTURE_NAMES)
def test_every_span_keeps_planned_frames_native_rate(
    fixture_name: str, planner: str, fixture_matrix: dict[str, SourceFixture], tmp_path: Path
) -> None:
    """Each planned span transcodes to the same frame indices video-cut named."""
    _transcode_and_check_planned_frames(fixture_matrix[fixture_name], planner, tmp_path, integer_frame_rate=False)


@pytest.mark.parametrize("planner", list(_PLANNERS))
@pytest.mark.parametrize("fixture_name", _FIXTURE_NAMES)
def test_every_span_keeps_planned_frames_integer_rate(
    fixture_name: str, planner: str, fixture_matrix: dict[str, SourceFixture], tmp_path: Path
) -> None:
    """Keep the planned frames and write every clip at the resolved integer rate."""
    settings, clips = _transcode_and_check_planned_frames(
        fixture_matrix[fixture_name], planner, tmp_path, integer_frame_rate=True
    )
    assert settings.frame_rate is not None
    for clip in clips:
        assert ffmpeg.probe_video_path(clip).frame_rate == float(settings.frame_rate)


@pytest.mark.parametrize("fixture_name", list(_LONG_RATES))
def test_long_integer_rate_spans_keep_planned_frames(
    fixture_name: str,
    long_fixtures: dict[str, SourceFixture],
    tmp_path: Path,
) -> None:
    """An integer-rate clip keeps each planned frame once however many frames its span holds."""
    fixture = long_fixtures[fixture_name]
    spans = _plan_stride_spans(fixture)
    expected = [_expected_frame_indices(fixture.timestamps_ns, span) for span in spans]
    assert max(len(frames) for frames in expected) > 256, "fixture: a span must outrun one colour cycle"
    settings = TranscodeConfig(integer_frame_rate=True).resolve_for_source(
        source_frame_rate=fixture.source_frame_rate,
        source_video_codec=fixture.probed.video_codec,
        source_video_bit_rate=fixture.probed.video_bit_rate,
    )
    assert list(_transcode_all(fixture, spans, settings, tmp_path).values()) == expected


@pytest.mark.parametrize("fixture_name", _FIXTURE_NAMES)
def test_stride_spans_tile_the_source(fixture_name: str, fixture_matrix: dict[str, SourceFixture]) -> None:
    """With duration equal to stride, each span ends where the next starts, so every frame has one clip.

    Only frames in a final remainder shorter than the minimum span get none.
    """
    fixture = fixture_matrix[fixture_name]
    spans = _plan_stride_spans(fixture)
    assert spans[0].start_ns == 0
    assert all(left.end_ns == right.start_ns for left, right in pairwise(spans))
    assert 0 <= fixture.duration_ns - spans[-1].end_ns < seconds_to_nanoseconds(_MIN_SPAN_S)


@pytest.mark.parametrize("fixture_name", _FIXTURE_NAMES)
def test_planned_spans_include_between_frame_start(
    fixture_name: str,
    fixture_matrix: dict[str, SourceFixture],
) -> None:
    """Stride planning must include at least one span that starts between two source frames."""
    fixture = fixture_matrix[fixture_name]
    assert any(_starts_strictly_between_frames(fixture.timestamps_ns, span) for span in _plan_stride_spans(fixture))


@pytest.mark.parametrize("planner", list(_PLANNERS))
@pytest.mark.parametrize("fixture_name", _OPEN_GOP_FIXTURES)
def test_open_gop_spans_start_on_leading_picture(
    fixture_name: str,
    planner: str,
    fixture_matrix: dict[str, SourceFixture],
) -> None:
    """Each planner must start a span on an open-GOP leading picture, which a seek landing on its keyframe loses."""
    fixture = fixture_matrix[fixture_name]
    leading = _leading_picture_times_ns(fixture)
    first_frames = (_expected_frame_indices(fixture.timestamps_ns, span) for span in _PLANNERS[planner](fixture))
    assert any(frames and int(fixture.timestamps_ns[frames[0]]) in leading for frames in first_frames)


def test_scene_starts_include_rounded_up_frame_time(fixture_matrix: dict[str, SourceFixture]) -> None:
    """A scene must start on a frame whose nanosecond time lies after its tick, as rounding up places it."""
    fixture = fixture_matrix["ntsc_30000_1001"]
    frame_times = {int(time_ns) for time_ns in fixture.timestamps_ns}
    tick_ns = fixture.probed.timeline.time_base * 1_000_000_000
    ticks = [
        Fraction(fixture.probed.timeline.start_ns + span.start_ns) / tick_ns
        for span in _plan_scene_spans(fixture)
        if span.start_ns in frame_times
    ]
    assert any(math.floor(tick) < tick < math.floor(tick) + Fraction(1, 2) for tick in ticks)


def test_integer_rate_frames_sit_on_output_grid(
    fixture_matrix: dict[str, SourceFixture],
    tmp_path: Path,
) -> None:
    """An integer-rate clip shows frame k at exactly k/R, from 0 even when its span starts between frames."""
    fixture = fixture_matrix["ntsc_30000_1001"]
    span = _plan_stride_spans(fixture)[1]
    assert _starts_strictly_between_frames(fixture.timestamps_ns, span), "fixture: the span must start between frames"
    settings = TranscodeConfig(integer_frame_rate=True).resolve_for_source(
        source_frame_rate=fixture.source_frame_rate,
        source_video_codec=fixture.probed.video_codec,
        source_video_bit_rate=fixture.probed.video_bit_rate,
    )
    assert settings.frame_rate == 30
    clip = tmp_path / "grid.mp4"
    ffmpeg.transcode_spans_to_paths(fixture.path, ((span, clip),), settings, timeline=fixture.probed.timeline)

    with av.open(str(clip)) as container:
        frame_times = [frame.pts * frame.time_base for frame in container.decode(video=0)]
    frame_count = len(_expected_frame_indices(fixture.timestamps_ns, span))
    assert frame_times == [Fraction(index, 30) for index in range(frame_count)]


def test_integer_rate_keeps_frames_across_a_resolution_change(tmp_path: Path) -> None:
    """Keep both the grid and the image when an H.264 sequence changes width mid-clip."""
    for width in (64, 96):
        _build_indexed_mp4(
            tmp_path / f"{width}.mp4",
            num_frames=8,
            fps=Fraction(25),
            with_audio=False,
            extra_video_args=["-vf", f"scale={width}:64,drawbox=x=iw/2:w=iw/2:h=ih:color=white:t=fill"],
        )
    source = tmp_path / "resize.mp4"
    manifest = tmp_path / "inputs.ffconcat"
    manifest.write_text("file 64.mp4\nfile 96.mp4\n")
    subprocess.run(  # noqa: S603
        [_require("ffmpeg"), "-v", "error", "-f", "concat", "-i", str(manifest), "-c", "copy", str(source)],
        check=True,
    )
    probed = probe_video(source)
    settings = TranscodeConfig(integer_frame_rate=True).resolve_for_source(
        source_frame_rate=25, source_video_codec=probed.video_codec, source_video_bit_rate=probed.video_bit_rate
    )
    clip = tmp_path / "clip.mp4"
    ffmpeg.transcode_spans_to_paths(
        source, ((Span(start_ns=0, end_ns=640_000_000), clip),), settings, timeline=probed.timeline
    )
    with av.open(str(source)) as original, av.open(str(clip)) as result:
        source_frames = list(original.decode(video=0))
        assert [frame.width for frame in source_frames] == [64] * 8 + [96] * 8
        for index, (before, after) in enumerate(zip(source_frames, result.decode(video=0), strict=True)):
            assert after.pts * after.time_base == Fraction(index, 25)
            assert (after.width, after.height) == (64, 64)
            expected = before.reformat(width=64, height=64, format="gray").to_ndarray()
            # Compare the whole image: an encoder reading a wider buffer as 64 pixels crops the white half.
            assert np.abs(after.to_ndarray(format="gray").astype(float) - expected).mean() < 5


@pytest.mark.parametrize("encoder", ["libopenh264", "libx264"])
def test_integer_rate_gives_the_last_vfr_sample_a_full_period(tmp_path: Path, encoder: str) -> None:
    """Retimed samples last 1/R even for a single-frame clip or an encoder that reorders frames.

    The libx264 case runs only when the ``ffmpeg`` on PATH is a GPL build; the project's LGPL FFmpeg skips it.
    """
    try:
        ffmpeg.assert_video_encoder_available(encoder)
    except RuntimeError as exc:
        pytest.skip(str(exc))
    source = tmp_path / "bursts.mp4"
    subprocess.run(  # noqa: S603
        [
            _require("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=120",
            "-frames:v", "60", "-vf", r"setpts=N+180*gte(N\,30)", "-fps_mode:v", "passthrough",
            "-enc_time_base:v", "filter", "-c:v", encoder, str(source),
        ],
        check=True,
    )  # fmt: skip
    probed = probe_video(source)
    settings = TranscodeConfig(integer_frame_rate=True, video_encoder=encoder).resolve_for_source(
        source_frame_rate=ffmpeg.probe_video_path(source).frame_rate,
        source_video_codec=probed.video_codec,
        source_video_bit_rate=probed.video_bit_rate,
    )
    assert settings.frame_rate == 30
    outputs = [(Span(start_ns=0, end_ns=end), tmp_path / f"{end}.mp4") for end in (8_000_000, 2_000_000_000)]
    ffmpeg.transcode_spans_to_paths(source, outputs, settings, timeline=probed.timeline)
    for (_, clip), count in zip(outputs, (1, 60), strict=True):
        with av.open(str(clip)) as result:
            stream = result.streams.video[0]
            assert stream.duration * stream.time_base == Fraction(count, 30)
            assert stream.average_rate == 30
            frames = list(result.decode(stream))
            assert [frame.pts * frame.time_base for frame in frames] == [Fraction(k, 30) for k in range(count)]
            if encoder == "libx264" and count > 1:
                assert any(frame.pict_type == av.video.frame.PictureType.B for frame in frames)


def test_integer_rate_movie_edits_keep_the_full_reordered_video_duration(tmp_path: Path) -> None:
    """A non-origin NTSC cut retimed to 30 fps must still present the final sample's full period.

    Needs libx264, so it runs only when the ``ffmpeg`` on PATH is a GPL build; the project's LGPL FFmpeg skips it.
    """
    try:
        ffmpeg.assert_video_encoder_available("libx264")
    except RuntimeError as exc:
        pytest.skip(str(exc))
    source = tmp_path / "ntsc.mp4"
    subprocess.run(  # noqa: S603
        [
            _require("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30000/1001:duration=2",
            "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=2", "-c:v", "libx264", "-threads", "1",
            "-c:a", "aac", str(source),
        ],
        check=True,
    )  # fmt: skip
    probed = probe_video(source)
    settings = TranscodeConfig(integer_frame_rate=True, video_encoder="libx264").resolve_for_source(
        source_frame_rate=ffmpeg.probe_video_path(source).frame_rate,
        source_video_codec=probed.video_codec,
        source_video_bit_rate=probed.video_bit_rate,
    )
    outputs = [
        (Span(start_ns=start, end_ns=end), tmp_path / f"{end}.mp4")
        for start, end in ((0, 667_000_000), (266_933_333, 934_266_667))
    ]
    ffmpeg.transcode_spans_to_paths(source, outputs, settings, timeline=probed.timeline)
    for _, clip in outputs:
        with av.open(str(clip)) as result:
            frames = list(result.decode(video=0))
            assert any(frame.pict_type == av.video.frame.PictureType.B for frame in frames)
            assert [frame.pts * frame.time_base for frame in frames] == [Fraction(k, 30) for k in range(20)]
        ticks = int(_ffprobe_entry(clip, "stream=duration_ts"))
        assert ticks * Fraction(_ffprobe_entry(clip, "stream=time_base")) == Fraction(20, 30)
        assert ffmpeg.probe_video_path(clip).duration_ns == 666_667_000  # FFprobe reports decimal microseconds.


def test_native_rate_keeps_variable_frame_times(tmp_path: Path) -> None:
    """A native-rate clip keeps each variable-rate frame once at its source time, even frames 7 ms apart."""
    source = tmp_path / "vfr.mp4"
    _build_indexed_mp4(
        source,
        num_frames=_VFR_NUM_FRAMES,
        fps=Fraction(30, 1),
        with_audio=False,
        extra_video_args=[
            "-vf",
            f"settb=1/90000,setpts={_VFR_TICKS}",
            "-fps_mode:v",
            "passthrough",
            "-enc_time_base:v",
            "filter",
        ],
    )
    assert _ffprobe_entry(source, "stream=r_frame_rate") == "30/1", "fixture: FFmpeg must guess 30 fps"
    fixture = _make_fixture("vfr", source, source_frame_rate=Fraction(30, 1), num_frames=_VFR_NUM_FRAMES)
    span = _plan_stride_spans(fixture)[0]
    expected = _expected_frame_indices(fixture.timestamps_ns, span)
    assert set(range(20, 30)) <= set(expected), "fixture: the span must hold every frame 7 ms apart"
    settings = TranscodeConfig().resolve_for_source(
        source_frame_rate=fixture.source_frame_rate,
        source_video_codec=fixture.probed.video_codec,
        source_video_bit_rate=fixture.probed.video_bit_rate,
    )
    assert settings.frame_rate is None
    clip = tmp_path / "vfr_clip.mp4"
    ffmpeg.transcode_spans_to_paths(fixture.path, ((span, clip),), settings, timeline=fixture.probed.timeline)

    assert _decoded_frame_ids(clip, num_frames=fixture.num_frames) == expected
    source_times = _frame_times(source)
    # The span starts on its first frame, so the clip's MP4 edit list adds no offset to round.
    assert _frame_times(clip) == [source_times[index] - source_times[expected[0]] for index in expected]


def test_wrong_timeline_zero_breaks_gap_fixture(
    fixture_matrix: dict[str, SourceFixture],
    tmp_path: Path,
) -> None:
    """Seeking from container zero instead of the first video frame misaligns span clips."""
    fixture = fixture_matrix["gap_500ms"]
    span = _plan_stride_spans(fixture)[0]
    expected = [_expected_frame_indices(fixture.timestamps_ns, span)]
    settings = TranscodeConfig().resolve_for_source(
        source_frame_rate=30.0,
        source_video_codec=fixture.probed.video_codec,
        source_video_bit_rate=fixture.probed.video_bit_rate,
    )
    container_zero = attrs.evolve(fixture.probed.timeline, start_ns=0)
    broken = _transcode_all(fixture, (span,), settings, tmp_path / "broken", timeline=container_zero)
    assert list(broken.values()) != expected
    assert list(_transcode_all(fixture, (span,), settings, tmp_path / "fixed").values()) == expected


def test_negative_sub_microsecond_clip_zero_keeps_first_frame(
    sub_microsecond_sources: dict[int, SourceFixture],
    tmp_path: Path,
) -> None:
    """A source whose first keyframe is shown 100 ns before time 0 keeps that frame in its first clip.

    FFmpeg truncates a parsed time toward zero, so ``-ss -0.0000001`` seeks to 0 and, unless the seek is
    floored to a whole microsecond, the shift leaves the first frame below time 0, where accurate seek drops it.
    """
    fixture = sub_microsecond_sources[-1]
    spans = _plan_stride_spans(fixture)
    assert spans[0].start_ns == 0, "fixture: the first span must start at the clip zero"
    settings = TranscodeConfig().resolve_for_source(
        source_frame_rate=fixture.source_frame_rate,
        source_video_codec=fixture.probed.video_codec,
        source_video_bit_rate=fixture.probed.video_bit_rate,
    )
    clips = _transcode_all(fixture, spans, settings, tmp_path)
    assert list(clips.values()) == [_expected_frame_indices(fixture.timestamps_ns, span) for span in spans]


@pytest.mark.parametrize("rate_mode", ["native", "cfr"])
def test_sub_microsecond_ticks_keep_frame_one_tick_before_span_end(
    rate_mode: str,
    sub_microsecond_sources: dict[int, SourceFixture],
    tmp_path: Path,
) -> None:
    """A span ending one 100 ns tick after a frame keeps that frame, and a span ending on it drops it.

    FFmpeg shifts the span start floored to a whole microsecond to time 0, so on this source every frame sits
    900 ns later on the shifted timeline than its offset from the span start.
    """
    fixture = sub_microsecond_sources[-1]
    # Frame 24 is shown 0.96 s after the clip zero.
    frame_ns = int(fixture.timestamps_ns[24])
    spans = (Span(start_ns=0, end_ns=frame_ns + 100), Span(start_ns=0, end_ns=frame_ns))
    expected = [_expected_frame_indices(fixture.timestamps_ns, span) for span in spans]
    assert expected == [list(range(25)), list(range(24))], "fixture: only the first span may hold frame 24"
    settings = TranscodeConfig(integer_frame_rate=rate_mode == "cfr").resolve_for_source(
        source_frame_rate=fixture.source_frame_rate,
        source_video_codec=fixture.probed.video_codec,
        source_video_bit_rate=fixture.probed.video_bit_rate,
    )
    assert list(_transcode_all(fixture, spans, settings, tmp_path).values()) == expected


@pytest.mark.parametrize("rate_mode", ["native", "cfr"])
def test_sub_microsecond_ticks_drop_frame_one_tick_before_span_start(
    rate_mode: str,
    sub_microsecond_sources: dict[int, SourceFixture],
    tmp_path: Path,
) -> None:
    """A span starting one 100 ns tick after a frame drops that frame.

    FFmpeg shifts the span start floored to a whole microsecond to time 0. On a source whose clip zero is
    300 ns before 0 that floor precedes the frame, so the frame lands at or after 0 on the shifted timeline.
    """
    fixture = sub_microsecond_sources[-3]
    timestamps_ns = fixture.timestamps_ns
    # Starts one tick after frame 24 and ends midway between frames 48 and 49.
    span = Span(start_ns=int(timestamps_ns[24]) + 100, end_ns=int(timestamps_ns[48] + timestamps_ns[49]) // 2)
    expected = _expected_frame_indices(timestamps_ns, span)
    assert expected == list(range(25, 49)), "fixture: the span must hold frames 25 to 48"
    span_start_ns = fixture.probed.timeline.start_ns + span.start_ns
    frame_ns = fixture.probed.timeline.start_ns + int(timestamps_ns[24])
    assert span_start_ns // 1_000 * 1_000 <= frame_ns, "fixture: frame 24 must follow the floored span start"
    settings = TranscodeConfig(integer_frame_rate=rate_mode == "cfr").resolve_for_source(
        source_frame_rate=fixture.source_frame_rate,
        source_video_codec=fixture.probed.video_codec,
        source_video_bit_rate=fixture.probed.video_bit_rate,
    )
    assert list(_transcode_all(fixture, (span,), settings, tmp_path).values()) == [expected]


def test_sub_nanosecond_ticks_keep_frame_whose_time_rounds_up_to_span_start(
    sub_nanosecond_source: SourceFixture,
    tmp_path: Path,
) -> None:
    """A span keeps its first frame when that frame's tick is half a nanosecond before the span start.

    The frame's time rounds up to the span start, a whole microsecond, so an input shift taken from that time
    instead of from the frame's tick would leave the frame one tick before 0, where accurate seek drops it.
    """
    fixture = sub_nanosecond_source
    timestamps_ns = fixture.timestamps_ns
    spans = (
        Span(start_ns=0, end_ns=int(timestamps_ns[12])),
        Span(start_ns=int(timestamps_ns[12]), end_ns=int(timestamps_ns[24])),
    )
    expected = [_expected_frame_indices(timestamps_ns, span) for span in spans]
    assert expected == [list(range(12)), list(range(12, 24))], "fixture: each span must start on a frame"
    settings = TranscodeConfig().resolve_for_source(
        source_frame_rate=fixture.source_frame_rate,
        source_video_codec=fixture.probed.video_codec,
        source_video_bit_rate=fixture.probed.video_bit_rate,
    )
    assert list(_transcode_all(fixture, spans, settings, tmp_path).values()) == expected


def test_copied_audio_presented_within_span(
    fixture_matrix: dict[str, SourceFixture],
    tmp_path: Path,
) -> None:
    """Copied audio of a mid-source clip is presented from 0 and ends within one AAC frame of the span end."""
    fixture = fixture_matrix["aligned_30_audio"]
    span = _plan_stride_spans(fixture)[1]
    start_tick = fixture.probed.timeline.first_tick(span.start_ns)
    assert fixture.probed.timeline.keyframe_at_or_before(start_tick) < start_tick, (
        "the seek keyframe must precede the span"
    )
    settings = TranscodeConfig().resolve_for_source(
        source_frame_rate=fixture.source_frame_rate,
        source_video_codec=fixture.probed.video_codec,
        source_video_bit_rate=fixture.probed.video_bit_rate,
    )
    assert settings.audio_mode == "copy"
    clip = tmp_path / "audio_bound.mp4"
    ffmpeg.transcode_spans_to_paths(fixture.path, ((span, clip),), settings, timeline=fixture.probed.timeline)

    def audio_entries(entries: str) -> dict[str, list[dict[str, str | int]]]:
        payload = subprocess.run(  # noqa: S603
            [
                _require("ffprobe"),
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                entries,
                "-of",
                "json",
                str(clip),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
        return json.loads(payload)

    stored = audio_entries("stream=sample_rate:packet=pts_time")
    # Audio is demuxed from the keyframe, so the clip stores packets before 0; only the edit list hides them.
    assert float(stored["packets"][0]["pts_time"]) < 0, "the clip must store audio from before the span"
    sample_rate = int(stored["streams"][0]["sample_rate"])
    # Copy keeps whole AAC frames of 1024 samples, so the last one may run past the span end.
    aac_frame_s = 1024 / sample_rate
    # Decoding applies the MP4 edit list, so these frames are the presented audio.
    presented = audio_entries("frame=pts_time,nb_samples")["frames"]
    first_s = float(presented[0]["pts_time"])
    end_s = max(float(frame["pts_time"]) + int(frame["nb_samples"]) / sample_rate for frame in presented)
    assert abs(first_s) < 1 / sample_rate
    assert abs(end_s - span.duration_ns / 1_000_000_000) < aac_frame_s
