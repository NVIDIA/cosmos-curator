# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests that cloud transcoding uses FFmpeg's range-capable input path."""

import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_curator.next.media import ffmpeg
from cosmos_curator.next.media.spans import Span, SpanTimeline
from cosmos_curator.next.recipes.video_transcode.config import SourceTranscodeSettings, TranscodeConfig


def _default_settings() -> SourceTranscodeSettings:
    return TranscodeConfig().resolve_for_source(
        source_frame_rate=30.0,
        source_video_codec="h264",
        source_video_bit_rate=1_000_000,
    )


def _timeline(start_ns: int = 0) -> SpanTimeline:
    keyframe_ticks = tuple(range(0, 30 * 90_000, 90_000))
    return SpanTimeline(start_ns=start_ns, time_base=Fraction(1, 90_000), keyframe_ticks=keyframe_ticks)


def test_integer_rate_output_retimes_onto_filter_time_base(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Integer frame rate renumbers trim's frames on a 1/R grid and encodes in that time base."""
    seen: list[str] = []

    def fake_run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        seen.extend(command)
        Path(command[-1]).write_bytes(b"mp4")
        return SimpleNamespace(stdout=b"", stderr=b"")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)
    settings = TranscodeConfig(integer_frame_rate=True).resolve_for_source(
        source_frame_rate=29.97,
        source_video_codec="h264",
        source_video_bit_rate=4_000_000,
    )
    ffmpeg.transcode_spans_to_paths(
        tmp_path / "source",
        ((Span(start_ns=0, end_ns=1_000_000_000), tmp_path / "clip.mp4"),),
        settings,
        timeline=_timeline(),
    )
    output_args = seen[seen.index("-map") : seen.index(str(tmp_path / "clip.mp4"))]
    assert (
        output_args[output_args.index("-vf") + 1]
        == "trim=start_pts=0:end_pts=90000,scale=eval=init,settb=1/30,setpts=N"
    )
    assert output_args[output_args.index("-fps_mode:v") + 1] == "passthrough"
    assert output_args[output_args.index("-enc_time_base:v") + 1] == "filter"


def test_http_transcode_uses_input_seek_before_signed_url(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Input-side seeking lets FFmpeg issue HTTP ranges instead of staging a whole object."""
    seen: list[str] = []

    def fake_run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        seen.extend(command)
        Path(command[-1]).write_bytes(b"mp4")
        return SimpleNamespace(stdout=b"", stderr=b"")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)
    destination = tmp_path / "clip.mp4"
    source = "https://s3.example/object?X-Amz-Signature=secret"

    ffmpeg.transcode_spans_to_paths(
        source,
        ((Span(start_ns=10_000_000_000, end_ns=20_000_000_000), destination),),
        _default_settings(),
        timeline=_timeline(500_000_000),
    )

    seek_index = seen.index("-ss")
    offset_index = seen.index("-itsoffset")
    duration_index = seen.index("-t")
    input_index = seen.index("-i")
    assert max(seen.index("-seek_timestamp"), seek_index, offset_index, duration_index) < input_index
    # The span starts at 10.5 s; the input seeks to the keyframe before it and shifts the start to 0.
    assert seen[seek_index + 1] == "10"
    assert seen[offset_index + 1] == "-0.5"
    assert seen[seen.index("-i") + 1] == source
    assert seen[seen.index("-seekable") + 1] == "1"
    vf_index = seen.index("-vf")
    assert seen[vf_index + 1] == "trim=start_pts=0:end_pts=900000"
    assert destination.read_bytes() == b"mp4"


def test_batched_transcode_maps_each_seekable_input_to_its_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A batch repeats input-side seeking and maps each input to one MP4."""
    seen: list[str] = []
    destinations = (tmp_path / "first.mp4", tmp_path / "second.mp4")

    def fake_run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        seen.extend(command)
        for destination in destinations:
            destination.write_bytes(b"mp4")
        return SimpleNamespace(stdout=b"", stderr=b"")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)
    source = "https://s3.example/object?X-Amz-Signature=secret"

    ffmpeg.transcode_spans_to_paths(
        source,
        (
            (Span(start_ns=0, end_ns=10_000_000_000), destinations[0]),
            (Span(start_ns=10_000_000_000, end_ns=20_000_000_000), destinations[1]),
        ),
        _default_settings(),
        timeline=_timeline(),
        encoder_threads=2,
    )

    input_positions = [index for index, value in enumerate(seen) if value == "-i"]
    assert len(input_positions) == 2
    # An input option applies to the next -i, so each input's options run from the previous -i (or the
    # command start) to its own; the last group holds the output options, which set encoder -threads.
    option_groups = [
        seen[start:end] for start, end in zip([0, *input_positions], [*input_positions, len(seen)], strict=True)
    ]
    per_input_options = ("-threads", "-seek_timestamp", "-ss", "-t")
    assert [[group.count(option) for option in per_input_options] for group in option_groups] == [
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [2, 0, 0, 0],
    ]
    assert [seen[index + 1] for index in input_positions] == [source, source]
    filter_threads_position = seen.index("-filter_threads")
    assert filter_threads_position < input_positions[0]
    assert seen[filter_threads_position + 1] == "1"
    assert [seen[index + 1] for index, value in enumerate(seen) if value == "-map"] == [
        "0:v:0",
        "0:a:0?",
        "1:v:0",
        "1:a:0?",
    ]
    assert seen.count("+faststart") == 2
    assert [seen[index + 1] for index, value in enumerate(seen) if value == "-threads"] == ["1", "1", "2", "2"]
    vf_values = [seen[index + 1] for index, value in enumerate(seen) if value == "-vf"]
    assert vf_values == ["trim=start_pts=0:end_pts=900000"] * 2
    assert [seen[index + 1] for index, value in enumerate(seen) if value == "-fps_mode:v"] == ["passthrough"] * 2
    assert [seen[index + 1] for index, value in enumerate(seen) if value == "-enc_time_base:v"] == ["filter"] * 2
    assert all(destination.read_bytes() == b"mp4" for destination in destinations)


def test_incomplete_batched_transcode_removes_partial_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A successful exit is still a failure unless every requested MP4 exists."""
    first = tmp_path / "first.mp4"
    second = tmp_path / "second.mp4"

    def fake_run(_command: list[str], **_kwargs: object) -> SimpleNamespace:
        first.write_bytes(b"partial batch")
        return SimpleNamespace(stdout=b"", stderr=b"")

    monkeypatch.setattr(ffmpeg.subprocess, "run", fake_run)

    with pytest.raises(ffmpeg.TranscodeError, match="1 of 2"):
        ffmpeg.transcode_spans_to_paths(
            tmp_path / "source",
            (
                (Span(start_ns=0, end_ns=1_000_000_000), first),
                (Span(start_ns=1_000_000_000, end_ns=2_000_000_000), second),
            ),
            _default_settings(),
            timeline=_timeline(),
        )

    assert not first.exists()
    assert not second.exists()


def test_signed_url_is_redacted_from_ffmpeg_diagnostic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Durable source diagnostics never persist presigned credentials."""
    source = "https://s3.example/object?X-Amz-Signature=secret"

    def fail(command: list[str], **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(1, command, stderr=f"failed to read {source}".encode())

    monkeypatch.setattr(ffmpeg.subprocess, "run", fail)

    with pytest.raises(ffmpeg.TranscodeError) as exc_info:
        ffmpeg.transcode_spans_to_paths(
            source,
            ((Span(start_ns=0, end_ns=1_000_000_000), tmp_path / "clip.mp4"),),
            _default_settings(),
            timeline=_timeline(),
        )

    assert "secret" not in str(exc_info.value)
    assert "<source>" in str(exc_info.value)
