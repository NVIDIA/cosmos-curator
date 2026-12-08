# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distinguish invalid local media from inconclusive FFprobe failures."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmos_curator.next.media import failures, ffmpeg

_LOCAL = Path("/staged/source.mp4")
_SIGNED = "https://private.invalid/source.mp4?signature=secret"
_INVALID_DATA = b'{"error": {"code": -1094995529, "string": "Invalid data found when processing input"}}'


@pytest.mark.parametrize(("nb_frames", "expected"), [(None, None), ("23", 23)])
def test_probe_metadata_preserves_declared_or_missing_frame_count(nb_frames: str | None, expected: int | None) -> None:
    """Parse only an explicitly stated frame count without estimating a missing one."""
    stream = {
        "codec_type": "video",
        "codec_name": "h264",
        "duration": "1.0",
        "width": 64,
        "height": 48,
        "avg_frame_rate": "24/1",
    }
    if nb_frames is not None:
        stream["nb_frames"] = nb_frames

    metadata = ffmpeg._metadata_from_ffprobe({"streams": [stream]})

    assert metadata.frame_count == expected


@pytest.mark.parametrize(
    ("nb_frames", "expected"),
    [
        pytest.param("360", None, id="hybrid-first-fragment"),
        pytest.param("598", None, id="more-than-one-frame-short"),
        pytest.param("599", 599, id="within-one-frame"),
        pytest.param("600", 600, id="matches-duration"),
        pytest.param(None, None, id="missing-count"),
    ],
)
def test_probe_metadata_discards_frame_count_shorter_than_duration(
    nb_frames: str | None,
    expected: int | None,
) -> None:
    """Treat a declared count more than one frame below duration * frame_rate as unknown."""
    stream: dict[str, object] = {
        "codec_type": "video",
        "codec_name": "h264",
        "duration": "20.0",
        "width": 64,
        "height": 48,
        "avg_frame_rate": "30/1",
    }
    if nb_frames is not None:
        stream["nb_frames"] = nb_frames

    metadata = ffmpeg._metadata_from_ffprobe({"streams": [stream]})

    assert metadata.frame_count == expected


@pytest.mark.parametrize(
    ("duration", "nb_frames", "expected"),
    [
        pytest.param("20.02", "598", None, id="more-than-one-frame-short"),
        pytest.param("20.02", "599", 599, id="within-one-frame"),
        pytest.param("20.02", "600", 600, id="matches-duration"),
        pytest.param("128.2281", "3842", 3842, id="float-rounding-boundary"),
    ],
)
def test_probe_metadata_checks_frame_count_with_exact_selected_rate(
    duration: str,
    nb_frames: str,
    expected: int | None,
) -> None:
    """Use exact rational arithmetic with the selected fallback rate at the one-frame boundary."""
    stream: dict[str, object] = {
        "codec_type": "video",
        "codec_name": "h264",
        "duration": duration,
        "width": 64,
        "height": 48,
        "avg_frame_rate": "0/0",
        "r_frame_rate": "30000/1001",
        "nb_frames": nb_frames,
    }

    metadata = ffmpeg._metadata_from_ffprobe({"streams": [stream]})

    assert metadata.frame_count == expected


@pytest.mark.parametrize(
    ("source", "returncode", "stdout", "expected"),
    [
        pytest.param(_LOCAL, 1, _INVALID_DATA, failures.InvalidMediaError, id="local-invalid-data"),
        pytest.param(_SIGNED, 1, _INVALID_DATA, failures.ProbeError, id="remote-invalid-data"),
        pytest.param(_LOCAL, -9, _INVALID_DATA, failures.ProbeError, id="killed-after-reporting-error"),
        pytest.param(_LOCAL, -9, b"", failures.ProbeError, id="killed-without-output"),
        pytest.param(_LOCAL, 1, b'{"error": {"code": -12}}', failures.ProbeError, id="out-of-memory"),
        pytest.param(_LOCAL, 1, b'{"error": {"code": -5}}', failures.ProbeError, id="io-error"),
        pytest.param(_LOCAL, 1, b'{"error": {"code": -2}}', failures.ProbeError, id="missing-local-file"),
        pytest.param(_LOCAL, 1, b"", failures.ProbeError, id="stderr-alone-is-inconclusive"),
        pytest.param(_LOCAL, 1, b'{"error":', failures.ProbeError, id="truncated-json"),
        pytest.param(_LOCAL, 1, b"\xff", failures.ProbeError, id="invalid-encoding"),
        pytest.param(_LOCAL, 1, b"[]", failures.ProbeError, id="invalid-payload"),
        pytest.param(_LOCAL, 1, b'{"error": null}', failures.ProbeError, id="missing-error-code"),
    ],
)
def test_probe_failure_requires_explicit_local_media_error(
    monkeypatch: pytest.MonkeyPatch,
    source: str | Path,
    returncode: int,
    stdout: bytes,
    expected: type[RuntimeError],
) -> None:
    """Neither stderr text, remote invalid data, nor killed probes prove permanent corruption."""

    def fail(command: list[str], **_: object) -> None:
        assert "-show_error" in command
        raise subprocess.CalledProcessError(
            returncode,
            command,
            output=stdout,
            stderr=f"{source}: Invalid data found when processing input".encode(),
        )

    monkeypatch.setattr(ffmpeg.subprocess, "run", fail)
    with pytest.raises(expected) as exc_info:
        ffmpeg.probe_video_source(source)
    assert isinstance(exc_info.value, failures.MediaError) == (expected is failures.InvalidMediaError)
    assert "secret" not in str(exc_info.value)
    assert str(source) not in str(exc_info.value)


def test_probe_timeout_is_not_a_terminal_media_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    """Timeout classification belongs to the wrapper, without caller inspection of causes."""

    def timeout(command: list[str], **_: object) -> None:
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(ffmpeg.subprocess, "run", timeout)
    with pytest.raises(failures.ProbeError, match="timed out after 1s") as exc_info:
        ffmpeg.probe_video_source(_SIGNED, timeout_s=1)
    assert not isinstance(exc_info.value, failures.MediaError)
    assert "secret" not in str(exc_info.value)


def test_missing_probe_binary_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """An absent executable is an environment failure, not an invalid video."""

    def missing(*_: object, **__: object) -> None:
        message = "ffprobe"
        raise FileNotFoundError(message)

    monkeypatch.setattr(ffmpeg.subprocess, "run", missing)
    with pytest.raises(FileNotFoundError, match="ffprobe"):
        ffmpeg.probe_video_source(_LOCAL)


@pytest.mark.parametrize("stdout", [b"not json", b"\xff", b"[]", b"{}", b'{"streams": null}'])
def test_malformed_probe_response_is_not_terminal(monkeypatch: pytest.MonkeyPatch, stdout: bytes) -> None:
    """Malformed responses cannot establish an unusable source even after a successful exit."""
    monkeypatch.setattr(ffmpeg.subprocess, "run", lambda *_, **__: SimpleNamespace(stdout=stdout))
    with pytest.raises(failures.ProbeError):
        ffmpeg.probe_video_source(_LOCAL)


def test_readable_media_without_video_is_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid probe response can establish a permanent media-contract mismatch."""
    monkeypatch.setattr(
        ffmpeg.subprocess,
        "run",
        lambda *_, **__: SimpleNamespace(stdout=b'{"streams": [{"codec_type": "audio"}]}'),
    )
    with pytest.raises(failures.UnsupportedMediaError, match="No video stream"):
        ffmpeg.probe_video_source(_LOCAL)


@pytest.mark.integration
def test_real_probe_classifies_corruption_and_missing_path_differently(tmp_path: Path) -> None:
    """Real FFprobe distinguishes two failures that both exit with status one."""
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"invalid media")
    with pytest.raises(failures.InvalidMediaError):
        ffmpeg.probe_video_source(corrupt)
    with pytest.raises(failures.ProbeError):
        ffmpeg.probe_video_source(tmp_path / "missing.mp4")
