# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-stride tasks: local/remote probing, download fallback, and failure classes."""

import contextlib
import subprocess
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import av
import numpy as np
import pyarrow as pa
import pytest
from botocore.exceptions import ClientError

from cosmos_curator.next.core.fanout_checkpoints import FANOUT_RESUME_COLUMN, FANOUT_RESUME_FIELD
from cosmos_curator.next.media import ffmpeg, packet_index
from cosmos_curator.next.media.failures import InvalidMediaError, MediaError, ProbeError, UnsupportedMediaError
from cosmos_curator.next.media.ffmpeg import VideoMetadata
from cosmos_curator.next.media.spans import last_frame_end_ns
from cosmos_curator.next.recipes.video_cut import fixed_stride, pipeline
from cosmos_curator.next.recipes.video_cut.config import ExecutionConfig, ResolvedVideoCutConfig
from cosmos_curator.next.recipes.video_cut.contracts import INPUT_SCHEMA, SOURCE_SCHEMA, make_source_id
from cosmos_curator.next.recipes.video_cut.transnetv2 import decode_source_frames
from cosmos_curator.next.utils import media_reader
from cosmos_curator.sensors.containers.video import pts_to_ns
from cosmos_curator.sensors.data.video import VideoIndex
from tests.cosmos_curator.next.recipes.video_cut.conftest import probed_source

_URI = "s3://test-bucket/source.mp4"
_SIGNED = "https://private.invalid/source.mp4?signature=secret"
_METADATA = VideoMetadata(5_000_000_000, 64, 48, 30.0, 150, "h264")


def _input(uri: str = _URI) -> pa.Table:
    return pa.Table.from_pylist([{"source_id": make_source_id(uri), "source_uri": uri}], schema=INPUT_SCHEMA)


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record complete downloads to local files, keeping source access free of credentials."""
    downloaded: list[Path] = []

    def download(_prefix: object, path: Path) -> None:
        downloaded.append(path)
        path.write_bytes(b"media")

    client = SimpleNamespace(
        s3=SimpleNamespace(
            head_object=lambda **_: {"ContentLength": 5}, generate_presigned_url=lambda *_, **__: _SIGNED
        ),
        stat=lambda _: SimpleNamespace(size_bytes=5),
        download_to_path=download,
    )
    monkeypatch.setattr(fixed_stride, "s3_client", lambda _: client)
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    return downloaded


def _cut(config: ResolvedVideoCutConfig, uri: str = _URI) -> dict[str, Any]:
    """Run one source through the fixed-stride task without Ray."""
    planned = fixed_stride.plan_sources(_input(uri), split=config.split, execution=config.execution)
    assert "video_bytes" not in planned.column_names
    return planned.to_pylist()[0]


@pytest.mark.parametrize("file_uri", [False, True])
def test_local_probe_borrows_source_without_a_download_limit(
    config: ResolvedVideoCutConfig, video_path: Path, monkeypatch: pytest.MonkeyPatch, *, file_uri: bool
) -> None:
    """Local metadata probes need no credentials, copying, or full-source transfer budget."""
    monkeypatch.setattr(fixed_stride, "s3_client", lambda _: pytest.fail("local probe must not access S3"))
    probe = Mock(wraps=ffmpeg.probe_video_path)
    monkeypatch.setattr(fixed_stride, "probe_video_path", probe)
    execution = config.execution.model_copy(update={"source_max_bytes": 1, "probe_timeout_s": 30})
    metadata, size = fixed_stride.probe_source(
        video_path.as_uri() if file_uri else str(video_path), execution=execution
    )
    probe.assert_called_once_with(video_path, timeout_s=30)
    assert metadata == ffmpeg.probe_video_path(video_path)
    assert size == video_path.stat().st_size > 1
    assert video_path.is_file()


@pytest.mark.parametrize("source_kind", ["missing", "empty", "directory", "invalid"])
def test_local_source_failures_become_terminal_outcomes(
    config: ResolvedVideoCutConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_kind: str
) -> None:
    """Unusable local files use the existing read/probe outcome policy without accessing S3."""
    monkeypatch.setattr(fixed_stride, "s3_client", lambda _: pytest.fail("local probe must not access S3"))
    path = tmp_path / "source.mp4"
    if source_kind == "empty":
        path.touch()
    elif source_kind == "directory":
        path.mkdir()
    elif source_kind == "invalid":
        path.write_bytes(b"not an MP4")
    row = _cut(config, str(path))
    assert row["source_id"] == make_source_id(str(path))
    assert row["error_stage"] == ("source-probe" if source_kind == "invalid" else "source-read")
    assert row["error_message"]
    assert row["spans"] == []
    assert path.exists() == (source_kind != "missing")


def test_remote_metadata_avoids_download(
    config: ResolvedVideoCutConfig, downloads: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful remote probe plans the source without downloading it."""
    seen = []

    def probe(source: str | Path, **_: object) -> VideoMetadata:
        seen.append(source)
        return _METADATA

    monkeypatch.setattr(fixed_stride, "probe_video_source", probe)
    row = _cut(config)
    assert seen == [_SIGNED]
    assert downloads == []
    assert [(span["start_ns"], span["end_ns"]) for span in row["spans"]] == [
        (0, 2_000_000_000),
        (2_000_000_000, 4_000_000_000),
        (4_000_000_000, 5_000_000_000),
    ]
    assert (row["source_size_bytes"], row["source_frame_count"], row["error_stage"]) == (5, 150, None)
    assert "secret" not in str(row)


def test_fragmented_late_start_source_stops_at_its_last_frame(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fragmented source produces no fixed-stride span after its final frame."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"fragmented source")
    metadata = VideoMetadata(525_200_000_000, 64, 48, 30.0, None, "h264")
    monkeypatch.setattr(fixed_stride, "probe_source", Mock(return_value=(metadata, path.stat().st_size)))
    timestamps_ns = np.array([378_666_000_000, 379_166_000_000, 379_666_000_000], dtype=np.int64)
    packet_pts_stream = timestamps_ns.copy()
    frame_count = len(timestamps_ns)
    index = VideoIndex(
        offset=np.arange(frame_count, dtype=np.int64),
        size=np.ones(frame_count, dtype=np.int64),
        pts_ns=timestamps_ns,
        pts_stream=packet_pts_stream,
        is_keyframe=np.array([True, False, False]),
        is_discard=np.zeros(frame_count, dtype=np.bool_),
        kf_pts_ns=timestamps_ns[:1],
        kf_pts_stream=packet_pts_stream[:1],
        time_base=Fraction(1, 1_000_000_000),
    )
    monkeypatch.setattr(fixed_stride, "filter_index", Mock(return_value=(index, 2_000)))

    row = _cut(config, str(path))

    assert [(span["start_ns"], span["end_ns"]) for span in row["spans"]] == [(0, 1_500_000_000)]


@pytest.mark.integration
def test_fragmented_mp4_extent_ends_with_the_last_decoded_frame(tmp_path: Path) -> None:
    """A fragmented source with no stated frame count ends on its decoded display timeline."""
    path = tmp_path / "fragmented.mp4"
    with av.open(
        str(path),
        mode="w",
        format="mp4",
        options={"movflags": "frag_keyframe+empty_moov"},
    ) as container:
        stream = container.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = 4
        for pts in range(12):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), pts, dtype=np.uint8), format="rgb24")
            frame.pts = pts
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    metadata = ffmpeg.probe_video_path(path)
    assert metadata.frame_count is None
    decoded = decode_source_frames(path, threads=1, collector=None)
    decoded_end_ns = last_frame_end_ns(
        decoded.pts_ns,
        duration_ns=metadata.duration_ns,
        source_frame_rate=metadata.frame_rate,
    )

    extent_ns = fixed_stride._source_extent_ns(str(path), metadata, ExecutionConfig())

    assert extent_ns == decoded_end_ns


def test_fragmented_extent_uses_the_first_nondiscard_packet_as_its_origin(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A leading discard packet stays outside the display-relative source extent."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"fragmented source")
    metadata = VideoMetadata(3_000_000_000, 64, 48, 1.0, None, "h264")
    monkeypatch.setattr(fixed_stride, "probe_source", Mock(return_value=(metadata, path.stat().st_size)))
    timestamps_ns = np.array([0, 1_000_000_000, 2_000_000_000], dtype=np.int64)
    index = VideoIndex(
        offset=np.arange(3, dtype=np.int64),
        size=np.ones(3, dtype=np.int64),
        pts_ns=timestamps_ns,
        pts_stream=timestamps_ns,
        is_keyframe=np.array([True, False, False]),
        is_discard=np.array([True, False, False]),
        kf_pts_ns=timestamps_ns[:1],
        kf_pts_stream=timestamps_ns[:1],
        time_base=Fraction(1, 1_000_000_000),
    )
    monkeypatch.setattr(fixed_stride, "filter_index", Mock(return_value=(index, 2_000)))

    row = _cut(config, str(path))

    assert [(span["start_ns"], span["end_ns"]) for span in row["spans"]] == [(0, 2_000_000_000)]


def test_nonfragmented_source_keeps_probe_only_spans(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probed frame count keeps fixed-stride planning probe-only and unchanged."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"classic source")
    metadata = VideoMetadata(5_000_000_000, 64, 48, 30.0, 150, "h264")
    monkeypatch.setattr(fixed_stride, "probe_source", Mock(return_value=(metadata, path.stat().st_size)))
    media_reader_instance = Mock(side_effect=AssertionError("a stated frame count stays probe-only"))
    monkeypatch.setattr(fixed_stride, "MediaObjectReader", media_reader_instance)
    packet_index = Mock(side_effect=AssertionError("a stated frame count stays probe-only"))
    monkeypatch.setattr(fixed_stride, "filter_index", packet_index)

    row = _cut(config, str(path))

    assert [(span["start_ns"], span["end_ns"]) for span in row["spans"]] == [
        (0, 2_000_000_000),
        (2_000_000_000, 4_000_000_000),
        (4_000_000_000, 5_000_000_000),
    ]
    media_reader_instance.assert_not_called()
    packet_index.assert_not_called()


def test_fragmented_source_packet_index_failure_becomes_source_error(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fragmented source keeps the existing packet-index media error."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"fragmented source")
    metadata = VideoMetadata(5_000_000_000, 64, 48, 30.0, None, "h264")
    monkeypatch.setattr(fixed_stride, "probe_source", Mock(return_value=(metadata, path.stat().st_size)))
    message = "Source cannot be packet-indexed: broken packet index"
    monkeypatch.setattr(
        fixed_stride,
        "filter_index",
        Mock(side_effect=InvalidMediaError(message)),
    )

    row = _cut(config, str(path))

    assert (row["error_stage"], row["error_message"], row["spans"]) == ("source-decode", message, [])


def test_fragmented_source_whose_final_frame_starts_at_the_probed_duration_becomes_source_error(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Packets that put the final frame at the probed duration finish the source instead of planning past it."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"fragmented source")
    duration_ns = 1_000_000_000
    metadata = VideoMetadata(duration_ns, 64, 48, 30.0, None, "h264")
    monkeypatch.setattr(fixed_stride, "probe_source", Mock(return_value=(metadata, path.stat().st_size)))
    timestamps_ns = np.array([0, duration_ns], dtype=np.int64)
    index = VideoIndex(
        offset=np.arange(2, dtype=np.int64),
        size=np.ones(2, dtype=np.int64),
        pts_ns=timestamps_ns,
        pts_stream=timestamps_ns,
        is_keyframe=np.array([True, False]),
        is_discard=np.zeros(2, dtype=np.bool_),
        kf_pts_ns=timestamps_ns[:1],
        kf_pts_stream=timestamps_ns[:1],
        time_base=Fraction(1, 1_000_000_000),
    )
    # Faked below filter_index, whose extent check admits a span equal to the duration.
    monkeypatch.setattr(
        packet_index, "make_index_and_metadata", Mock(return_value=(index, SimpleNamespace(bit_rate_bps=2_000)))
    )

    row = _cut(config, str(path))

    assert (row["error_stage"], row["spans"]) == ("source-decode", [])
    assert "not before the probed duration" in row["error_message"]


def test_fragmented_source_rejects_a_final_frame_whose_rounded_start_equals_the_probed_duration(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rounded final-frame start at the probed duration is a source error."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"fragmented source")
    time_base = Fraction(1, 3)
    pts_stream = np.array([0, 2], dtype=np.int64)
    timestamps_ns = pts_to_ns(pts_stream, time_base)
    duration_ns = round(int(pts_stream[-1]) * time_base * 1_000_000_000)
    assert int(timestamps_ns[-1]) == duration_ns - 1
    metadata = VideoMetadata(duration_ns, 64, 48, 30.0, None, "h264")
    monkeypatch.setattr(fixed_stride, "probe_source", Mock(return_value=(metadata, path.stat().st_size)))
    index = VideoIndex(
        offset=np.arange(2, dtype=np.int64),
        size=np.ones(2, dtype=np.int64),
        pts_ns=timestamps_ns,
        pts_stream=pts_stream,
        is_keyframe=np.array([True, False]),
        is_discard=np.zeros(2, dtype=np.bool_),
        kf_pts_ns=timestamps_ns[:1],
        kf_pts_stream=pts_stream[:1],
        time_base=time_base,
    )
    monkeypatch.setattr(
        packet_index, "make_index_and_metadata", Mock(return_value=(index, SimpleNamespace(bit_rate_bps=2_000)))
    )
    cut_config = ResolvedVideoCutConfig.resolve_data(
        config.model_dump(mode="json"), overrides=["split.min_duration_s=0.1"]
    )

    row = _cut(cut_config, str(path))

    message = f"Final frame starts at {duration_ns} ns, not before the probed duration of {duration_ns} ns"
    assert (row["error_stage"], row["error_message"], row["spans"]) == ("source-decode", message, [])


def test_fragmented_source_plans_a_final_frame_whose_rounded_start_precedes_the_probed_duration(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rounded final-frame start before the probed duration remains in the plan."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"fragmented source")
    time_base = Fraction(1, 3)
    pts_stream = np.array([2, 4], dtype=np.int64)
    timestamps_ns = pts_to_ns(pts_stream, time_base)
    duration_ns = int(timestamps_ns[-1] - timestamps_ns[0])
    rounded_start_ns = round(int(pts_stream[-1]) * time_base * 1_000_000_000) - round(
        int(pts_stream[0]) * time_base * 1_000_000_000
    )
    assert rounded_start_ns == duration_ns - 1
    metadata = VideoMetadata(duration_ns, 64, 48, 30.0, None, "h264")
    monkeypatch.setattr(fixed_stride, "probe_source", Mock(return_value=(metadata, path.stat().st_size)))
    index = VideoIndex(
        offset=np.arange(2, dtype=np.int64),
        size=np.ones(2, dtype=np.int64),
        pts_ns=timestamps_ns,
        pts_stream=pts_stream,
        is_keyframe=np.array([True, False]),
        is_discard=np.zeros(2, dtype=np.bool_),
        kf_pts_ns=timestamps_ns[:1],
        kf_pts_stream=pts_stream[:1],
        time_base=time_base,
    )
    monkeypatch.setattr(
        packet_index, "make_index_and_metadata", Mock(return_value=(index, SimpleNamespace(bit_rate_bps=2_000)))
    )
    cut_config = ResolvedVideoCutConfig.resolve_data(
        config.model_dump(mode="json"), overrides=["split.min_duration_s=0.1"]
    )

    row = _cut(cut_config, str(path))

    assert (
        row["error_stage"],
        [(span["start_ns"], span["end_ns"]) for span in row["spans"]],
    ) == (None, [(0, duration_ns)])


@pytest.mark.parametrize("error_type", [ProbeError, InvalidMediaError, UnsupportedMediaError])
def test_remote_failure_falls_back_to_one_local_probe(
    config: ResolvedVideoCutConfig,
    downloads: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[RuntimeError],
) -> None:
    """An inconclusive remote probe downloads and probes locally within the same task."""

    def remote(*_: object, **__: object) -> VideoMetadata:
        message = "HTTP probe failed"
        raise error_type(message)

    def local(path: Path, **_: object) -> VideoMetadata:
        assert path.read_bytes() == b"media"
        return _METADATA

    monkeypatch.setattr(fixed_stride, "probe_video_source", remote)
    monkeypatch.setattr(fixed_stride, "probe_video_path", local)
    row = _cut(config)
    assert len(downloads) == 1
    assert not downloads[0].exists()
    assert (row["error_stage"], row["source_size_bytes"], len(row["spans"])) == (None, 5, 3)


def test_remote_fallback_reuses_staged_file_for_unknown_frame_count(
    config: ResolvedVideoCutConfig,
    downloads: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep one remote staging context open through fallback probing and packet indexing."""
    staged_path = tmp_path / "source.mp4"
    staged_path.write_bytes(b"media")
    local_path_entries: list[str] = []

    class CountingReader:
        def __init__(self, **_: object) -> None:
            pass

        @contextlib.contextmanager
        def local_path(self, uri: str, **_: object) -> Iterator[Path]:
            local_path_entries.append(uri)
            yield staged_path

    metadata = VideoMetadata(2_000_000_000, 64, 48, 1.0, None, "h264")
    timestamps_ns = np.array([0, 1_000_000_000], dtype=np.int64)
    index = VideoIndex(
        offset=np.arange(2, dtype=np.int64),
        size=np.ones(2, dtype=np.int64),
        pts_ns=timestamps_ns,
        pts_stream=np.arange(2, dtype=np.int64),
        is_keyframe=np.array([True, False]),
        is_discard=np.zeros(2, dtype=np.bool_),
        kf_pts_ns=timestamps_ns[:1],
        kf_pts_stream=np.array([0], dtype=np.int64),
        time_base=Fraction(1, 1),
    )
    monkeypatch.setattr(fixed_stride, "MediaObjectReader", CountingReader)
    monkeypatch.setattr(fixed_stride, "probe_video_source", Mock(side_effect=ProbeError("HTTP probe failed")))
    monkeypatch.setattr(fixed_stride, "probe_video_path", Mock(return_value=metadata))
    monkeypatch.setattr(fixed_stride, "filter_index", Mock(return_value=(index, 2_000)))

    row = _cut(config)

    assert [(span["start_ns"], span["end_ns"]) for span in row["spans"]] == [(0, 2_000_000_000)]
    assert (
        row["source_size_bytes"],
        row["source_duration_ns"],
        row["source_width"],
        row["source_height"],
        row["source_frame_rate"],
        row["source_frame_count"],
        row["source_video_codec"],
        row["error_stage"],
    ) == (5, 2_000_000_000, 64, 48, 1.0, None, "h264", None)
    assert local_path_entries == [_URI], (
        f"fallback probing and packet indexing must share one local_path entry, got {len(local_path_entries)}"
    )
    assert downloads == []


def test_fallback_limit_can_be_raised_without_a_terminal_outcome(
    config: ResolvedVideoCutConfig, downloads: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disk staging cap fails the attempt, leaving the source eligible with a higher limit."""
    monkeypatch.setattr(fixed_stride, "probe_video_source", Mock(side_effect=ProbeError("HTTP probe failed")))
    monkeypatch.setattr(fixed_stride, "probe_video_path", lambda *_a, **_k: _METADATA)
    limited = ResolvedVideoCutConfig.resolve_data(
        config.model_dump(mode="json"), overrides=["execution.source_max_bytes=4"]
    )
    with pytest.raises(media_reader.MediaSizeLimitError):
        _cut(limited)
    assert downloads == []
    resumed = ResolvedVideoCutConfig.resolve_data(
        limited.model_dump(mode="json"), overrides=["execution.source_max_bytes=5"]
    )
    assert _cut(resumed)["error_stage"] is None
    assert len(downloads) == 1
    assert not downloads[0].exists()


@pytest.mark.parametrize("probe_cpus", [0.25, 1.0])
def test_reading_probing_and_planning_share_one_task(config: ResolvedVideoCutConfig, probe_cpus: float) -> None:
    """The task CPU reservation bounds probing, download fallback, and planning without an actor pool.

    Ray fuses the read into the probe task only while both reserve the same CPUs and set no other remote args.
    """
    config = ResolvedVideoCutConfig.resolve_data(
        config.model_dump(mode="json"),
        overrides=[f"execution.fixed_stride.probe_cpus={probe_cpus}"],
    )
    processing = Mock()
    pipeline.cut_sources(processing, config)
    processing.read.assert_called_once_with(num_cpus=probe_cpus)
    selection = processing.read.return_value
    selection.map.assert_not_called()
    selection.map_batches.assert_called_once_with(
        fixed_stride.plan_sources,
        batch_size=None,
        batch_format="pyarrow",
        fn_kwargs={"split": config.split, "execution": config.execution},
        num_cpus=probe_cpus,
    )
    processing.write.assert_called_once_with(selection.map_batches.return_value)


@pytest.mark.parametrize("error_type", [InvalidMediaError, UnsupportedMediaError])
def test_bad_media_is_terminal_but_empty_plans_are_successful(
    config: ResolvedVideoCutConfig,
    downloads: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[MediaError],
) -> None:
    """A local probe's media error finishes the source; a short source is a successful empty plan."""

    def invalid(*_: object, **__: object) -> VideoMetadata:
        message = "invalid media"
        raise error_type(message)

    monkeypatch.setattr(fixed_stride, "probe_video_source", invalid)
    monkeypatch.setattr(fixed_stride, "probe_video_path", invalid)
    row = _cut(config)
    assert (row["error_stage"], row["error_message"], row["spans"]) == ("source-probe", "invalid media", [])
    assert row["source_id"] == make_source_id(_URI)
    assert len(downloads) == 1
    assert not downloads[0].exists()
    empty = fixed_stride.planned_source(probed_source(_URI, 100), config.split)
    assert (empty["error_stage"], empty["spans"]) == (None, [])


@pytest.mark.parametrize("remote", [True, False], ids=["head", "download"])
@pytest.mark.parametrize(
    ("code", "bucket_exists", "terminal"),
    [
        ("404", True, True),
        ("404", False, False),
        ("NoSuchKey", True, True),
        ("InvalidObjectState", True, True),
        ("NoSuchBucket", False, False),
        ("AccessDenied", True, False),
        ("SlowDown", True, False),
    ],
    ids=["missing-key", "missing-bucket", "no-such-key", "archived", "no-such-bucket", "access-denied", "throttled"],
)
def test_only_unreadable_objects_are_terminal(
    config: ResolvedVideoCutConfig,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    *,
    bucket_exists: bool,
    terminal: bool,
    remote: bool,
) -> None:
    """A missing or archived object stays unreadable; environment failures propagate from either request."""

    def fail(*_: object, **__: object) -> object:
        raise ClientError({"Error": {"Code": code, "Message": "failed"}}, "GetObject")

    def head_bucket(**_: object) -> dict[str, object]:
        if not bucket_exists:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket")
        return {}

    def inconclusive(*_: object, **__: object) -> VideoMetadata:
        message = "HTTP probe failed"
        raise ProbeError(message)

    client = SimpleNamespace(
        s3=SimpleNamespace(
            head_object=fail if remote else lambda **_: {"ContentLength": 5},
            head_bucket=head_bucket,
            generate_presigned_url=lambda *_, **__: _SIGNED,
        ),
        stat=(lambda _: fail()) if remote else (lambda _: SimpleNamespace(size_bytes=5)),
        download_to_path=fail,
    )
    monkeypatch.setattr(fixed_stride, "s3_client", lambda _: client)
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    monkeypatch.setattr(media_reader, "s3_client", lambda _: client)
    monkeypatch.setattr(fixed_stride, "probe_video_source", inconclusive)
    if terminal:
        row = _cut(config)
        assert row["error_stage"] == "source-read"
        assert code in row["error_message"]
    else:
        with pytest.raises((media_reader.MediaTransportError, media_reader.MediaSystemicError)):
            _cut(config)


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.TimeoutExpired("ffprobe", 1),
        subprocess.CalledProcessError(-9, "ffprobe"),
        subprocess.CalledProcessError(1, "ffprobe", output=b'{"error": {"code": -12}}'),
        subprocess.CalledProcessError(1, "ffprobe", stderr=b"unclassified failure"),
    ],
    ids=["timeout", "sigkill", "out-of-memory", "unknown-exit"],
)
def test_inconclusive_probes_remain_retryable(
    config: ResolvedVideoCutConfig,
    downloads: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    failure: subprocess.SubprocessError,
) -> None:
    """An overloaded probe must not permanently quarantine a valid source, remotely or locally."""

    def fail(*_: object, **__: object) -> None:
        raise failure

    monkeypatch.setattr(ffmpeg.subprocess, "run", fail)
    with pytest.raises(ProbeError):
        _cut(config)
    assert len(downloads) == 1
    assert not downloads[0].exists()


def test_plan_sources_preserves_optional_fanout_resume(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
    video_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Carry optional fanout_resume through fixed-stride planning for every outcome and empty batches."""
    monkeypatch.setattr(fixed_stride, "s3_client", lambda _: pytest.fail("local probe must not access S3"))
    missing = tmp_path / "missing.mp4"
    resume_state = {"expected_subitem_count": 3, "completed_subitem_ids": ["sp0"]}
    schema = INPUT_SCHEMA.append(FANOUT_RESUME_FIELD)
    batch = pa.Table.from_pylist(
        [
            {
                "source_id": make_source_id(str(video_path)),
                "source_uri": str(video_path),
                "listed_size_bytes": video_path.stat().st_size,
                FANOUT_RESUME_COLUMN: resume_state,
            },
            {
                "source_id": make_source_id(str(missing)),
                "source_uri": str(missing),
                "listed_size_bytes": None,
                FANOUT_RESUME_COLUMN: None,
            },
        ],
        schema=schema,
    )

    planned = fixed_stride.plan_sources(batch, split=config.split, execution=config.execution)

    assert planned.schema.equals(SOURCE_SCHEMA.append(FANOUT_RESUME_FIELD), check_metadata=True)
    assert planned[FANOUT_RESUME_COLUMN].to_pylist() == [resume_state, None]
    assert planned["error_stage"].to_pylist() == [None, "source-read"]

    empty = fixed_stride.plan_sources(schema.empty_table(), split=config.split, execution=config.execution)
    assert empty.schema.equals(SOURCE_SCHEMA.append(FANOUT_RESUME_FIELD), check_metadata=True)
    assert empty.num_rows == 0

    without_resume = fixed_stride.plan_sources(
        batch.drop_columns([FANOUT_RESUME_COLUMN]), split=config.split, execution=config.execution
    )
    assert without_resume.schema.equals(SOURCE_SCHEMA, check_metadata=True)
