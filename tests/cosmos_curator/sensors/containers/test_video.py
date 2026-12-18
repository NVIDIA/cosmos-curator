# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video helpers borrow binary streams, preserve ownership through errors, and refuse out-of-file samples."""

import io
from collections.abc import Callable
from fractions import Fraction
from functools import partial
from typing import Any, BinaryIO, cast

import av
import numpy as np
import pytest

from cosmos_curator.sensors.containers import video
from cosmos_curator.sensors.containers.mp4.box_primitives import find_box
from cosmos_curator.sensors.containers.mp4.errors import (
    DuplicatePtsError,
    InvalidFrameByteRangeError,
    InvalidVideoDimensionsError,
    MissingTimeBaseError,
    NoKeyframeError,
    NoValidPtsError,
    NoVideoStreamError,
    UnindexableVideoError,
)
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.containers.mp4.probing import probe_open_video_stream
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as fixtures


def _probe(stream: BinaryIO, index_method: VideoIndexCreationMethod, *, stream_idx: int = 0) -> VideoProbe:
    """Probe one video stream inside :func:`video.open_video_container`, which checks byte ranges on open and close."""
    with video.open_video_container(stream, stream_idx=stream_idx) as (container, _video_stream):
        return probe_open_video_stream(container, stream_idx, index_method, require_complete_header=False)


_OPERATIONS = [
    index_video,
    partial(_probe, index_method=VideoIndexCreationMethod.FULL_DEMUX),
]


@pytest.fixture(scope="module")
def bframe_faststart_mp4(tmp_path_factory: pytest.TempPathFactory) -> tuple[bytes, bytes]:
    """Return valid and truncated copies of one header-first MP4 with B-frames."""
    path = tmp_path_factory.mktemp("video") / "bframes-faststart.mp4"
    with av.open(str(path), mode="w", format="mp4", options={"movflags": "faststart"}) as sink:
        # Use MPEG-4 Part 2 for B-frames: libx264 is GPL and absent from the bundled LGPL FFmpeg.
        stream = sink.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = 30
        stream.codec_context.max_b_frames = 2
        random = np.random.default_rng(0)
        for pts in range(120):
            frame = av.VideoFrame.from_ndarray(
                random.integers(0, 255, (48, 64, 3), dtype=np.uint8),
                format="rgb24",
            ).reformat(format="yuv420p")
            frame.pts = pts
            sink.mux(stream.encode(frame))
        sink.mux(stream.encode(None))

    data = path.read_bytes()
    truncated = data[: len(data) * 3 // 5]
    with av.open(io.BytesIO(truncated)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.has_b_frames
        assert any(entry.pos + entry.size > len(truncated) for entry in stream.index_entries)
    return data, truncated


def _patch_last_fragment_data_offset(data: bytes) -> bytes:
    """Move the last fragment's sample data beyond the source."""
    patched = bytearray(data)
    # Patch the last fragment because DASH keeps its entries out of libav's open-time index.
    moof_start, moof = fixtures.moof_rows(data)[-1]
    trun_start = moof_start + find_box(moof, ("moof", "traf", "trun"), 0, len(moof))[0]
    flags = int.from_bytes(patched[trun_start + 1 : trun_start + 4], "big")
    assert flags & 0x1, "trun has no data offset"
    data_offset_start = trun_start + 8
    data_offset = int.from_bytes(patched[data_offset_start : data_offset_start + 4], "big", signed=True)
    patched[data_offset_start : data_offset_start + 4] = (data_offset + 1_000_000).to_bytes(4, "big", signed=True)
    return bytes(patched)


@pytest.fixture(scope="module")
def dash_fragmented_mpeg4_mp4() -> bytes:
    """Return a DASH-fragmented MPEG-4 Part 2 source."""
    # DASH makes libav defer the last fragment's samples until demux, so only the exit-time check sees them.
    # MPEG-4 Part 2 is available in the bundled LGPL FFmpeg, where libx264 is not.
    buffer = io.BytesIO()
    with av.open(
        buffer,
        mode="w",
        format="mp4",
        options={"movflags": "frag_keyframe+empty_moov+default_base_moof+dash"},
    ) as sink:
        stream = sink.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = 10
        stream.time_base = Fraction(1, 24)
        for pts in range(60):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), (pts * 4) % 255, dtype=np.uint8),
                format="rgb24",
            )
            frame.pts = pts
            sink.mux(stream.encode(frame))
        sink.mux(stream.encode(None))
    return buffer.getvalue()


@pytest.fixture(scope="module")
def two_stream_truncated_faststart_mp4(tmp_path_factory: pytest.TempPathFactory) -> tuple[bytes, int]:
    """Return a truncated faststart MP4 whose stream 0 ends before EOF while stream 1 extends past it."""
    path = tmp_path_factory.mktemp("video") / "two-stream-faststart.mp4"
    stream_0_frames = 30
    stream_1_frames = 120
    with av.open(str(path), mode="w", format="mp4", options={"movflags": "faststart"}) as sink:
        stream_0 = sink.add_stream("mpeg4", rate=24)
        stream_0.width, stream_0.height, stream_0.pix_fmt = 64, 48, "yuv420p"
        stream_0.codec_context.gop_size = 30
        stream_1 = sink.add_stream("mpeg4", rate=24)
        stream_1.width, stream_1.height, stream_1.pix_fmt = 64, 48, "yuv420p"
        stream_1.codec_context.gop_size = 30
        random = np.random.default_rng(1)
        for pts in range(stream_0_frames):
            frame = av.VideoFrame.from_ndarray(
                random.integers(0, 255, (48, 64, 3), dtype=np.uint8),
                format="rgb24",
            ).reformat(format="yuv420p")
            frame.pts = pts
            sink.mux(stream_0.encode(frame))
            sink.mux(stream_1.encode(frame))
        sink.mux(stream_0.encode(None))
        for pts in range(stream_0_frames, stream_1_frames):
            frame = av.VideoFrame.from_ndarray(
                random.integers(0, 255, (48, 64, 3), dtype=np.uint8),
                format="rgb24",
            ).reformat(format="yuv420p")
            frame.pts = pts
            sink.mux(stream_1.encode(frame))
        sink.mux(stream_1.encode(None))

    data = path.read_bytes()
    with av.open(io.BytesIO(data)) as full_container:
        full_stream_0: Any = full_container.streams.video[0]
        full_stream_1: Any = full_container.streams.video[1]
        stream_0_end = max(entry.pos + entry.size for entry in full_stream_0.index_entries)
        stream_1_end = max(entry.pos + entry.size for entry in full_stream_1.index_entries)
    assert stream_0_end < stream_1_end
    truncated = data[: (stream_0_end + stream_1_end) // 2]
    with av.open(io.BytesIO(truncated)) as container:
        open_stream_0: Any = container.streams.video[0]
        open_stream_1: Any = container.streams.video[1]
        max_end_0 = max(entry.pos + entry.size for entry in open_stream_0.index_entries)
        max_end_1 = max(entry.pos + entry.size for entry in open_stream_1.index_entries)
        assert max_end_0 <= len(truncated) < max_end_1
    return truncated, stream_0_frames


class _BinaryStream:
    """A file-like implementation that does not inherit from a standard-library IO class."""

    def __init__(self, data: bytes) -> None:
        self._stream = io.BytesIO(data)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 -- delegate IO methods to test structural compatibility.
        return getattr(self._stream, name)


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_video_helpers_borrow_custom_streams(operation: Callable[[BinaryIO], object]) -> None:
    """Readable, seekable objects work from any initial position and stay usable after probing."""
    data = fixtures.CLIP.read_bytes()
    stream = _BinaryStream(data)
    assert not isinstance(stream, io.BufferedIOBase)
    stream.seek(123)

    operation(cast("BinaryIO", stream))

    assert not stream.closed
    stream.seek(0)
    assert stream.read(4) == data[:4]


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("capability", ["readable", "seekable"])
def test_video_helpers_reject_unusable_streams(operation: Callable[[BinaryIO], object], capability: str) -> None:
    """Invalid stream capabilities fail before parsing and leave the stream open."""
    stream = _BinaryStream(b"unused")
    setattr(stream, capability, lambda: False)

    with pytest.raises(ValueError, match="readable and seekable"):
        operation(cast("BinaryIO", stream))

    assert not stream.closed
    assert stream.tell() == 0


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_video_helpers_leave_failed_sources_open(operation: Callable[[BinaryIO], object]) -> None:
    """Malformed input does not transfer ownership of the caller's stream."""
    stream = _BinaryStream(b"not a video")

    with pytest.raises((ValueError, av.FFmpegError)):
        operation(cast("BinaryIO", stream))

    assert not stream.closed
    stream.seek(0)
    assert stream.read() == b"not a video"


@pytest.mark.parametrize("index_method", list(VideoIndexCreationMethod))
def test_mov_mp4_out_of_file_index_entries_are_refused(
    index_method: VideoIndexCreationMethod,
    bframe_faststart_mp4: tuple[bytes, bytes],
) -> None:
    """Opening refuses a MOV/MP4 header entry whose byte range extends past EOF, before any probe."""
    _data, truncated = bframe_faststart_mp4

    with pytest.raises(
        InvalidFrameByteRangeError,
        match=r"Frame \d+ has byte range \[\d+, \d+\) outside media size \d+",
    ):
        _probe(io.BytesIO(truncated), index_method)


def test_mov_mp4_demux_discovered_out_of_file_index_entries_are_refused(dash_fragmented_mpeg4_mp4: bytes) -> None:
    """Refuse, as the container closes, an out-of-file sample that a fragmented MP4 reveals only during demux."""
    data = _patch_last_fragment_data_offset(dash_fragmented_mpeg4_mp4)
    with av.open(io.BytesIO(data)) as container:
        stream: Any = container.streams.video[0]
        open_entry_count = len(stream.index_entries)
        assert all(entry.pos + entry.size <= len(data) for entry in stream.index_entries)
        for _packet in container.demux(stream):
            pass
        assert open_entry_count < len(stream.index_entries)
        assert any(entry.pos + entry.size > len(data) for entry in stream.index_entries)

    with pytest.raises(
        InvalidFrameByteRangeError,
        match=r"Frame \d+ has byte range \[\d+, \d+\) outside media size \d+",
    ):
        _probe(io.BytesIO(data), VideoIndexCreationMethod.FULL_DEMUX)


@pytest.mark.parametrize("index_method", list(VideoIndexCreationMethod))
def test_valid_mov_mp4_index_entries_are_accepted(
    index_method: VideoIndexCreationMethod,
    bframe_faststart_mp4: tuple[bytes, bytes],
) -> None:
    """Every probe of the complete MOV/MP4 source opens and closes cleanly."""
    data, _truncated = bframe_faststart_mp4

    assert len(_probe(io.BytesIO(data), index_method)) == 120


def test_mov_mp4_byte_range_check_scopes_to_selected_stream(
    two_stream_truncated_faststart_mp4: tuple[bytes, int],
) -> None:
    """Only the selected MOV/MP4 video stream's index entries are checked against source size."""
    truncated, stream_0_frames = two_stream_truncated_faststart_mp4

    assert len(_probe(io.BytesIO(truncated), VideoIndexCreationMethod.FROM_HEADER, stream_idx=0)) == stream_0_frames
    with pytest.raises(
        InvalidFrameByteRangeError,
        match=r"Frame \d+ has byte range \[\d+, \d+\) outside media size \d+",
    ):
        _probe(io.BytesIO(truncated), VideoIndexCreationMethod.FROM_HEADER, stream_idx=1)


@pytest.mark.parametrize(
    "error_cls",
    [
        MissingTimeBaseError,
        InvalidVideoDimensionsError,
        NoValidPtsError,
        NoKeyframeError,
        DuplicatePtsError,
        NoVideoStreamError,
    ],
)
def test_video_index_errors_subclass_unindexable_video_error(error_cls: type[Exception]) -> None:
    """Each media refusal raised while indexing subclasses UnindexableVideoError."""
    assert issubclass(error_cls, UnindexableVideoError)


@pytest.mark.parametrize("selection", [{}, {"track_id": 1}], ids=["stream-position", "track-id"])
def test_open_video_container_refuses_a_source_without_video(selection: dict[str, int]) -> None:
    """A container holding only audio is refused as unindexable media, however the stream is selected."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as sink:
        audio = sink.add_stream("aac", rate=48_000)
        audio.layout = "mono"
        silence = av.AudioFrame.from_ndarray(np.zeros((1, 48_000), dtype=np.float32), format="fltp", layout="mono")
        silence.sample_rate = 48_000
        sink.mux(audio.encode(silence))
        sink.mux(audio.encode(None))
    buffer.seek(0)

    with pytest.raises(NoVideoStreamError, match="no video stream"), video.open_video_container(buffer, **selection):
        pytest.fail("a container without video was yielded")
