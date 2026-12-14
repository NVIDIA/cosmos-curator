# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video helpers borrow binary streams and preserve ownership through errors and retries."""

import io
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, BinaryIO, cast

import av
import numpy as np
import pytest

from cosmos_curator.sensors.containers import video
from cosmos_curator.sensors.containers.mp4 import probing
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
from cosmos_curator.sensors.containers.mp4.probing import HeaderIndexUnavailableError
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as fixtures

_OPERATIONS = [
    index_video,
    video.make_index_and_metadata,
    video.video_probe,
    video.resolve_auto_index_method_for_source,
]

_INDEX_BUILDERS = [
    pytest.param(video.make_index_and_metadata, id="make-index"),
    pytest.param(video.video_probe, id="video-probe"),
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


def _remux_mpeg4_part2(
    data: bytes,
    *,
    last_packet_duration_multiplier: int = 1,
    composition_offset: int = 0,
    movflags: str = "",
) -> bytes:
    """Remux packets while changing only the timing property named by the caller."""
    buffer = io.BytesIO()
    options = {"movflags": movflags} if movflags else {}
    with av.open(io.BytesIO(data)) as source, av.open(buffer, mode="w", format="mp4", options=options) as sink:
        source_stream = source.streams.video[0]
        target_stream = sink.add_stream_from_template(source_stream)
        packets = [packet for packet in source.demux(source_stream) if packet.dts is not None]
        for index, packet in enumerate(packets):
            if composition_offset:
                packet.pts = packet.dts + composition_offset
            if index == len(packets) - 1:
                packet.duration *= last_packet_duration_multiplier
            packet.stream = target_stream
            sink.mux(packet)
    return buffer.getvalue()


def _write_mpeg4_part2(path: Path, movflags: str, *, frame_count: int = 1200) -> bytes:
    """Write an MPEG-4 Part 2 fixture to *path* and return its bytes.

    ``global_sidx`` makes the muxer reopen its output by name, which the in-memory
    :func:`fixtures.mpeg4_part2_clip` cannot do.
    """
    with av.open(str(path), mode="w", format="mp4", options={"movflags": movflags}) as sink:
        stream = sink.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = 30
        frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), dtype=np.uint8), format="rgb24")
        for index in range(frame_count):
            encoded = frame.reformat(format="yuv420p")
            encoded.pts = index
            sink.mux(stream.encode(encoded))
        sink.mux(stream.encode(None))
    return path.read_bytes()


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


# Under AUTO, make_index_and_metadata builds from the header only after the resolver proved it complete, so it
# has no refused-read retry to test; video_probe keeps the case because its refusal handler also serves an
# explicit FROM_HEADER request.
@pytest.mark.parametrize(
    ("operation", "fallback"),
    [
        (video.make_index_and_metadata, "composition_offset"),
        (video.video_probe, "composition_offset"),
        (video.video_probe, "missing_header"),
    ],
)
def test_auto_fallback_rewinds_the_borrowed_stream(
    operation: Callable[..., Any], fallback: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A consumed probe or refused header read retries on the same open stream without dropping packets."""
    data = fixtures.CLIP.read_bytes()
    expected = operation(io.BytesIO(data), index_method=VideoIndexCreationMethod.FULL_DEMUX)
    if fallback == "composition_offset":
        original_probe = video._has_composition_offset

        def composition_offset(container: av.container.InputContainer, stream_idx: int) -> bool:
            original_probe(container, stream_idx)
            return True

        monkeypatch.setattr(video, "_has_composition_offset", composition_offset)
    else:

        def unavailable(*_args: object, **_kwargs: object) -> None:
            msg = "no header entries"
            raise HeaderIndexUnavailableError(msg)

        monkeypatch.setattr(video, "_get_video_index_from_header", unavailable)
        monkeypatch.setattr(probing, "_get_video_index_from_header", unavailable)

    stream = _BinaryStream(data)
    stream.seek(123)
    actual = operation(cast("BinaryIO", stream))
    if isinstance(expected, tuple):
        expected, actual = expected[0], actual[0]
    for field in ("offset", "size", "is_keyframe"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    assert not stream.closed


@pytest.mark.parametrize(
    "movflags",
    [
        "frag_keyframe+empty_moov+default_base_moof+dash",
        "frag_keyframe+empty_moov+default_base_moof+global_sidx",
    ],
    ids=["dash", "global-sidx"],
)
def test_auto_refuses_a_short_mov_mp4_header(tmp_path: Path, movflags: str) -> None:
    """AUTO refuses rather than full-demuxing a MOV/MP4 header that ends before its stream."""
    data = _write_mpeg4_part2(tmp_path / "source.mp4", movflags)
    with av.open(io.BytesIO(data)) as container:
        stream: Any = container.streams.video[0]
        # No B-frames, so only the short header index can make AUTO refuse.
        assert not stream.codec_context.has_b_frames
        assert 0 < len(stream.index_entries) < 1200

    with pytest.raises(HeaderIndexUnavailableError, match="ends before the stream"):
        video.make_index_and_metadata(io.BytesIO(data))
    with pytest.raises(HeaderIndexUnavailableError, match="ends before the stream"):
        video.resolve_auto_index_method_for_source(io.BytesIO(data))


def test_explicit_from_header_falls_back_after_the_completeness_seek() -> None:
    """Explicit FROM_HEADER seeks back before its default fallback full-demuxes the same container."""
    data = fixtures.mpeg4_part2_clip("dash", frame_count=1200, gop_size=30)
    full, _metadata = video.make_index_and_metadata(io.BytesIO(data), index_method=VideoIndexCreationMethod.FULL_DEMUX)

    fallback, _metadata = video.make_index_and_metadata(
        io.BytesIO(data), index_method=VideoIndexCreationMethod.FROM_HEADER
    )

    assert fallback == full
    assert fallback.last_display_sample_duration_ticks == Fraction(1, 24) / fallback.time_base


def test_auto_reads_the_complete_header_index_of_a_plain_fragmented_mp4() -> None:
    """A plain fragmented MP4 passes even though its declared frame count is zero."""
    data = fixtures.mpeg4_part2_clip(
        "frag_keyframe+empty_moov+default_base_moof",
        frame_count=120,
        gop_size=30,
    )
    with av.open(io.BytesIO(data)) as container:
        stream: Any = container.streams.video[0]
        assert stream.frames == 0

    assert video.resolve_auto_index_method_for_source(io.BytesIO(data)) is VideoIndexCreationMethod.FROM_HEADER


def test_fragmented_vfr_index_reports_last_display_sample_duration() -> None:
    """Keep the final display duration in stream ticks only when the index full-demuxes."""
    data = _remux_mpeg4_part2(
        fixtures.mpeg4_part2_clip(frame_count=4, gop_size=2),
        movflags="frag_keyframe+empty_moov+default_base_moof",
        last_packet_duration_multiplier=8,
    )
    buffer = io.BytesIO(data)

    full, _ = video.make_index_and_metadata(buffer, index_method=VideoIndexCreationMethod.FULL_DEMUX)
    header, _ = video.make_index_and_metadata(
        buffer, index_method=VideoIndexCreationMethod.FROM_HEADER, allow_header_fallback=False
    )

    assert len(fixtures.moof_rows(data)) > 1
    assert (full.display_pts_stream[-1] - full.display_pts_stream[-2]) * full.time_base == Fraction(1, 24)
    expected_ticks = Fraction(8, 24) / full.time_base
    assert full.last_display_sample_duration_ticks == expected_ticks
    assert header.last_display_sample_duration_ticks is None
    assert full == header
    assert full.with_timestamp_offset(1).last_display_sample_duration_ticks == expected_ticks


@pytest.mark.parametrize(
    ("last_duration", "all_discarded", "expected_ticks"),
    [
        pytest.param(20, False, 20, id="reordered"),
        pytest.param(0, False, None, id="zero-duration"),
        pytest.param(None, False, None, id="unknown-duration"),
        pytest.param(20, True, None, id="all-discarded"),
    ],
)
def test_full_demux_uses_duration_only_at_the_highest_display_pts(
    last_duration: int | None, expected_ticks: int | None, *, all_discarded: bool
) -> None:
    """Ignore discard and unindexable packets, and do not substitute an earlier duration."""
    packets = [
        SimpleNamespace(pts=0, pos=0, size=10, is_keyframe=True, is_discard=all_discarded, duration=7),
        SimpleNamespace(pts=30, pos=10, size=10, is_keyframe=False, is_discard=all_discarded, duration=last_duration),
        SimpleNamespace(pts=10, pos=20, size=10, is_keyframe=False, is_discard=all_discarded, duration=11),
        SimpleNamespace(pts=40, pos=30, size=10, is_keyframe=False, is_discard=True, duration=99),
        SimpleNamespace(pts=50, pos=None, size=10, is_keyframe=False, is_discard=False, duration=98),
        SimpleNamespace(pts=None, pos=40, size=10, is_keyframe=False, is_discard=False, duration=97),
    ]
    with av.open(str(fixtures.CLIP)) as source:
        container = SimpleNamespace(demux=lambda **_kwargs: iter(packets), format=source.format)
        index, _ = video._build_index_and_metadata(
            cast("av.container.InputContainer", container),
            source.streams.video[0],
            stream_idx=0,
            index_method=VideoIndexCreationMethod.FULL_DEMUX,
            allow_header_fallback=False,
        )

    assert index.last_display_sample_duration_ticks == expected_ticks


def test_auto_uses_the_last_indexed_packets_long_duration() -> None:
    """The last indexed packet's own duration completes the header coverage proof."""
    data = _remux_mpeg4_part2(
        fixtures.mpeg4_part2_clip(frame_count=24, gop_size=8),
        last_packet_duration_multiplier=8,
    )
    with av.open(io.BytesIO(data)) as container:
        stream: Any = container.streams.video[0]
        entries = list(stream.index_entries)
        nominal_duration = entries[-1].timestamp - entries[-2].timestamp
        container.seek(entries[-1].timestamp, stream=stream, any_frame=True, backward=True)
        last_packet = next(
            packet for packet in container.demux(stream) if packet.size and packet.dts == entries[-1].timestamp
        )
        assert last_packet.duration > nominal_duration

    assert video.resolve_auto_index_method_for_source(io.BytesIO(data)) is VideoIndexCreationMethod.FROM_HEADER


def test_auto_checks_ctts_before_a_short_header() -> None:
    """A short header with a ctts offset still selects FULL_DEMUX."""
    data = _remux_mpeg4_part2(
        fixtures.mpeg4_part2_clip(frame_count=600, gop_size=30),
        composition_offset=1024,
        movflags="frag_keyframe+empty_moov+default_base_moof+dash",
    )
    with av.open(io.BytesIO(data)) as container:
        stream: Any = container.streams.video[0]
        assert not stream.codec_context.has_b_frames
        assert 0 < len(stream.index_entries) < 600

    assert video.resolve_auto_index_method_for_source(io.BytesIO(data)) is VideoIndexCreationMethod.FULL_DEMUX


def test_auto_reads_the_header_index_of_a_classic_mp4() -> None:
    """A B-frame-free classic MP4 declares every sample, so AUTO keeps the header path."""
    data = fixtures.mpeg4_part2_clip()

    assert video.resolve_auto_index_method_for_source(io.BytesIO(data)) is VideoIndexCreationMethod.FROM_HEADER
    assert video.video_probe(io.BytesIO(data)).index_method is VideoIndexCreationMethod.FROM_HEADER


def test_auto_refuses_a_truncated_header_index_past_end_of_file(tmp_path: Path) -> None:
    """A complete-looking header index cannot name sample bytes beyond the borrowed source."""
    path = tmp_path / "faststart.mp4"
    with av.open(str(path), mode="w", format="mp4", options={"movflags": "faststart"}) as sink:
        stream = sink.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = 30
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
    truncated = data[: len(data) * 3 // 4]
    with av.open(io.BytesIO(truncated)) as container:
        stream: Any = container.streams.video[0]
        assert stream.frames == len(stream.index_entries)
        assert any(entry.pos + entry.size > len(truncated) for entry in stream.index_entries)

    with pytest.raises(InvalidFrameByteRangeError, match="outside media size"):
        video.make_index_and_metadata(io.BytesIO(truncated))


@pytest.mark.parametrize("operation", _INDEX_BUILDERS)
@pytest.mark.parametrize("index_method", [VideoIndexCreationMethod.AUTO, VideoIndexCreationMethod.FULL_DEMUX])
def test_mov_mp4_out_of_file_index_entries_are_refused(
    operation: Callable[..., object],
    index_method: VideoIndexCreationMethod,
    bframe_faststart_mp4: tuple[bytes, bytes],
) -> None:
    """Every index path refuses a MOV/MP4 header entry whose byte range extends past EOF."""
    _data, truncated = bframe_faststart_mp4

    with pytest.raises(
        InvalidFrameByteRangeError,
        match=r"Frame \d+ has byte range \[\d+, \d+\) outside media size \d+",
    ):
        operation(io.BytesIO(truncated), index_method=index_method)


# AUTO refuses this DASH header before any demux (test_auto_refuses_a_short_mov_mp4_header),
# so only FULL_DEMUX reaches the out-of-file entries that demux discovers.
@pytest.mark.parametrize("operation", _INDEX_BUILDERS)
def test_mov_mp4_demux_discovered_out_of_file_index_entries_are_refused(
    operation: Callable[..., object],
    dash_fragmented_mpeg4_mp4: bytes,
) -> None:
    """Refuse an out-of-file sample that a fragmented MP4 reveals only during demux."""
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
        operation(io.BytesIO(data), index_method=VideoIndexCreationMethod.FULL_DEMUX)


@pytest.mark.parametrize("operation", _INDEX_BUILDERS)
@pytest.mark.parametrize("index_method", list(VideoIndexCreationMethod))
def test_valid_mov_mp4_index_entries_are_accepted(
    operation: Callable[..., object],
    index_method: VideoIndexCreationMethod,
    bframe_faststart_mp4: tuple[bytes, bytes],
) -> None:
    """Every index path accepts the complete MOV/MP4 source."""
    data, _truncated = bframe_faststart_mp4

    operation(io.BytesIO(data), index_method=index_method)


def test_mov_mp4_byte_range_check_scopes_to_selected_stream(
    two_stream_truncated_faststart_mp4: tuple[bytes, int],
) -> None:
    """Only the selected MOV/MP4 video stream's index entries are checked against source size."""
    truncated, stream_0_frames = two_stream_truncated_faststart_mp4

    index, _metadata = video.make_index_and_metadata(
        io.BytesIO(truncated),
        stream_idx=0,
        index_method=VideoIndexCreationMethod.FROM_HEADER,
        allow_header_fallback=False,
    )
    assert len(index) == stream_0_frames

    with pytest.raises(
        InvalidFrameByteRangeError,
        match=r"Frame \d+ has byte range \[\d+, \d+\) outside media size \d+",
    ):
        video.make_index_and_metadata(
            io.BytesIO(truncated),
            stream_idx=1,
            index_method=VideoIndexCreationMethod.FROM_HEADER,
            allow_header_fallback=False,
        )


def test_auto_full_scans_avi_and_matches_demux_packet_ranges() -> None:
    """AVI packet offsets come from the demux scan rather than its incompatible header index."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="avi") as sink:
        stream = sink.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = 8
        frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), dtype=np.uint8), format="rgb24")
        for pts in range(48):
            encoded = frame.reformat(format="yuv420p")
            encoded.pts = pts
            sink.mux(stream.encode(encoded))
        sink.mux(stream.encode(None))
    data = buffer.getvalue()

    auto, _ = video.make_index_and_metadata(io.BytesIO(data))
    full, _ = video.make_index_and_metadata(io.BytesIO(data), index_method=VideoIndexCreationMethod.FULL_DEMUX)

    assert video.resolve_auto_index_method_for_source(io.BytesIO(data)) is VideoIndexCreationMethod.FULL_DEMUX
    assert auto == full


def test_indexed_bit_rate_includes_the_final_frame_period() -> None:
    """Measure all constant-rate frame periods, including the final frame's duration."""
    frame_count = 24
    frame_rate = 24
    data = fixtures.mpeg4_part2_clip(frame_count=frame_count, gop_size=8)

    index, metadata = video.make_index_and_metadata(
        io.BytesIO(data),
        index_method=VideoIndexCreationMethod.FULL_DEMUX,
    )

    expected_bit_rate_bps = int(int(index.size.sum()) * 8 / (frame_count / frame_rate))
    assert len(index) == frame_count
    assert metadata.bit_rate_bps == expected_bit_rate_bps


def test_indexed_bit_rate_uses_the_final_variable_frame_period() -> None:
    """Use the final observed spacing when variable cadence makes it differ from the mean."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as sink:
        stream = sink.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = 8
        frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), dtype=np.uint8), format="rgb24")
        for pts in (0, 1, 3, 7):
            encoded = frame.reformat(format="yuv420p")
            encoded.pts = pts
            sink.mux(stream.encode(encoded))
        sink.mux(stream.encode(None))

    index, metadata = video.make_index_and_metadata(
        io.BytesIO(buffer.getvalue()),
        index_method=VideoIndexCreationMethod.FULL_DEMUX,
    )

    spacings_ns = np.diff(index.pts_ns)
    assert int(spacings_ns[-1]) != int(spacings_ns.mean())
    duration_ns = int(index.pts_ns[-1] - index.pts_ns[0] + spacings_ns[-1])
    expected_bit_rate_bps = int(int(index.size.sum()) * 8 / (duration_ns / 1_000_000_000))
    assert metadata.bit_rate_bps == expected_bit_rate_bps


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


class _NoDemuxContainer:
    """Stub container that fails the test if packet demuxing is attempted."""

    def demux(self, **_kwargs: object) -> object:
        pytest.fail("demux must not be called")


def test_build_index_refuses_missing_time_base() -> None:
    """A video stream without a time base is refused before reading any packets."""
    fake_stream = SimpleNamespace(time_base=None, width=64, height=48)

    with pytest.raises(MissingTimeBaseError, match="Time base is None for video stream 2"):
        video._build_index_and_metadata(
            cast("Any", _NoDemuxContainer()),
            cast("Any", fake_stream),
            stream_idx=2,
            index_method=VideoIndexCreationMethod.FULL_DEMUX,
            allow_header_fallback=True,
        )


@pytest.mark.parametrize(("width", "height"), [(0, 48), (64, 0), (-1, 48), (64, -1)])
def test_build_index_refuses_non_positive_dimensions(width: int, height: int) -> None:
    """A video stream declaring width or height <= 0 is refused before reading any packets."""
    fake_stream = SimpleNamespace(time_base=Fraction(1, 24), width=width, height=height)

    with pytest.raises(
        InvalidVideoDimensionsError,
        match=rf"video stream 1.*width={width}.*height={height}",
    ):
        video._build_index_and_metadata(
            cast("Any", _NoDemuxContainer()),
            cast("Any", fake_stream),
            stream_idx=1,
            index_method=VideoIndexCreationMethod.FULL_DEMUX,
            allow_header_fallback=True,
        )


def test_make_index_refuses_no_valid_pts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stream whose packets carry no valid PTS raises NoValidPtsError."""
    data = fixtures.CLIP.read_bytes()
    monkeypatch.setattr(video, "_get_video_index_full_demux", lambda _c, _idx: ([], [], [], [], [], None))

    with pytest.raises(NoValidPtsError, match="video stream 0 contains no packets with valid PTS"):
        video.make_index_and_metadata(io.BytesIO(data), index_method=VideoIndexCreationMethod.FULL_DEMUX)


def test_make_index_refuses_no_keyframes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stream with valid PTS packets but no keyframes raises NoKeyframeError."""
    data = fixtures.CLIP.read_bytes()
    monkeypatch.setattr(
        video,
        "_get_video_index_full_demux",
        lambda _c, _idx: ([0, 100], [100, 100], [0, 1], [False, False], [False, False], None),
    )

    with pytest.raises(NoKeyframeError, match="video stream 0 contains no keyframes"):
        video.make_index_and_metadata(io.BytesIO(data), index_method=VideoIndexCreationMethod.FULL_DEMUX)


def test_make_index_refuses_duplicate_pts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stream with repeated presentation timestamps raises DuplicatePtsError with stream and repeat count."""
    data = fixtures.CLIP.read_bytes()
    monkeypatch.setattr(
        video,
        "_get_video_index_full_demux",
        lambda _c, _idx: (
            [0, 100, 200, 300, 400],
            [100, 100, 100, 100, 100],
            [10, 0, 10, 20, 10],
            [True, False, False, False, False],
            [False, False, False, False, False],
            None,
        ),
    )

    with pytest.raises(DuplicatePtsError, match=r"video stream 0.*2 packets"):
        video.make_index_and_metadata(io.BytesIO(data), index_method=VideoIndexCreationMethod.FULL_DEMUX)
