# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build sensor indexes directly from MP4 sources without extracted artifacts."""

import functools
import io
import struct
from collections.abc import Callable
from unittest.mock import Mock

import av
import numpy as np
import pytest

from cosmos_curator.sensors.containers.mp4 import indexing
from cosmos_curator.sensors.containers.mp4.box_primitives import (
    MAX_FTYP_BYTES,
    BoxNotFoundError,
    BoxTooLargeError,
    MalformedBoxHeaderError,
)
from cosmos_curator.sensors.containers.mp4.indexing import Mp4Indexer, index_video, read_box_index
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.containers.mp4.probing import probe_open_video_stream
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as real_mp4


@pytest.mark.parametrize("indexer", list(Mp4Indexer))
@pytest.mark.parametrize("fragmented", [False, True])
def test_index_video_reads_sources_without_box_artifacts(indexer: Mp4Indexer, *, fragmented: bool) -> None:
    """Both backends produce usable indexes for regular and fragmented videos, with the source's moov."""
    data = real_mp4.fragmented_clip() if fragmented else real_mp4.CLIP.read_bytes()
    video = index_video(io.BytesIO(data), indexer=indexer)
    expected = real_mp4.source_probe(data)
    assert video.metadata.frame_count == len(video.frame_index) == len(expected)
    assert video.metadata.codec_name == expected.codec_name
    assert (video.metadata.width, video.metadata.height) == (expected.width, expected.height)
    np.testing.assert_array_equal(video.frame_index.offset, expected.offset)
    np.testing.assert_array_equal(video.frame_index.size, expected.size)
    np.testing.assert_array_equal(video.frame_index.dts_ticks, expected.dts)
    assert video.moov_bytes == real_mp4.moov_box(data)


@pytest.mark.parametrize("indexer", list(Mp4Indexer))
@pytest.mark.parametrize("fragmented", [False, True])
@pytest.mark.parametrize("with_ftyp", [True, False])
def test_index_video_records_the_leading_ftyp(indexer: Mp4Indexer, *, fragmented: bool, with_ftyp: bool) -> None:
    """Both backends keep the source's ftyp verbatim, and record none for a source without one."""
    data = bytearray(real_mp4.fragmented_clip() if fragmented else real_mp4.CLIP.read_bytes())
    assert data[4:8] == b"ftyp"
    ftyp = bytes(data[: struct.unpack_from(">I", data)[0]])
    if not with_ftyp:
        data[4:8] = b"free"
    assert index_video(io.BytesIO(bytes(data)), indexer=indexer).metadata.ftyp_bytes == (ftyp if with_ftyp else None)


def test_index_video_refuses_an_oversized_ftyp() -> None:
    """An in-bounds ftyp declaring more than the limit is refused rather than read into memory."""
    size = MAX_FTYP_BYTES + 1
    data = struct.pack(">I4s", size, b"ftyp") + bytes(size - 8) + real_mp4.CLIP.read_bytes()

    with pytest.raises(BoxTooLargeError, match=f"declares {size} bytes"):
        index_video(io.BytesIO(data))


@pytest.mark.parametrize("indexer", list(Mp4Indexer))
def test_index_video_preserves_composition_offsets_and_edits(indexer: Mp4Indexer) -> None:
    """Both backends retain composition offsets and the distinction between media and edited PTS."""
    video = index_video(io.BytesIO(real_mp4.BFRAME_CLIP.read_bytes()), indexer=indexer)
    frame_index = video.frame_index
    assert video.metadata.elst_bytes is not None
    assert frame_index.composition_offset_ns is not None
    assert np.all(np.diff(frame_index.pts_ns[frame_index.pts_sort_order]) > 0)
    assert frame_index.edited_pts_ns[0] != frame_index.pts_ns[0]


def test_index_video_keeps_the_borrowed_stream_open_and_uses_absolute_offsets() -> None:
    """Indexing starts at the file origin even when a borrowed handle was already read."""
    stream = io.BytesIO(real_mp4.CLIP.read_bytes())
    stream.seek(123)
    video = index_video(stream)
    assert not stream.closed
    assert video.metadata.frame_count == len(video.frame_index) == 240


def test_pyav_indexing_selects_the_same_video_stream_as_the_decoder() -> None:
    """The requested stream position takes precedence over libav's preferred stream."""
    data = real_mp4.mjpeg_then_h264_clip()
    first = index_video(io.BytesIO(data), stream_idx=0)
    second = index_video(io.BytesIO(data), stream_idx=1)
    assert first.metadata.codec_name == "mjpeg"
    assert len(first.frame_index) == 30
    assert second.metadata.codec_name == "h264"
    assert len(second.frame_index) == 240


@pytest.mark.parametrize("indexer", list(Mp4Indexer))
def test_index_video_rejects_a_source_without_moov(indexer: Mp4Indexer) -> None:
    """A missing required box is reported by both backends."""
    with pytest.raises(BoxNotFoundError, match="moov"):
        index_video(io.BytesIO(struct.pack(">I4s", 8, b"free")), indexer=indexer)


def test_index_video_rejects_a_box_extending_beyond_the_source() -> None:
    """Source bounds are checked before a declared box size is read."""
    with pytest.raises(MalformedBoxHeaderError, match="past"):
        index_video(io.BytesIO(struct.pack(">I4s", 1000, b"moov")))


@pytest.mark.parametrize(
    "index",
    [index_video, functools.partial(read_box_index, apply_edit_list=True)],
    ids=["index-video", "read-box-index-applying-edits"],
)
def test_indexing_seeks_past_source_media_payloads(
    monkeypatch: pytest.MonkeyPatch, index: Callable[..., object]
) -> None:
    """Source reads contain box metadata and header probes rather than compressed media."""
    source_bytes = real_mp4.CLIP.read_bytes()
    stream = io.BytesIO(source_bytes)
    original_read = stream.read
    bytes_read = 0

    def read(size: int = -1) -> bytes:
        nonlocal bytes_read
        data = original_read(size)
        bytes_read += len(data)
        return data

    monkeypatch.setattr(stream, "read", read)
    index(stream)
    assert bytes_read < len(source_bytes) // 100


def _decoder_probe(data: bytes) -> VideoProbe:
    """Return libav's full demux of the whole of *data*, with the edit list applied as a decode applies it."""
    with av.open(io.BytesIO(data)) as container:
        return probe_open_video_stream(container, 0, VideoIndexCreationMethod.FULL_DEMUX)


def _fragmented_lead_in_clip() -> bytes:
    return real_mp4.with_edit(
        real_mp4.lead_in_clip("frag_keyframe+empty_moov+default_base_moof"),
        segment_duration=646,
        media_time=12 * real_mp4.CLIP_FRAME_TICKS,
    )


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(real_mp4.CLIP.read_bytes, id="ordinary"),
        pytest.param(real_mp4.BFRAME_CLIP.read_bytes, id="bframes-priming-edit"),
        pytest.param(real_mp4.empty_edit_clip, id="empty-edit-then-media-edit"),
        pytest.param(real_mp4.lead_in_clip, id="trimmed-between-keyframes"),
        pytest.param(
            lambda: real_mp4.with_edit(
                real_mp4.lead_in_clip(), segment_duration=100_000, media_time=12 * real_mp4.CLIP_FRAME_TICKS + 200
            ),
            id="edit-mid-frame",
        ),
        pytest.param(
            lambda: real_mp4.with_edit(real_mp4.lead_in_clip(), segment_duration=646), id="segment-ends-early"
        ),
        pytest.param(lambda: real_mp4.with_edit(real_mp4.lead_in_clip(), segment_duration=0), id="zero-length-segment"),
        pytest.param(real_mp4.fragmented_clip, id="fragmented"),
        pytest.param(real_mp4.gop_fragmented_clip, id="fragmented-bframes"),
        pytest.param(_fragmented_lead_in_clip, id="fragmented-edit"),
        pytest.param(real_mp4.moov_and_fragments_clip, id="moov-and-fragments"),
        pytest.param(real_mp4.edited_moov_and_fragments_clip, id="moov-and-fragments-edit"),
        pytest.param(real_mp4.sidx_moov_and_fragments_clip, id="moov-and-fragments-global-sidx"),
        pytest.param(
            lambda: real_mp4.with_edit(real_mp4.mvex_without_fragments_clip(), segment_duration=646),
            id="mvex-without-fragments",
        ),
        pytest.param(lambda: real_mp4.mpeg4_part2_clip(max_b_frames=2), id="mpeg4-part2"),
        pytest.param(real_mp4.audio_then_two_video_tracks_clip, id="audio-track-first"),
    ],
)
def test_read_box_index_applying_edits_matches_a_full_demux_of_the_source(build: Callable[[], bytes]) -> None:
    """From the boxes alone, every packet's timestamps, byte range, and flags are those demuxed from the source."""
    data = build()
    expected = _decoder_probe(data)

    probe = read_box_index(io.BytesIO(data), apply_edit_list=True).probe

    for name in ("dts", "offset", "size", "is_keyframe", "is_discard"):
        np.testing.assert_array_equal(getattr(probe, name), getattr(expected, name), err_msg=name)
    np.testing.assert_array_equal(
        probe.dts if probe.composition_offset is None else probe.dts + probe.composition_offset,
        expected.dts if expected.composition_offset is None else expected.dts + expected.composition_offset,
    )
    assert (probe.time_base, probe.codec_name, probe.width, probe.height) == (
        expected.time_base,
        expected.codec_name,
        expected.width,
        expected.height,
    )


def test_applying_edits_can_omit_stored_samples() -> None:
    """An all-intra track's edit leaves out the samples before it rather than marking them discarded."""
    data = real_mp4.mpeg4_part2_clip(gop_size=1)
    stored = read_box_index(io.BytesIO(data)).probe
    edited_data = real_mp4.with_edit(data, segment_duration=1_000_000, media_time=int(stored.dts[8]))

    assert len(read_box_index(io.BytesIO(edited_data)).probe) == len(stored) == 24
    edited = read_box_index(io.BytesIO(edited_data), apply_edit_list=True).probe
    np.testing.assert_array_equal(edited.offset, stored.offset[8:])
    assert not edited.is_discard.any()


def test_custom_indexing_refuses_ambiguous_video_stream_selection() -> None:
    """The custom parser cannot silently index a different track from the decoder."""
    with pytest.raises(ValueError, match="exactly one video track"):
        index_video(io.BytesIO(real_mp4.mjpeg_then_h264_clip()), indexer=Mp4Indexer.CUSTOM)


def test_pyav_indexing_reads_fragmented_bframe_video() -> None:
    """The default backend reads fragment composition offsets outside the custom parser's profile."""
    video = index_video(io.BytesIO(real_mp4.gop_fragmented_clip()))
    assert video.metadata.frame_count == len(video.frame_index) == 240
    assert video.frame_index.composition_offset_ticks is not None


@pytest.mark.parametrize("fragmented", [False, True])
def test_custom_indexing_passes_actual_source_size(*, fragmented: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both custom paths receive the real stream size, not a box-declared length."""
    data = real_mp4.fragmented_clip() if fragmented else real_mp4.CLIP.read_bytes()
    parser_name = "parse_fragment_table" if fragmented else "parse_video_track"
    parser = Mock(wraps=getattr(indexing, parser_name))
    monkeypatch.setattr(indexing, parser_name, parser)
    assert len(index_video(io.BytesIO(data), indexer=Mp4Indexer.CUSTOM).frame_index) == 240
    assert parser.call_args.kwargs["file_size"] == len(data)
