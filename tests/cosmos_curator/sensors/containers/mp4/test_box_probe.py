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
"""Tests for indexing a video with PyAV from its extracted boxes, compared with PyAV on the whole file."""

import io
import struct
import tracemalloc
from collections.abc import Callable
from unittest.mock import Mock

import attrs
import av
import numpy as np
import pytest
from av.container import InputContainer

from cosmos_curator.sensors.containers.mp4 import box_probe
from cosmos_curator.sensors.containers.mp4.box_primitives import (
    BoxNotFoundError,
    MalformedBoxHeaderError,
    find_all_boxes,
    find_box,
    find_box_bytes,
    iter_child_boxes,
)
from cosmos_curator.sensors.containers.mp4.box_probe import (
    BoxProbeMismatchError,
    BoxProbeReadError,
    UnsupportedTimescaleError,
    index_from_boxes,
)
from cosmos_curator.sensors.containers.mp4.fragment_table import CompositionOffsetUnsupportedError
from cosmos_curator.sensors.containers.mp4.index import Mp4Metadata
from cosmos_curator.sensors.containers.mp4.moov import parse_video_track
from cosmos_curator.sensors.containers.mp4.moov_track import EmptySampleTableError
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.containers.mp4.probing import (
    HeaderIndexUnavailableError,
    IncompletePacketError,
    probe_open_video_stream,
)
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from tests.cosmos_curator.sensors.containers.mp4 import _box_fixtures as bf
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as real_mp4

_PER_SAMPLE_FIELDS = ("dts", "composition_offset", "is_keyframe", "offset", "size", "duration", "is_discard")


def _clip_bytes() -> list[tuple[str, bytes]]:
    gop_fragmented = real_mp4.gop_fragmented_clip()
    return [
        *((clip.name, clip.read_bytes()) for clip in real_mp4.REAL_CLIPS),
        ("one moof per frame", real_mp4.fragmented_clip()),
        ("one moof per keyframe interval", gop_fragmented),
        ("negative fragment offsets", real_mp4.lower_fragment_composition_offsets(gop_fragmented, 15000)),
        ("samples in moov beside fragments", real_mp4.moov_and_fragments_clip()),
    ]


_CLIPS = _clip_bytes()


def _boxes(data: bytes) -> tuple[int, bytes, list[tuple[int, bytes]]]:
    return len(data), real_mp4.moov_box(data), real_mp4.moof_rows(data)


def _probe(file_size: int, moov_bytes: bytes, moof_rows: list[tuple[int, bytes]] | None = None) -> VideoProbe:
    return index_from_boxes(file_size, moov_bytes, moof_rows or ()).probe


def _assert_same_samples(actual: VideoProbe, expected: VideoProbe) -> None:
    for name in _PER_SAMPLE_FIELDS:
        actual_values, expected_values = getattr(actual, name), getattr(expected, name)
        if expected_values is None:
            assert actual_values is None, name
        else:
            np.testing.assert_array_equal(actual_values, expected_values, err_msg=name)
    assert actual.time_base == expected.time_base
    assert actual.extradata == expected.extradata


@pytest.mark.parametrize(("name", "data"), _CLIPS, ids=[name for name, _ in _CLIPS])
def test_index_from_boxes_reads_the_samples_a_full_demux_of_the_source_reads(name: str, data: bytes) -> None:
    """The boxes alone index every sample as the whole file does: media bytes never enter the index."""
    del name
    from_source = real_mp4.source_probe(data)

    _assert_same_samples(_probe(*_boxes(data)), from_source)


@pytest.mark.parametrize(
    "movflags", ["", "frag_keyframe+empty_moov+default_base_moof"], ids=["nonfragmented", "fragmented"]
)
def test_index_from_boxes_takes_an_mpeg4_part2_frame_size_from_the_sample_entry(movflags: str) -> None:
    """Libav learns an ``mp4v`` frame size only from frame data, which the boxes lack; ``stsd`` states it."""
    data = real_mp4.mpeg4_part2_clip(movflags)
    from_source = real_mp4.source_probe(data)

    index = index_from_boxes(*_boxes(data))

    assert index.metadata.codec_name == "mpeg4"
    assert (index.probe.width, index.probe.height) == (from_source.width, from_source.height)
    assert (index.metadata.width, index.metadata.height) == (from_source.width, from_source.height)
    _assert_same_samples(index.probe, from_source)


def test_index_from_boxes_publishes_libavs_timestamps_for_negative_ctts() -> None:
    """Libav lowers every decode time by the most negative ``ctts`` offset; the index keeps libav's values.

    Presentation times are unchanged, so the published offsets are the stored ones raised by that shift.
    """
    ctts_entries = [(1, 1024), (1, -512), (1, 0), (2, 512)]
    moov = bf.synthetic_moov(frame_count=5, keyframe_index=0, ctts_offset=None, ctts_entries=ctts_entries)
    data = bf.synthetic_nonfragmented_mp4(moov, frame_count=5)
    stored_dts = parse_video_track(moov).dts_ticks
    stored_offsets = np.repeat([offset for _count, offset in ctts_entries], [count for count, _ in ctts_entries])

    probe = _probe(len(data), moov)

    assert probe.composition_offset is not None
    np.testing.assert_array_equal(probe.dts, stored_dts - 512)
    np.testing.assert_array_equal(probe.composition_offset, stored_offsets + 512)


def test_index_from_boxes_reads_fragments_the_box_walker_refuses() -> None:
    """B-frame composition offsets in fragments are outside the walker's profile but within libav's."""
    data = real_mp4.gop_fragmented_clip()
    with pytest.raises(CompositionOffsetUnsupportedError):
        real_mp4.walker_track(data)

    probe = _probe(*_boxes(data))

    assert len(real_mp4.moof_rows(data)) < len(probe)
    assert probe.composition_offset is not None


@pytest.mark.parametrize("stream_idx", [-1, 1])
def test_index_from_boxes_rejects_out_of_range_video_streams(stream_idx: int) -> None:
    """Explicit stream positions must identify a video stream without Python's negative indexing."""
    with pytest.raises(BoxNotFoundError, match=f"video stream index {stream_idx} is out of range"):
        index_from_boxes(*_boxes(real_mp4.CLIP.read_bytes()), stream_idx=stream_idx)


def test_index_from_boxes_indexes_the_video_stream_libav_ranks_best() -> None:
    """With two video tracks, the index and its metadata are those of libav's best stream."""
    data = real_mp4.mjpeg_then_h264_clip()
    with av.open(io.BytesIO(data)) as container:
        best = container.streams.best("video")
        assert best is not None
        position = [stream.index for stream in container.streams.video].index(best.index)
    from_source = real_mp4.source_probe(data, stream_idx=position)

    index = index_from_boxes(*_boxes(data))

    _assert_same_samples(index.probe, from_source)
    assert index.metadata.codec_name == from_source.codec_name


@pytest.mark.parametrize(
    "data",
    [*(clip.read_bytes() for clip in real_mp4.REAL_CLIPS), real_mp4.fragmented_clip()],
    ids=[*(clip.name for clip in real_mp4.REAL_CLIPS), "one moof per frame"],
)
def test_index_from_boxes_metadata_agrees_with_the_box_walker_on_fields_libav_reports(data: bytes) -> None:
    """Decoder setup, time base, counts, rates, duration, and the copied ``elst`` match the walker's."""
    index_metadata = attrs.asdict(index_from_boxes(*_boxes(data)).metadata)
    walker_metadata = attrs.asdict(Mp4Metadata.from_video_track(real_mp4.walker_track(data), ftyp_bytes=None))

    reported = {name for name, value in index_metadata.items() if value is not None} - {"encoder_tag"}
    assert {"codec_name", "extradata", "time_base_den", "duration_ns", "bit_rate_bps"} <= reported
    assert {name: index_metadata[name] for name in reported} == {name: walker_metadata[name] for name in reported}


def test_index_from_boxes_duration_takes_libavs_estimate_for_a_final_sample_stored_with_none() -> None:
    """Libav fills in a zero final duration from the previous sample's; the walker keeps the zero."""
    data = bytearray(real_mp4.fragmented_clip())
    moof_start, moof = real_mp4.moof_rows(bytes(data))[-1]
    tfhd_start, _tfhd_end = find_box(moof, ("moof", "traf", "tfhd"), 0, len(moof))
    flags = int.from_bytes(moof[tfhd_start + 1 : tfhd_start + 4], "big")
    assert flags & 0x08  # default-sample-duration-present
    duration_at = tfhd_start + 8 + (8 if flags & 0x01 else 0) + (4 if flags & 0x02 else 0)
    struct.pack_into(">I", data, moof_start + duration_at, 0)
    data = bytes(data)

    index = index_from_boxes(*_boxes(data))
    walker = real_mp4.walker_track(data)

    dts = index.probe.dts
    assert index.probe.duration is not None
    assert index.probe.duration[-1] == dts[-1] - dts[-2] > 0
    assert walker.duration == dts[-1] - dts[0]
    assert index.metadata.duration_ns == int((dts[-1] - dts[0] + dts[-1] - dts[-2]) * index.probe.time_base * 10**9)
    assert index.metadata.duration_ns > Mp4Metadata.from_video_track(walker, ftyp_bytes=None).duration_ns


@pytest.mark.parametrize("swap", [False, True], ids=["mjpeg trak first", "h264 trak first"])
def test_index_from_boxes_copies_the_edit_list_of_the_trak_it_indexes(*, swap: bool) -> None:
    """``elst`` comes from the trak whose track ID libav's selected stream reports, wherever it sits."""
    data = real_mp4.mjpeg_then_h264_clip()
    moov = real_mp4.moov_box(data)
    traks = find_all_boxes(moov, "trak", 8, len(moov))
    mjpeg_edit_list, h264_edit_list = (
        find_box_bytes(moov, "elst", *find_box(moov, ("edts",), start, end)) for start, end in traks
    )
    assert mjpeg_edit_list != h264_edit_list
    if swap:
        (first_start, first_end), (second_start, second_end) = ((start - 8, end) for start, end in traks)
        moov = (
            moov[:first_start]
            + moov[second_start:second_end]
            + moov[first_end:second_start]
            + moov[first_start:first_end]
            + moov[second_end:]
        )

    index = index_from_boxes(len(data), moov, real_mp4.moof_rows(data))

    assert index.metadata.codec_name == "mjpeg"
    assert index.metadata.elst_bytes == mjpeg_edit_list


def test_index_from_boxes_reports_the_streams_encoder_tag() -> None:
    """Libav exposes the sample entry's compressor name as the stream's ``encoder``."""
    data = real_mp4.CLIP.read_bytes()
    with av.open(io.BytesIO(data)) as container:
        encoder = container.streams.video[0].metadata["encoder"]

    assert index_from_boxes(*_boxes(data)).metadata.encoder_tag == encoder


def test_index_from_boxes_refuses_a_moov_with_no_video_stream() -> None:
    """With no video stream to index, the boxes cannot describe the video."""
    moov = bf.pack_box("moov", bf.mvhd_box())

    with pytest.raises(BoxNotFoundError, match="no video stream"):
        index_from_boxes(len(moov) + 64, moov)


def test_index_from_boxes_refuses_a_track_id_several_traks_share() -> None:
    """Libav's stream cannot be told apart from the other trak, whose edit list would shift its times."""
    data = real_mp4.mjpeg_then_h264_clip()
    moov = bytearray(real_mp4.moov_box(data))
    for trak_start, trak_end in find_all_boxes(moov, "trak", 8, len(moov)):
        tkhd_start, _tkhd_end = find_box(moov, ("tkhd",), trak_start, trak_end)
        struct.pack_into(">I", moov, tkhd_start + (20 if moov[tkhd_start] == 1 else 12), 7)

    with pytest.raises(BoxProbeMismatchError, match="2 traks share that track ID"):
        index_from_boxes(len(data), bytes(moov), real_mp4.moof_rows(data))


@pytest.mark.parametrize("apply_edit_list", [False, True])
def test_index_from_boxes_refuses_track_id_zero(apply_edit_list: bool) -> None:  # noqa: FBT001
    """MP4 forbids track ID 0, so it is refused as unindexable media rather than failing metadata validation."""
    data = real_mp4.CLIP.read_bytes()
    moov = bytearray(real_mp4.moov_box(data))
    for trak_start, trak_end in find_all_boxes(moov, "trak", 8, len(moov)):
        tkhd_start, _tkhd_end = find_box(moov, ("tkhd",), trak_start, trak_end)
        struct.pack_into(">I", moov, tkhd_start + (20 if moov[tkhd_start] == 1 else 12), 0)

    with pytest.raises(BoxProbeMismatchError, match="track ID 0"):
        index_from_boxes(len(data), bytes(moov), apply_edit_list=apply_edit_list)


def test_trak_boxes_refuses_a_track_id_no_trak_declares() -> None:
    """Another trak's timescale or edit list would misdescribe this stream's ticks."""
    moov = real_mp4.moov_box(real_mp4.CLIP.read_bytes())

    with pytest.raises(BoxProbeMismatchError, match="no trak has that track ID"):
        box_probe._trak_boxes(moov, 99)


_ENTRY_FIELDS = bf.visual_sample_entry_fields(320, 240)


def _trak_content(sample_entry: bytes) -> bytes:
    stbl = bf.pack_box("stbl", bf.stsd_box(sample_entry) + bf.pack_box("free", bytes(64)))
    return bf.pack_box("mdia", bf.pack_box("minf", stbl))


def test_sample_entry_frame_size_reads_a_32_bit_sized_entry() -> None:
    """Width and height sit at fixed offsets in a VisualSampleEntry."""
    trak_content = _trak_content(bf.pack_box("mp4v", _ENTRY_FIELDS))

    assert box_probe._sample_entry_frame_size(trak_content, 0, len(trak_content)) == (320, 240)


@pytest.mark.parametrize(
    "sample_entry",
    [
        pytest.param(struct.pack(">I", 0) + b"mp4v" + _ENTRY_FIELDS, id="to-end size"),
        pytest.param(bf.pack_extended_box("mp4v", _ENTRY_FIELDS), id="64-bit size"),
        pytest.param(struct.pack(">I", 8 + len(_ENTRY_FIELDS) + 1) + b"mp4v" + _ENTRY_FIELDS, id="past stsd"),
        pytest.param(bf.pack_box("mp4v", _ENTRY_FIELDS[:-1]), id="short fields"),
    ],
)
def test_sample_entry_frame_size_refuses_fields_outside_the_sample_entry(sample_entry: bytes) -> None:
    """Only a 32-bit-sized entry within stsd holding its fixed fields has a size; libav refuses the others."""
    trak_content = _trak_content(sample_entry)

    with pytest.raises(MalformedBoxHeaderError):
        box_probe._sample_entry_frame_size(trak_content, 0, len(trak_content))


def test_sample_entry_frame_size_reports_a_moov_that_ends_mid_header_as_malformed() -> None:
    """The lookup runs after the trak's own parse, so a truncated header still needs the unindexable error."""
    trak_content = bf.pack_box("mdia", bf.pack_box("minf", bf.pack_box("stbl", struct.pack(">I", 1) + b"stsd")))

    with pytest.raises(MalformedBoxHeaderError, match="ran out mid-parse"):
        box_probe._sample_entry_frame_size(trak_content, 0, len(trak_content))


@pytest.mark.parametrize(
    "movflags", ["", "frag_keyframe+empty_moov+default_base_moof"], ids=["nonfragmented", "fragmented"]
)
def test_index_from_boxes_refuses_a_short_mpeg4_part2_sample_entry(movflags: str) -> None:
    """Libav reports no ``mp4v`` frame size, and an entry too short for its fixed fields cannot supply one."""
    data = bytearray(real_mp4.mpeg4_part2_clip(movflags))
    struct.pack_into(">I", data, data.index(b"stsd") + 12, 8 + len(_ENTRY_FIELDS) - 1)

    with pytest.raises(MalformedBoxHeaderError, match="fewer than VisualSampleEntry's"):
        index_from_boxes(*_boxes(bytes(data)))


def test_index_from_boxes_reads_no_sample_entry_when_libav_reports_a_frame_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sample entry only stands in for a frame size libav lacks, so a malformed one cannot fail the rest."""
    monkeypatch.setattr(box_probe, "read_visual_sample_entry", Mock(side_effect=MalformedBoxHeaderError("unread")))

    index = index_from_boxes(*_boxes(real_mp4.CLIP.read_bytes()))

    assert (index.probe.width, index.probe.height) == (854, 480)


@pytest.mark.parametrize("timescale", [0, 0x90000000], ids=["zero", "above int32"])
def test_index_from_boxes_refuses_a_timescale_libav_replaces_with_one(timescale: int) -> None:
    """Libav labels such ticks 1/1 without rescaling them, so no time base describes them."""
    moov = bf.synthetic_moov(frame_count=3, keyframe_index=0, ctts_offset=None, timescale=timescale)
    data = bf.synthetic_nonfragmented_mp4(moov, frame_count=3)

    with pytest.raises(UnsupportedTimescaleError, match=f"mdhd timescale {timescale} is one libav replaces"):
        _probe(len(data), moov)


def test_index_from_boxes_indexes_a_timescale_of_one() -> None:
    """A real timescale of 1 is the 1/1 time base libav also reports for the ones it replaces."""
    moov = bf.synthetic_moov(frame_count=3, keyframe_index=0, ctts_offset=None, timescale=1)
    data = bf.synthetic_nonfragmented_mp4(moov, frame_count=3)

    index = index_from_boxes(len(data), moov)

    assert (index.metadata.time_base_num, index.metadata.time_base_den) == (1, 1)
    np.testing.assert_array_equal(index.probe.dts, parse_video_track(moov).dts_ticks)


@pytest.mark.parametrize("with_ftyp", [True, False])
def test_index_from_boxes_reads_the_brand_libav_reads_from_the_source(
    monkeypatch: pytest.MonkeyPatch, *, with_ftyp: bool
) -> None:
    """A supplied ftyp is laid out for libav and recorded verbatim; without one libav reads no brand."""
    data = real_mp4.CLIP.read_bytes()
    ftyp = data[: struct.unpack_from(">I", data)[0]]
    open_container = av.open
    brands: list[str | None] = []

    def recording_open(*args: object, **kwargs: object) -> object:
        container = open_container(*args, **kwargs)
        brands.append(container.metadata.get("major_brand"))
        return container

    monkeypatch.setattr(av, "open", recording_open)
    index = index_from_boxes(len(data), real_mp4.moov_box(data), ftyp_bytes=ftyp if with_ftyp else None)

    with open_container(io.BytesIO(data)) as source:
        assert brands == [source.metadata["major_brand"] if with_ftyp else None]
    assert index.metadata.ftyp_bytes == (ftyp if with_ftyp else None)


def test_index_from_boxes_takes_sync_flags_from_the_header_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """A demux of zero-filled media is not trusted for keyframes, so a missing header index is refused."""

    def no_header_index(
        container: InputContainer,
        stream_idx: int,
        index_method: VideoIndexCreationMethod,
        *,
        require_complete_header: bool = True,
    ) -> VideoProbe:
        if index_method is VideoIndexCreationMethod.FROM_HEADER:
            msg = "stream does not expose header index entries"
            raise HeaderIndexUnavailableError(msg)
        return probe_open_video_stream(
            container, stream_idx, index_method, require_complete_header=require_complete_header
        )

    monkeypatch.setattr(box_probe, "probe_open_video_stream", no_header_index)

    with pytest.raises(BoxProbeMismatchError, match="no header index"):
        _probe(*_boxes(real_mp4.CLIP.read_bytes()))


def test_index_from_boxes_opens_the_boxes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Libav parses every ``moof`` while opening, so stream selection, header index, and demux share one open."""
    counting_open = Mock(wraps=av.open)
    monkeypatch.setattr(av, "open", counting_open)

    index_from_boxes(*_boxes(real_mp4.fragmented_clip()))

    assert counting_open.call_count == 1


@pytest.mark.parametrize(
    "error",
    [
        av.error.InvalidDataError(1094995529, "Invalid data found when processing input"),
        IncompletePacketError("packet 3 has no dts"),
    ],
)
def test_index_from_boxes_reports_a_libav_failure_as_an_unindexable_video(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Only the extracted boxes are read, so libav failing on them says the boxes cannot be indexed."""

    def failing_probe(*_args: object, **_kwargs: object) -> VideoProbe:
        raise error

    monkeypatch.setattr(box_probe, "probe_open_video_stream", failing_probe)

    with pytest.raises(BoxProbeReadError, match="cannot index the extracted boxes") as caught:
        _probe(*_boxes(real_mp4.CLIP.read_bytes()))
    assert caught.value.__cause__ is error


@pytest.fixture
def logged_warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Collect ``box_probe``'s formatted warnings instead of logging them."""
    messages: list[str] = []
    monkeypatch.setattr(box_probe.logger, "warning", lambda message, *args: messages.append(message.format(*args)))
    return messages


_FREE = bf.pack_box("free", b"")


#: ``ctts`` holds two runs of 8 samples, so dropping the second leaves one stored of two declared.
_TABLES_MOOV = bf.synthetic_moov(frame_count=16, keyframe_index=0, ctts_offset=None, ctts_entries=[(8, 512), (8, 512)])


def _replace_stbl_child(moov: bytes, box_type: str, replace: Callable[[bytes], bytes]) -> bytes:
    """Return *moov* with its first ``trak``'s first *box_type* ``stbl`` child box passed through *replace*.

    Every enclosing box's size changes by the difference; each must have an 8-byte header.
    """
    [(trak_start, trak_end), *_other_traks] = find_all_boxes(moov, "trak", 8, len(moov))
    header_starts = [0, trak_start - 8]
    start, end = trak_start, trak_end
    for container in ("mdia", "minf", "stbl"):
        start, end = find_box(moov, (container,), start, end)
        header_starts.append(start - 8)
    child_start, child_end = next(
        (content_start - 8, content_end)
        for child_type, content_start, content_end in iter_child_boxes(moov, start, end)
        if child_type == box_type
    )
    replacement = replace(moov[child_start:child_end])
    patched = bytearray(moov[:child_start] + replacement + moov[child_end:])
    for header_start in header_starts:
        size = struct.unpack_from(">I", patched, header_start)[0]
        struct.pack_into(">I", patched, header_start, size + len(replacement) - (child_end - child_start))
    return bytes(patched)


def _short_of(missing_bytes: int) -> Callable[[bytes], bytes]:
    """Drop a table box's last *missing_bytes* of entries, still declaring them, and follow it with ``free``."""
    return lambda table: bf.pack_box(table[4:8].decode(), table[8:-missing_bytes]) + _FREE


def _with_trailing_bytes(table: bytes) -> bytes:
    """Append 4 unread bytes after a table box's entries."""
    return bf.pack_box(table[4:8].decode(), table[8:] + bytes(4))


def _as_stz2(stsz: bytes) -> bytes:
    """Repack a per-sample ``stsz`` box as a ``stz2`` with 32-bit fields."""
    return bf.pack_box("stz2", stsz[8:12] + bytes([0, 0, 0, 32]) + stsz[16:])


def _as_co64(stco: bytes) -> bytes:
    """Repack an ``stco`` box as the equivalent ``co64``."""
    count = struct.unpack_from(">I", stco, 12)[0]
    return bf.pack_full_box("co64", 0, struct.pack(f">I{count}Q", count, *struct.unpack_from(f">{count}I", stco, 16)))


@pytest.mark.parametrize(
    ("box_type", "replace"),
    [
        pytest.param("stts", _with_trailing_bytes, id="stts trailing bytes"),
        pytest.param("ctts", _with_trailing_bytes, id="ctts trailing bytes"),
        pytest.param("stss", _with_trailing_bytes, id="stss trailing bytes"),
        pytest.param("stsz", _with_trailing_bytes, id="stsz trailing bytes"),
        pytest.param("stsc", _with_trailing_bytes, id="stsc trailing bytes"),
        pytest.param("stco", _with_trailing_bytes, id="stco trailing bytes"),
        pytest.param("stsz", _as_stz2, id="stz2"),
        pytest.param("stco", _as_co64, id="co64"),
    ],
)
def test_index_from_boxes_indexes_sample_tables_that_fit_their_boxes(
    box_type: str, replace: Callable[[bytes], bytes], logged_warnings: list[str]
) -> None:
    """Bytes after a table's entries are skipped, and ``stz2`` and ``co64`` index as their 32-bit equivalents."""
    data = bf.synthetic_nonfragmented_mp4(_TABLES_MOOV, frame_count=16)

    probe = _probe(len(data), _replace_stbl_child(_TABLES_MOOV, box_type, replace))

    _assert_same_samples(probe, _probe(len(data), _TABLES_MOOV))
    assert logged_warnings == []


@pytest.mark.parametrize(
    ("table_type", "box_type", "replace"),
    [
        pytest.param("stts", "stts", _short_of(8), id="stts"),
        pytest.param("ctts", "ctts", _short_of(8), id="ctts"),
        pytest.param("stss", "stss", _short_of(4), id="stss"),
        pytest.param("stsz", "stsz", _short_of(4), id="stsz"),
        pytest.param("stz2", "stsz", lambda stsz: _short_of(4)(_as_stz2(stsz)), id="stz2"),
    ],
)
def test_index_from_boxes_warns_and_returns_libavs_index_for_a_sample_table_short_of_its_entries(
    table_type: str, box_type: str, replace: Callable[[bytes], bytes], logged_warnings: list[str]
) -> None:
    """Libav reads the missing entries from the ``free`` box after the table, as it does in the whole file."""
    moov = _replace_stbl_child(_TABLES_MOOV, box_type, replace)
    data = bf.synthetic_nonfragmented_mp4(moov, frame_count=16)
    from_source = attrs.evolve(
        real_mp4.source_probe(data),
        is_keyframe=real_mp4.source_probe(data, index_method=VideoIndexCreationMethod.FROM_HEADER).is_keyframe,
    )

    _assert_same_samples(_probe(len(data), moov), from_source)
    [warning] = logged_warnings
    assert warning.startswith(f"track 1: {table_type} box declares")


def test_index_from_boxes_keeps_the_ctts_offsets_libav_reads_from_the_next_box(logged_warnings: list[str]) -> None:
    """The ``free`` box header after a short ``ctts`` reads as 8 more samples offset by its type, ``0x66726565``."""
    moov = _replace_stbl_child(_TABLES_MOOV, "ctts", _short_of(8))
    data = bf.synthetic_nonfragmented_mp4(moov, frame_count=16)

    probe = _probe(len(data), moov)

    assert probe.composition_offset is not None
    np.testing.assert_array_equal(probe.composition_offset, [512] * 8 + [0x66726565] * 8)
    assert len(logged_warnings) == 1


@pytest.mark.parametrize(
    ("table_type", "box_type", "replace"),
    [
        pytest.param("stsc", "stsc", _short_of(4), id="stsc final field"),
        pytest.param("stco", "stco", _short_of(4), id="stco"),
        pytest.param("co64", "stco", lambda stco: _short_of(8)(_as_co64(stco)), id="co64"),
    ],
)
def test_index_from_boxes_warns_before_libav_reads_no_samples_through_a_short_chunk_table(
    table_type: str, box_type: str, replace: Callable[[bytes], bytes], logged_warnings: list[str]
) -> None:
    """With the only chunk entry short, libav finds no samples, and the check does not change that outcome."""
    moov = _replace_stbl_child(_TABLES_MOOV, box_type, replace)
    data = bf.synthetic_nonfragmented_mp4(moov, frame_count=16)

    with pytest.raises(EmptySampleTableError):
        _probe(len(data), moov)
    [warning] = logged_warnings
    assert warning.startswith(f"track 1: {table_type} box declares")


def test_index_from_boxes_warns_and_drops_the_samples_of_an_stsc_entry_missing_its_final_field(
    logged_warnings: list[str],
) -> None:
    """Libav reads the last entry's sample description index from the next box, and drops that entry's samples."""
    data = real_mp4.CLIP.read_bytes()
    full = _probe(*_boxes(data))

    probe = _probe(len(data), _replace_stbl_child(real_mp4.moov_box(data), "stsc", _short_of(4)))

    assert 0 < len(probe) < len(full)
    for name in _PER_SAMPLE_FIELDS:
        full_values = getattr(full, name)
        expected = None if full_values is None else full_values[: len(probe)]
        np.testing.assert_array_equal(getattr(probe, name), expected, err_msg=name)
    [warning] = logged_warnings
    assert warning.startswith("track 1: stsc box declares 2 entries")


@pytest.mark.parametrize(
    ("last_child", "message"),
    [
        pytest.param(struct.pack(">I", 16) + b"free", "declared size 16 extends past parent end", id="past stbl"),
        pytest.param(struct.pack(">I", 1) + b"free", "unpack_from requires", id="extended size past moov"),
    ],
)
def test_index_from_boxes_warns_on_an_stbl_child_it_cannot_walk(
    last_child: bytes, message: str, logged_warnings: list[str]
) -> None:
    """The check stops with a warning at an ``stbl`` child it cannot walk, and libav's index is returned."""
    moov = bf.synthetic_moov(frame_count=16, keyframe_index=0, ctts_offset=None, stbl_extra_children=last_child)
    assert moov.endswith(last_child)
    data = bf.synthetic_nonfragmented_mp4(moov, frame_count=16)

    assert len(_probe(len(data), moov)) == 16
    [warning] = logged_warnings
    assert warning.startswith("track 1: ")
    assert message in warning


def test_sample_table_check_walks_stbl_one_child_at_a_time() -> None:
    """Listing 100,000 small ``stbl`` children would take about 17 MiB; the check holds one at a time."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, stbl_extra_children=_FREE * 100_000)
    [(trak_start, trak_end)] = find_all_boxes(moov, "trak", 8, len(moov))

    tracemalloc.start()
    try:
        box_probe._warn_on_sample_tables_past_their_boxes(moov, trak_start, trak_end, 1)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 1 << 20


def test_index_from_boxes_refuses_a_track_with_no_samples() -> None:
    """No header index exists for an empty track, so emptiness is reported before that check."""
    moov = bf.synthetic_moov(frame_count=0, keyframe_index=None, ctts_offset=None)
    data = bf.synthetic_nonfragmented_mp4(moov, frame_count=0)

    with pytest.raises(EmptySampleTableError):
        _probe(len(data), moov)
