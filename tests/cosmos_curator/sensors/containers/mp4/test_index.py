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
"""Construct Mp4FrameIndex/Mp4Metadata from real FRAME_INDEX_SCHEMA/VIDEO_METADATA_SCHEMA rows, VideoTracks."""

import io
import pathlib
from collections.abc import Callable
from fractions import Fraction
from functools import partial
from typing import Any, cast

import attrs
import av
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pytest

from cosmos_curator.sensors.containers.mp4.box_primitives import read_box_header
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.errors import UnindexableVideoError
from cosmos_curator.sensors.containers.mp4.fragment_table import parse_fragment_table
from cosmos_curator.sensors.containers.mp4.index import (
    InvalidTimeBaseError,
    Mp4FrameIndex,
    Mp4Index,
    Mp4Metadata,
    UnsupportedEditListError,
    _stream_rate_stats,
    _ticks_to_ns,
    video_track_sample_arrays,
)
from cosmos_curator.sensors.containers.mp4.index_artifact import (
    FRAME_INDEX_SCHEMA,
    Mp4IndexArtifact,
    read_index_artifact,
    write_index_artifact,
)
from cosmos_curator.sensors.containers.mp4.indexing import Mp4Indexer, index_video
from cosmos_curator.sensors.containers.mp4.moov import parse_video_track
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.contracts import TimeAxis, VideoIndexCreationMethod
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecodeConfig, CpuVideoDecoder
from tests.cosmos_curator.sensors.containers.mp4 import _box_fixtures as bf
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as rf

#: Same real, checked-in B-frame clip core.sensors.video's own tests use
#: (tests/cosmos_curator/core/sensors/video/conftest.py) -- reused here, not
#: re-fetched, so pts_ns/pts_sort_order/keyframe_indices are validated against
#: real composition-offset reordering, not just synthetic single-value ctts.
_BFRAMES_MP4 = (
    pathlib.Path(__file__).resolve().parents[3] / "pipelines" / "video" / "data" / "test_clip_10s_bframes.mp4"
)

_METADATA_ROW = {
    "track_id": 1,
    "codec_name": "h264",
    "extradata": b"\x01\x64\x00\x1f",
    "time_base_num": 1,
    "time_base_den": 12288,
    "frame_count": 2,
    "keyframe_count": 1,
    "width": 640,
    "height": 480,
    "avc_profile_idc": 100,
    "avc_constraint_flags": 0,
    "avc_level_idc": 31,
    "nal_length_size": 4,
    "chroma_format_idc": 1,
    "bit_depth_luma_minus8": 0,
    "bit_depth_chroma_minus8": 0,
    "buffer_size_db": None,
    "max_bitrate_bps": None,
    "avg_bitrate_bps": None,
    "movie_creation_time": 0,
    "movie_modification_time": 0,
    "track_creation_time": 0,
    "track_modification_time": 0,
    "track_matrix": [0] * 9,
    "track_display_width": 0,
    "track_display_height": 0,
    "elst_bytes": None,
    "ftyp_bytes": None,
    "avg_frame_rate_num": 30,
    "avg_frame_rate_den": 1,
    "bit_rate_bps": 1000,
    "duration_ns": 1_000_000_000,
    "encoder_tag": None,
}

#: timescale=12288, matching _METADATA_ROW's own time_base_den -- ticks chosen so
#: ticks * 1_000_000_000 // 12288 lands on round nanosecond values, easy to hand-verify.
_TIME_BASE_NUM, _TIME_BASE_DEN = 1, 12288

_FRAME_ROWS: list[dict[str, Any]] = [
    {"dts_ticks": 12, "composition_offset_ticks": None, "is_keyframe": True, "offset": 0, "size": 100},
    {"dts_ticks": 422, "composition_offset_ticks": 6, "is_keyframe": False, "offset": 100, "size": 50},
    {"dts_ticks": 832, "composition_offset_ticks": None, "is_keyframe": False, "offset": 150, "size": 42},
]

#: A real per-video shape: composition_offset_ticks is either entirely null (no ctts) or entirely
#: populated (ctts present) for every sample -- process_one_video never mixes the two within one
#: video, unlike _FRAME_ROWS above (built for the generic Arrow round-trip test, not this).
_FRAME_ROWS_WITH_CTTS: list[dict[str, Any]] = [
    {"dts_ticks": 12, "composition_offset_ticks": 24, "is_keyframe": True, "offset": 0, "size": 100},
    {"dts_ticks": 422, "composition_offset_ticks": 0, "is_keyframe": False, "offset": 100, "size": 50},
    {"dts_ticks": 832, "composition_offset_ticks": -6, "is_keyframe": False, "offset": 150, "size": 42},
]


def _expected_ns(ticks: int) -> int:
    return (ticks * _TIME_BASE_NUM * 1_000_000_000) // _TIME_BASE_DEN


def test_mp4_metadata_from_row_reads_every_field_and_converts_track_matrix_to_a_tuple() -> None:
    """Every VIDEO_METADATA_SCHEMA field lands on the matching attribute; track_matrix becomes immutable."""
    metadata = Mp4Metadata.from_row(_METADATA_ROW)

    for field in attrs.fields(Mp4Metadata):
        actual = getattr(metadata, field.name)
        expected = _METADATA_ROW[field.name]
        if field.name == "track_matrix":
            assert actual == tuple(cast("list[int]", expected))
        else:
            assert actual == expected


def test_mp4_metadata_from_row_raises_on_a_row_missing_a_field() -> None:
    """A row out of sync with the schema (a stale producer, a bad join) fails loudly, not partially."""
    with pytest.raises(KeyError):
        Mp4Metadata.from_row({"video_id": "x", "codec_name": "h264"})


@pytest.mark.parametrize("track_id", [None, "1", 0, -1])
def test_mp4_metadata_rejects_an_unusable_track_id(track_id: object) -> None:
    """A missing or invalid stored ID must not turn into decoding video stream 0."""
    with pytest.raises((TypeError, ValueError), match="track_id"):
        Mp4Metadata.from_row({**_METADATA_ROW, "track_id": track_id})


def test_mp4_frame_index_from_table_matches_the_source_rows() -> None:
    """Every FRAME_INDEX_SCHEMA field round-trips into Mp4FrameIndex's own array fields."""
    table = pa.Table.from_pylist(_FRAME_ROWS_WITH_CTTS, schema=FRAME_INDEX_SCHEMA)

    frame_index = Mp4FrameIndex.from_frame_index_table(
        table, time_base_num=_TIME_BASE_NUM, time_base_den=_TIME_BASE_DEN
    )

    assert len(frame_index) == len(_FRAME_ROWS_WITH_CTTS)
    assert frame_index.dts_ticks.tolist() == [row["dts_ticks"] for row in _FRAME_ROWS_WITH_CTTS]
    assert frame_index.dts_ns.tolist() == [_expected_ns(row["dts_ticks"]) for row in _FRAME_ROWS_WITH_CTTS]
    assert frame_index.is_keyframe.tolist() == [row["is_keyframe"] for row in _FRAME_ROWS_WITH_CTTS]
    assert frame_index.offset.tolist() == [row["offset"] for row in _FRAME_ROWS_WITH_CTTS]
    assert frame_index.size.tolist() == [row["size"] for row in _FRAME_ROWS_WITH_CTTS]
    assert frame_index.composition_offset_ticks is not None
    assert frame_index.composition_offset_ticks.tolist() == [
        row["composition_offset_ticks"] for row in _FRAME_ROWS_WITH_CTTS
    ]
    pts_ns = [_expected_ns(row["dts_ticks"] + row["composition_offset_ticks"]) for row in _FRAME_ROWS_WITH_CTTS]
    assert frame_index.pts_ns.tolist() == pts_ns
    assert frame_index.composition_offset_ns is not None
    assert frame_index.composition_offset_ns.tolist() == [
        pts - _expected_ns(row["dts_ticks"]) for pts, row in zip(pts_ns, _FRAME_ROWS_WITH_CTTS, strict=True)
    ]


def test_mp4_frame_index_composition_offset_fields_are_none_when_every_row_is_null() -> None:
    """A track with no ctts box -- every composition_offset_ticks null -- collapses to None, not an all-null array."""
    rows = [{**row, "composition_offset_ticks": None} for row in _FRAME_ROWS]
    table = pa.Table.from_pylist(rows, schema=FRAME_INDEX_SCHEMA)

    frame_index = Mp4FrameIndex.from_frame_index_table(
        table, time_base_num=_TIME_BASE_NUM, time_base_den=_TIME_BASE_DEN
    )

    assert frame_index.composition_offset_ticks is None
    assert frame_index.composition_offset_ns is None


def test_mp4_frame_index_from_table_raises_on_partially_null_composition_offset_ticks() -> None:
    """A composition_offset_ticks column null on some rows but not others fails loudly, not as a NaN-cast crash.

    A partial mix would otherwise reach to_numpy(zero_copy_only=False), which silently
    upcasts a partially-null int64 column to float64 with NaN, violating this field's own
    NDArray[np.int64] contract several frames later with an opaque "cannot convert float
    NaN to integer" error.
    """
    table = pa.Table.from_pylist(_FRAME_ROWS, schema=FRAME_INDEX_SCHEMA)

    with pytest.raises(ValueError, match="composition_offset_ticks"):
        Mp4FrameIndex.from_frame_index_table(table, time_base_num=_TIME_BASE_NUM, time_base_den=_TIME_BASE_DEN)


def test_stream_rate_stats_is_zero_for_a_zero_duration_track() -> None:
    """A track with duration_ticks=0 (a real, malformed-but-parseable mdhd) returns zero, not a ZeroDivisionError."""
    avg_frame_rate, bit_rate_bps = _stream_rate_stats(
        frame_count=3, sample_sizes=np.array([100, 100, 100], dtype=np.int64), duration_ticks=0, timescale=12288
    )

    assert avg_frame_rate == Fraction(0)
    assert bit_rate_bps == 0


def test_stream_rate_stats_is_zero_for_a_zero_timescale_track() -> None:
    """A track with timescale=0 is likewise refused into a zero result, not a ZeroDivisionError."""
    avg_frame_rate, bit_rate_bps = _stream_rate_stats(
        frame_count=3, sample_sizes=np.array([100, 100, 100], dtype=np.int64), duration_ticks=512, timescale=0
    )

    assert avg_frame_rate == Fraction(0)
    assert bit_rate_bps == 0


def test_stream_rate_stats_computes_real_rate_and_bit_rate() -> None:
    """A real, non-degenerate track: avg_frame_rate and bit_rate_bps both come out non-zero and correct."""
    avg_frame_rate, bit_rate_bps = _stream_rate_stats(
        frame_count=30, sample_sizes=np.array([1000] * 30, dtype=np.int64), duration_ticks=12288, timescale=12288
    )

    assert avg_frame_rate == Fraction(30, 1)
    assert bit_rate_bps == 30 * 1000 * 8  # 30 frames * 1000 bytes * 8 bits, over 1 second


def test_ticks_to_ns_does_not_overflow_int64_past_a_few_hours_at_a_high_timescale() -> None:
    """A ~1,000,000 timescale (this module's own cited real-world value) wraps int64 past ~2.5 hours.

    ``ticks * time_base_num * 1e9`` alone exceeds int64's max before the division by
    ``time_base_den`` ever happens, even though the true result -- a handful of hours of
    nanoseconds -- comfortably fits. Silent wraparound would hand a caller a large negative
    timestamp instead of the true value or an explicit error.
    """
    timescale = 1_000_000
    ticks = np.array([9_223_372_037], dtype=np.int64)  # ~2 hours 33 minutes at this timescale

    result = _ticks_to_ns(ticks, 1, timescale)

    assert result.tolist() == [9_223_372_037_000]


def test_mp4_frame_index_from_video_track_matches_hand_computed_ticks() -> None:
    """A real, synthetic moov's own stts/stss/ctts/stsz/stco values land on Mp4FrameIndex exactly."""
    moov = bf.synthetic_moov(frame_count=3, keyframe_index=0, ctts_offset=100)
    video_track = parse_video_track(moov)

    frame_index = Mp4FrameIndex.from_video_track(video_track)

    assert len(frame_index) == 3
    assert frame_index.dts_ticks.tolist() == [0, 512, 1024]
    assert frame_index.composition_offset_ticks is not None
    assert frame_index.composition_offset_ticks.tolist() == [100, 100, 100]
    assert frame_index.is_keyframe.tolist() == [True, False, False]
    assert frame_index.offset.tolist() == list(video_track.offset)
    assert frame_index.size.tolist() == list(video_track.size)
    # timescale=12288 (synthetic_moov's own mdhd): ticks -> ns via the same formula the
    # constructor uses, hand-verified here against the real parsed VideoTrack.
    assert frame_index.dts_ns.tolist() == [(t * 1_000_000_000) // 12288 for t in [0, 512, 1024]]


def test_mp4_frame_index_from_video_track_presents_version_0_ctts_offsets_unsigned() -> None:
    """A version-0 offset with its high bit set delays presentation instead of preceding decode."""
    moov = bf.synthetic_moov(frame_count=2, keyframe_index=0, ctts_offset=0x80000000)

    frame_index = Mp4FrameIndex.from_video_track(parse_video_track(moov))

    assert frame_index.composition_offset_ticks is not None
    assert frame_index.composition_offset_ticks.tolist() == [0x80000000, 0x80000000]
    assert frame_index.pts_ns.tolist() == [((t + 0x80000000) * 1_000_000_000) // 12288 for t in [0, 512]]


def test_mp4_frame_index_from_video_track_defaults_is_keyframe_when_stss_absent() -> None:
    """No stss box -- every sample is a keyframe, the same spec-sanctioned inference processing.py already made."""
    moov = bf.synthetic_moov(frame_count=2, keyframe_index=None, ctts_offset=None)
    video_track = parse_video_track(moov)

    frame_index = Mp4FrameIndex.from_video_track(video_track)

    assert frame_index.is_keyframe.tolist() == [True, True]
    assert frame_index.composition_offset_ticks is None
    assert frame_index.composition_offset_ns is None


def test_mp4_metadata_from_video_track_matches_the_real_box_fields() -> None:
    """A real, synthetic moov's own stsd/mvhd/tkhd values land on Mp4Metadata exactly."""
    moov = bf.synthetic_moov(frame_count=3, keyframe_index=0, ctts_offset=None)
    video_track = parse_video_track(moov)

    metadata = Mp4Metadata.from_video_track(video_track, ftyp_bytes=None)

    assert metadata.codec_name == "h264"
    assert metadata.time_base_num == 1
    assert metadata.time_base_den == 12288
    assert metadata.frame_count == 3
    assert metadata.keyframe_count == 1
    assert metadata.width == 640
    assert metadata.height == 480
    assert metadata.avc_profile_idc == 0x42
    assert metadata.duration_ns == 125_000_000  # 3 samples * 512 ticks each, at timescale=12288


def _video_probe(dts: list[int], duration: list[int] | None) -> VideoProbe:
    count = len(dts)
    return VideoProbe(
        index_method=VideoIndexCreationMethod.FULL_DEMUX,
        time_base=Fraction(1, 1000),
        dts=np.array(dts, dtype=np.int64),
        composition_offset=None,
        is_keyframe=np.array([index == 0 for index in range(count)]),
        offset=np.arange(count, dtype=np.int64) * 100,
        size=np.full(count, 100, dtype=np.int64),
        duration=None if duration is None else np.array(duration, dtype=np.int64),
        is_discard=np.zeros(count, dtype=np.bool_),
        codec_name="h264",
        extradata=b"\x01\x42",
        width=640,
        height=480,
        has_b_frames=False,
        avg_frame_rate=Fraction(25),
        container_format="mov,mp4,m4a,3gp,3g2,mj2",
    )


def test_mp4_metadata_from_video_probe_spans_decode_times_plus_the_last_packet_duration() -> None:
    """Duration, rates, and decoder setup come from libav; fields it does not report are None."""
    probe = _video_probe([0, 40, 80, 120], [40, 40, 40, 40])

    metadata = Mp4Metadata.from_video_probe(
        probe, track_id=3, encoder_tag="Lavc libx264", elst_bytes=b"elst", ftyp_bytes=b"ftyp"
    )

    assert metadata.track_id == 3
    assert metadata.duration_ns == 160_000_000
    assert (metadata.avg_frame_rate_num, metadata.avg_frame_rate_den) == (25, 1)
    assert metadata.bit_rate_bps == 4 * 100 * 8 * 1000 // 160
    assert (metadata.time_base_num, metadata.time_base_den) == (1, 1000)
    assert (metadata.frame_count, metadata.keyframe_count) == (4, 1)
    assert (metadata.codec_name, metadata.extradata, metadata.width, metadata.height) == ("h264", b"\x01\x42", 640, 480)
    assert (metadata.encoder_tag, metadata.elst_bytes, metadata.ftyp_bytes) == ("Lavc libx264", b"elst", b"ftyp")
    assert metadata.avc_profile_idc is None
    assert metadata.track_matrix is None
    assert metadata.movie_creation_time is None


def test_mp4_metadata_from_video_probe_spans_only_decode_times_without_packet_durations() -> None:
    """With no durations reported, the last sample adds nothing to the span."""
    metadata = Mp4Metadata.from_video_probe(
        _video_probe([0, 40, 80], None), track_id=1, encoder_tag=None, elst_bytes=None, ftyp_bytes=None
    )

    assert metadata.duration_ns == 80_000_000


def test_mp4_metadata_from_video_track_tolerates_a_zero_timescale_with_duration_ns_zero() -> None:
    """A malformed/zero mdhd timescale returns duration_ns=0 instead of raising."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, timescale=0)
    video_track = parse_video_track(moov)

    metadata = Mp4Metadata.from_video_track(video_track, ftyp_bytes=None)

    assert metadata.duration_ns == 0
    assert metadata.avg_frame_rate_num == 0


def test_mp4_metadata_from_video_track_maps_non_avc_fourcc_to_hevc() -> None:
    """A hev1/hvc1 stsd entry maps to codec_name='hevc', not 'h264'."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, fourcc="hev1")
    video_track = parse_video_track(moov)

    metadata = Mp4Metadata.from_video_track(video_track, ftyp_bytes=None)

    assert metadata.codec_name == "hevc"


def test_mp4_frame_index_from_video_track_works_for_a_fragment_sourced_table() -> None:
    """from_video_track needs no fragmented-specific constructor -- a fragment_table.py-built table just works.

    dts_ticks here are each fragment's own tfdt decode time, not accumulated stts deltas
    (fragment_table.py's own docstring), but from_video_track's own contract only cares that
    dts_ticks/offset/size/is_keyframe are real per-sample arrays in the stream's own timescale --
    it never assumes how they were produced.
    """
    moov = bf.synthetic_fragmented_moov(timescale=30, duration=3)
    moof_rows = [
        (1000, bf.pack_moof(bf.real_traf(decode_time=0, data_offset=32, sample_size=500, is_keyframe=True))),
        (1600, bf.pack_moof(bf.real_traf(decode_time=1, data_offset=32, sample_size=400, is_keyframe=False))),
    ]
    video_track = parse_fragment_table(moov, moof_rows)

    frame_index = Mp4FrameIndex.from_video_track(video_track)
    metadata = Mp4Metadata.from_video_track(video_track, ftyp_bytes=None)

    assert frame_index.dts_ticks.tolist() == [0, 1]
    assert frame_index.offset.tolist() == [1032, 1632]
    assert frame_index.size.tolist() == [500, 400]
    assert frame_index.is_keyframe.tolist() == [True, False]
    assert frame_index.composition_offset_ticks is None
    assert metadata.codec_name == "h264"
    assert metadata.time_base_den == 30
    assert metadata.frame_count == 2
    assert metadata.keyframe_count == 1


def _extract_top_level_box(buf: bytes, box_type: str) -> bytes:
    """Find one top-level box, header included -- same approach core.sensors.video's own conftest.py uses."""
    offset = 0
    while offset < len(buf):
        found_type, box_size, _header_len = read_box_header(buf, offset, len(buf))
        if found_type == box_type:
            return buf[offset : offset + box_size]
        offset += box_size
    msg = f"no top-level {box_type!r} box in {len(buf)}-byte buffer"
    raise ValueError(msg)


def _real_bframes_frame_index() -> Mp4FrameIndex:
    mp4_bytes = _BFRAMES_MP4.read_bytes()
    moov_bytes = _extract_top_level_box(mp4_bytes, "moov")
    video_track = parse_video_track(moov_bytes)
    return Mp4FrameIndex.from_video_track(video_track)


_REAL_MP4_FIXTURES_DIR = pathlib.Path(__file__).resolve().parents[3] / "pipelines" / "video" / "data"
_REAL_MP4_FIXTURES = (
    _REAL_MP4_FIXTURES_DIR / "test_clip_10s.mp4",
    _BFRAMES_MP4,
    _REAL_MP4_FIXTURES_DIR / "test_video_30s.mp4",
)


@pytest.mark.parametrize("mp4_path", _REAL_MP4_FIXTURES, ids=lambda p: p.name)
def test_mp4_frame_index_matches_pyav_on_real_fixtures(mp4_path: pathlib.Path) -> None:
    """Byte ranges, keyframes, and edited PTS match PyAV on real files.

    Every other parser test in this package uses hand-packed synthetic boxes, which checks this
    reader against our own reading of the spec, not against real files. This checks it against
    a sequential PyAV demux, which applies the edit list, matched by byte offset (a unique key
    into either reading).
    """
    mp4_bytes = mp4_path.read_bytes()
    moov_bytes = _extract_top_level_box(mp4_bytes, "moov")
    video_track = parse_video_track(moov_bytes)
    frame_index = Mp4FrameIndex.from_video_track(video_track)

    ours = {
        int(offset): (int(size), bool(is_keyframe), int(pts_ns))
        for offset, size, is_keyframe, pts_ns in zip(
            frame_index.offset.tolist(),
            frame_index.size.tolist(),
            frame_index.is_keyframe.tolist(),
            frame_index.edited_pts_ns.tolist(),
            strict=True,
        )
    }
    with av.open(io.BytesIO(mp4_bytes)) as container:
        stream = container.streams.video[0]
        assert stream.time_base is not None
        time_base = stream.time_base
        pyav = {
            int(packet.pos): (
                packet.size,
                packet.is_keyframe,
                packet.pts * 1_000_000_000 * time_base.numerator // time_base.denominator,
            )
            for packet in container.demux(stream)
            if packet.pts is not None and packet.pos is not None
        }
    assert ours == pyav


def test_mp4_frame_index_keyframe_indices_matches_hand_computed_flatnonzero() -> None:
    """keyframe_indices is exactly flatnonzero(is_keyframe), already sorted -- checked against a real B-frame clip."""
    frame_index = _real_bframes_frame_index()

    assert frame_index.keyframe_indices.tolist() == np.flatnonzero(frame_index.is_keyframe).tolist()
    assert len(frame_index.keyframe_indices) > 0
    assert np.array_equal(frame_index.keyframe_indices, np.sort(frame_index.keyframe_indices))


def test_media_and_edited_pts_match_their_distinct_formulas() -> None:
    """Media PTS retains the composition delay; edited PTS subtracts the real edit-list shift in ticks.

    This clip's own elst has a single normal-rate entry with media_time=1024 ticks at a
    12288 timescale, hand-verified directly against its own bytes.
    """
    frame_index = _real_bframes_frame_index()

    assert frame_index.composition_offset_ticks is not None  # a real B-frame clip has a nonzero ctts
    pts_ticks = frame_index.dts_ticks + frame_index.composition_offset_ticks
    np.testing.assert_array_equal(frame_index.pts_ns, _ticks_to_ns(pts_ticks, 1, 12288))
    np.testing.assert_array_equal(frame_index.edited_pts_ns, _ticks_to_ns(pts_ticks - 1024, 1, 12288))
    assert frame_index.composition_offset_ns is not None
    np.testing.assert_array_equal(frame_index.composition_offset_ns, frame_index.pts_ns - frame_index.dts_ns)
    assert frame_index.edited_pts_ns[0] == 0


def test_mp4_frame_index_pts_sort_order_is_a_valid_permutation_that_sorts_pts_ns() -> None:
    """pts_sort_order is a real permutation of decode-order indices, and pts_ns[pts_sort_order] is sorted."""
    frame_index = _real_bframes_frame_index()

    assert sorted(frame_index.pts_sort_order.tolist()) == list(range(len(frame_index)))
    sorted_pts = frame_index.pts_ns[frame_index.pts_sort_order]
    assert np.array_equal(sorted_pts, np.sort(frame_index.pts_ns))


def test_mp4_frame_index_pts_ns_equals_dts_ns_when_no_composition_offset() -> None:
    """No ctts box -- pts_ns is exactly dts_ns, and pts_sort_order matches dts_ns's own sort order."""
    moov = bf.synthetic_moov(frame_count=4, keyframe_index=0, ctts_offset=None)
    video_track = parse_video_track(moov)

    frame_index = Mp4FrameIndex.from_video_track(video_track)

    assert frame_index.composition_offset_ns is None
    assert np.array_equal(frame_index.pts_ns, frame_index.dts_ns)


def test_edited_pts_shifts_by_a_single_normal_rate_edit_lists_own_media_time() -> None:
    """A supported edit shifts edited PTS while media PTS and DTS keep their own timelines."""
    elst_content = bf.edit_list_box(entries=[(4 * 512, 256, 1, 0)])  # media_time=256 ticks at a 12288 timescale
    moov = bf.synthetic_moov(
        frame_count=4, keyframe_index=0, ctts_offset=None, include_elst=True, elst_content=elst_content
    )
    video_track = parse_video_track(moov)

    frame_index = Mp4FrameIndex.from_video_track(video_track)

    np.testing.assert_array_equal(frame_index.edited_pts_ns, _ticks_to_ns(video_track.dts_ticks - 256, 1, 12288))
    np.testing.assert_array_equal(frame_index.pts_ns, frame_index.dts_ns)
    assert np.array_equal(frame_index.dts_ns, _ticks_to_ns(video_track.dts_ticks, 1, 12288))


def test_mp4_frame_index_pts_ns_unaffected_by_a_zero_media_time_edit_list() -> None:
    """An elst present but with media_time=0 (the fixture default) is a no-op shift, not skipped detection."""
    moov = bf.synthetic_moov(frame_count=4, keyframe_index=0, ctts_offset=None, include_elst=True)
    video_track = parse_video_track(moov)

    frame_index = Mp4FrameIndex.from_video_track(video_track)

    assert np.array_equal(frame_index.pts_ns, frame_index.dts_ns)


def test_mp4_frame_index_raises_on_a_multi_entry_edit_list() -> None:
    """Multiple track timeline segments are rejected during construction."""
    elst_content = bf.edit_list_box(entries=[(1000, 0, 1, 0), (1000, 512, 1, 0)])
    moov = bf.synthetic_moov(
        frame_count=4, keyframe_index=0, ctts_offset=None, include_elst=True, elst_content=elst_content
    )
    video_track = parse_video_track(moov)

    with pytest.raises(UnsupportedEditListError, match="entries"):
        Mp4FrameIndex.from_video_track(video_track)


def test_mp4_frame_index_raises_on_an_empty_edit() -> None:
    """media_time=-1 (an empty edit -- "insert a gap here") is refused, not treated as a zero shift."""
    elst_content = bf.edit_list_box(entries=[(1000, -1, 1, 0)])
    moov = bf.synthetic_moov(
        frame_count=4, keyframe_index=0, ctts_offset=None, include_elst=True, elst_content=elst_content
    )
    video_track = parse_video_track(moov)

    with pytest.raises(UnsupportedEditListError, match="empty edit"):
        Mp4FrameIndex.from_video_track(video_track)


def test_mp4_frame_index_raises_on_a_non_normal_rate_edit() -> None:
    """A media_rate other than 1x (a real, spec-legal slow-motion/fast-forward edit) is refused."""
    elst_content = bf.edit_list_box(entries=[(1000, 0, 2, 0)])
    moov = bf.synthetic_moov(
        frame_count=4, keyframe_index=0, ctts_offset=None, include_elst=True, elst_content=elst_content
    )
    video_track = parse_video_track(moov)

    with pytest.raises(UnsupportedEditListError, match="rate"):
        Mp4FrameIndex.from_video_track(video_track)


def test_mp4_frame_index_raises_on_an_unsupported_version_1_edit() -> None:
    """A version-1 (64-bit) elst decodes its own wider fields -- and still refuses an empty edit."""
    elst_content = bf.edit_list_box(entries=[(1000, -1, 1, 0)], version=1)
    moov = bf.synthetic_moov(
        frame_count=4, keyframe_index=0, ctts_offset=None, include_elst=True, elst_content=elst_content
    )
    video_track = parse_video_track(moov)

    with pytest.raises(UnsupportedEditListError, match="empty edit"):
        Mp4FrameIndex.from_video_track(video_track)


def test_unsupported_edit_list_error_is_an_unindexable_video_error() -> None:
    """processing.py's per-video catch (UnindexableVideoError) must reach this -- not just ValueError."""
    assert issubclass(UnsupportedEditListError, UnindexableVideoError)


def test_mp4_frame_index_raises_on_a_truncated_edit_list() -> None:
    """An elst cut short mid-entry raises its parsing error during construction."""
    moov = bf.synthetic_moov(frame_count=4, keyframe_index=0, ctts_offset=None)
    video_track = parse_video_track(moov)
    truncated_elst_bytes = bf.elst_box()[:14]  # cuts off before entry_count's own 4 bytes can be read in full
    video_track = attrs.evolve(video_track, elst_bytes=truncated_elst_bytes)

    with pytest.raises(UnsupportedEditListError, match="truncated"):
        Mp4FrameIndex.from_video_track(video_track)


def test_ticks_to_ns_raises_on_zero_time_base_denominator() -> None:
    """A zero time_base_den (a real, malformed-but-parseable mdhd with timescale=0) fails loudly, not a crash."""
    with pytest.raises(InvalidTimeBaseError, match="0"):
        _ticks_to_ns(np.array([1, 2, 3], dtype=np.int64), 1, 0)


def test_mp4_frame_index_raises_on_a_zero_timescale_video_track() -> None:
    """A VideoTrack with timescale=0 fails loudly as InvalidTimeBaseError, not a ZeroDivisionError."""
    moov = bf.synthetic_moov(frame_count=4, keyframe_index=0, ctts_offset=None)
    video_track = parse_video_track(moov)
    video_track = attrs.evolve(video_track, timescale=0)

    with pytest.raises(InvalidTimeBaseError):
        Mp4FrameIndex.from_video_track(video_track)


def _frame_table_with_timing(timing: pa.Table) -> pa.Table:
    rows = [
        {"dts_ticks": i * 10, "composition_offset_ticks": None, "is_keyframe": i == 0, "offset": i * 100, "size": 100}
        for i in range(len(timing))
    ]
    table = pa.Table.from_pylist(rows, schema=FRAME_INDEX_SCHEMA).drop(["eof_ns", "sof_ns", "moe_ns"])
    for field in timing.schema:
        if field.name in ("eof_ns", "sof_ns", "moe_ns"):
            table = table.append_column(field, timing.column(field.name))
    return table


def _index_with_timing(timing: pa.Table) -> Mp4FrameIndex:
    return Mp4FrameIndex.from_frame_index_table(
        _frame_table_with_timing(timing), time_base_num=1, time_base_den=1_000_000
    )


#: A timing record with EOF, SOF, and MOE populated.
_ROWS_WITH_SOF_MOE: list[dict[str, Any]] = [
    {"eof_ns": 1_000_000, "sof_ns": 900_000, "moe_ns": 950_000},
    {"eof_ns": 2_000_000, "sof_ns": 1_900_000, "moe_ns": 1_950_000},
    {"eof_ns": 3_000_000, "sof_ns": 2_900_000, "moe_ns": 2_950_000},
]

#: A timing record carrying EOF only; optional SOF/MOE are absent.
_ROWS_EOF_ONLY: list[dict[str, Any]] = [
    {"eof_ns": 1_000_000, "sof_ns": None, "moe_ns": None},
    {"eof_ns": 2_000_000, "sof_ns": None, "moe_ns": None},
]


def test_mp4_frame_index_timing_reads_every_field_when_sof_moe_present() -> None:
    """A real v2+ box shape: eof_ns/sof_ns/moe_ns all populated and round-trip exactly."""
    table = pa.Table.from_pylist(_ROWS_WITH_SOF_MOE, schema=FRAME_INDEX_SCHEMA)

    camera_timing = _index_with_timing(table)

    assert len(camera_timing) == 3
    assert camera_timing.eof_ns is not None
    assert camera_timing.eof_ns.tolist() == [row["eof_ns"] for row in _ROWS_WITH_SOF_MOE]
    assert camera_timing.sof_ns is not None
    assert camera_timing.sof_ns.tolist() == [row["sof_ns"] for row in _ROWS_WITH_SOF_MOE]
    assert camera_timing.moe_ns is not None
    assert camera_timing.moe_ns.tolist() == [row["moe_ns"] for row in _ROWS_WITH_SOF_MOE]


def test_mp4_frame_index_timing_collapses_all_null_sof_moe_to_none() -> None:
    """A real v0/v1 box shape: sof_ns/moe_ns entirely null collapse to None, not all-null arrays."""
    table = pa.Table.from_pylist(_ROWS_EOF_ONLY, schema=FRAME_INDEX_SCHEMA)

    camera_timing = _index_with_timing(table)

    assert len(camera_timing) == 2
    assert camera_timing.eof_ns is not None
    assert camera_timing.eof_ns.tolist() == [row["eof_ns"] for row in _ROWS_EOF_ONLY]
    assert camera_timing.sof_ns is None
    assert camera_timing.moe_ns is None


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("eof_present", [False, True])
def test_mp4_frame_index_preserves_partial_timing_masks_and_int64_precision(
    *, chunked: bool, eof_present: bool
) -> None:
    """Different SOF/MOE gaps preserve decode order and integers above float64 precision."""
    large = (1 << 62) + 1
    table = pa.Table.from_pylist(
        [
            {"eof_ns": large + 100 if eof_present else None, "sof_ns": large, "moe_ns": None},
            {"eof_ns": large + 200 if eof_present else None, "sof_ns": None, "moe_ns": large + 2},
            {"eof_ns": large + 300 if eof_present else None, "sof_ns": large + 1, "moe_ns": large + 3},
        ],
        schema=FRAME_INDEX_SCHEMA,
    )
    if chunked:
        table = pa.concat_tables([table.slice(0, 1), table.slice(1)])

    index = _index_with_timing(table)

    if eof_present:
        assert index.eof_ns is not None
        assert index.eof_ns.tolist() == [large + 100, large + 200, large + 300]
    else:
        assert index.eof_ns is None
    for name, values, mask in (
        ("sof_ns", [large, None, large + 1], [False, True, False]),
        ("moe_ns", [None, large + 2, large + 3], [True, False, False]),
    ):
        column = getattr(index, name)
        assert isinstance(column, np.ma.MaskedArray)
        assert column.dtype == np.int64
        assert column.tolist() == values
        assert np.ma.getmaskarray(column).tolist() == mask
        assert column.compressed().tolist() == [value for value in values if value is not None]


@pytest.mark.parametrize("construction", ["direct", "evolve"])
@pytest.mark.parametrize("field", ["sof_ns", "moe_ns"])
@pytest.mark.parametrize("eof_present", [False, True])
def test_optional_timing_accepts_masked_int64_arrays(construction: str, field: str, *, eof_present: bool) -> None:
    """Direct construction and attrs.evolve preserve the same validity and integer contract."""
    index = _index_with_timing(pa.Table.from_pylist(_ROWS_EOF_ONLY, schema=FRAME_INDEX_SCHEMA))
    values = np.ma.array(np.array([(1 << 62) + 1, 0], dtype=np.int64), mask=[False, True])
    construct = (
        partial(Mp4FrameIndex, **attrs.asdict(index, recurse=False))
        if construction == "direct"
        else partial(attrs.evolve, index)
    )
    updated = construct(**{field: values, "eof_ns": index.eof_ns if eof_present else None})
    assert (updated.eof_ns is not None) == eof_present
    assert getattr(updated, field) is values
    assert getattr(updated, field).tolist() == [(1 << 62) + 1, None]


@pytest.mark.parametrize("construction", ["direct", "evolve"])
def test_eof_rejects_masked_missing_frames(construction: str) -> None:
    """When supplied, EOF remains a complete int64 array on every construction path."""
    index = _index_with_timing(pa.Table.from_pylist(_ROWS_EOF_ONLY, schema=FRAME_INDEX_SCHEMA))
    construct = (
        partial(Mp4FrameIndex, **attrs.asdict(index, recurse=False))
        if construction == "direct"
        else partial(attrs.evolve, index)
    )
    with pytest.raises(ValueError, match="eof_ns"):
        construct(eof_ns=np.ma.array(np.array([10, 20], dtype=np.int64), mask=[False, True]))


@pytest.mark.parametrize("fields", [("sof_ns",), ("moe_ns",), ("sof_ns", "moe_ns")])
def test_optional_timing_reads_without_eof(fields: tuple[str, ...]) -> None:
    """SOF-only, MOE-only, and combined upstream timing are usable independently of EOF."""
    large = (1 << 62) + 1
    rows = [
        {"eof_ns": None, "sof_ns": None, "moe_ns": None, **dict.fromkeys(fields, value)} for value in (large, large + 2)
    ]
    index = _index_with_timing(pa.Table.from_pylist(rows, schema=FRAME_INDEX_SCHEMA))
    assert index.eof_ns is None
    for field in ("sof_ns", "moe_ns"):
        values = getattr(index, field)
        if field in fields:
            assert values.dtype == np.int64
            assert values.tolist() == [large, large + 2]
        else:
            assert values is None


def test_float_timing_is_rejected() -> None:
    """Readers must not accept timing data that lost integer precision."""
    table = pa.table({"eof_ns": [1.0], "sof_ns": [None], "moe_ns": [None]})
    with pytest.raises(ValueError, match="int64"):
        _index_with_timing(table)


def test_mp4_frame_index_preserves_recorder_clock_with_presentation_reordering_and_edit_shift() -> None:
    """Container sorting and time shifts must preserve exact recorder nanoseconds in decode order."""
    eof = [9_007_199_254_740_993, 9_007_199_254_741_003, 9_007_199_254_741_013]
    timing = pa.Table.from_pylist(
        [{"eof_ns": value, "sof_ns": None, "moe_ns": value - 5} for value in eof],
        schema=FRAME_INDEX_SCHEMA,
    )
    frames = _frame_table_with_timing(timing)
    frames = frames.set_column(
        frames.schema.get_field_index("composition_offset_ticks"),
        FRAME_INDEX_SCHEMA.field("composition_offset_ticks"),
        pa.array([30, 0, -5], type=pa.int64()),
    )
    index = Mp4FrameIndex.from_frame_index_table(
        frames,
        time_base_num=1,
        time_base_den=1_000_000,
        elst_bytes=bf.edit_list_box(entries=[(1000, 5, 1, 0)]),
    )
    assert index.dts_ns.tolist() == [0, 10_000, 20_000]
    assert index.pts_ns.tolist() == [30_000, 10_000, 15_000]
    assert index.edited_pts_ns.tolist() == [25_000, 5_000, 10_000]
    assert index.pts_sort_order.tolist() == [1, 2, 0]
    assert index.eof_ns is not None
    assert index.eof_ns.dtype == np.int64
    assert index.eof_ns.tolist() == eof
    assert index.sof_ns is None
    assert index.moe_ns is not None
    assert index.moe_ns.tolist() == [value - 5 for value in eof]


def test_ordinary_mp4_frame_index_has_no_recorder_timing() -> None:
    """Ordinary Arrow rows and parsed tracks do not synthesize recorder timestamps."""
    table = pa.Table.from_pylist(_FRAME_ROWS_WITH_CTTS, schema=FRAME_INDEX_SCHEMA)
    index = Mp4FrameIndex.from_frame_index_table(table, time_base_num=1, time_base_den=1_000_000)
    assert index.eof_ns is index.sof_ns is index.moe_ns is None
    track_index = Mp4FrameIndex.from_video_track(
        parse_video_track(bf.synthetic_moov(frame_count=2, keyframe_index=0, ctts_offset=None))
    )
    assert track_index.eof_ns is track_index.sof_ns is track_index.moe_ns is None


def test_partially_null_eof_is_rejected() -> None:
    """A supplied EOF column must be fully populated; it has no per-frame validity mask."""
    timing = pa.Table.from_pylist(
        [{"eof_ns": 1_000_000, "sof_ns": None, "moe_ns": None}, {"eof_ns": None, "sof_ns": None, "moe_ns": None}],
        schema=FRAME_INDEX_SCHEMA,
    )
    with pytest.raises(ValueError, match="eof_ns"):
        _index_with_timing(timing)


@pytest.mark.parametrize("construction", ["direct", "evolve"])
@pytest.mark.parametrize("field", ["eof_ns", "sof_ns", "moe_ns"])
@pytest.mark.parametrize(
    ("value", "message"),
    [
        (np.array([1.0, 2.0]), "dtype int64"),
        (np.array([[1, 2]], dtype=np.int64), "1-D"),
        (np.array([1], dtype=np.int64), "length must equal the frame count"),
    ],
)
def test_camera_timing_fields_validate_all_construction_paths(
    construction: str, field: str, value: npt.NDArray[np.int64] | npt.NDArray[np.float64], message: str
) -> None:
    """Model validation applies even when no Arrow reader is involved."""
    index = _index_with_timing(pa.Table.from_pylist(_ROWS_EOF_ONLY, schema=FRAME_INDEX_SCHEMA))
    changes = {field: value}
    construct = (
        partial(Mp4FrameIndex, **attrs.asdict(index, recurse=False))
        if construction == "direct"
        else partial(attrs.evolve, index)
    )
    with pytest.raises(ValueError, match=message):
        construct(**changes)


@pytest.mark.parametrize("construction", ["direct", "evolve"])
@pytest.mark.parametrize("fields", [("sof_ns",), ("moe_ns",), ("sof_ns", "moe_ns")])
def test_camera_timing_fields_are_independent_of_eof(construction: str, fields: tuple[str, ...]) -> None:
    """Direct construction and attrs.evolve accept optional timing while removing EOF."""
    index = _index_with_timing(pa.Table.from_pylist(_ROWS_EOF_ONLY, schema=FRAME_INDEX_SCHEMA))
    values = np.array([(1 << 62) + 1, (1 << 62) + 3], dtype=np.int64)
    changes = {"eof_ns": None, **dict.fromkeys(fields, values)}
    construct = (
        partial(Mp4FrameIndex, **attrs.asdict(index, recurse=False))
        if construction == "direct"
        else partial(attrs.evolve, index)
    )
    updated = construct(**changes)
    assert updated.eof_ns is None
    for field in ("sof_ns", "moe_ns"):
        assert getattr(updated, field) is (values if field in fields else None)


@pytest.mark.parametrize("field", ["sof_ns", "moe_ns"])
def test_camera_timing_field_validation_preserves_values_and_optional_columns(field: str) -> None:
    """Zero, negative, and nonmonotonic upstream timestamps remain untouched."""
    index = _index_with_timing(pa.Table.from_pylist(_ROWS_WITH_SOF_MOE, schema=FRAME_INDEX_SCHEMA))
    values = np.array([0, -1, -1], dtype=np.int64)
    updated = attrs.evolve(index, eof_ns=values, **{field: values})
    np.testing.assert_array_equal(updated.eof_ns, values)
    np.testing.assert_array_equal(getattr(updated, field), values)
    without_optional = attrs.evolve(updated, sof_ns=None, moe_ns=None)
    assert without_optional.sof_ns is without_optional.moe_ns is None
    ordinary = attrs.evolve(without_optional, eof_ns=None)
    assert ordinary.eof_ns is ordinary.sof_ns is ordinary.moe_ns is None


def test_stored_frame_index_raises_on_an_unsupported_edit() -> None:
    """Stored records reject unsupported edits even when EOF is populated."""
    table = _frame_table_with_timing(pa.Table.from_pylist(_ROWS_WITH_SOF_MOE, schema=FRAME_INDEX_SCHEMA))
    with pytest.raises(UnsupportedEditListError, match="entries"):
        Mp4FrameIndex.from_frame_index_table(
            table,
            time_base_num=1,
            time_base_den=1_000_000,
            elst_bytes=bf.edit_list_box(entries=[(1000, 0, 1, 0), (1000, 512, 1, 0)]),
        )


@pytest.mark.parametrize("ctts_offset", [None, 0, 512])
@pytest.mark.parametrize("edit_ticks", [None, 0, 256])
def test_timestamp_buffers_share_only_for_no_op_transforms(ctts_offset: int | None, edit_ticks: int | None) -> None:
    """Identical timelines share read-only buffers; nonzero transforms retain independent values."""
    track = parse_video_track(
        bf.synthetic_moov(
            frame_count=4,
            keyframe_index=0,
            ctts_offset=ctts_offset,
            include_elst=edit_ticks is not None,
            elst_content=None if edit_ticks is None else bf.edit_list_box(entries=[(2048, edit_ticks, 1, 0)]),
        )
    )
    index = Mp4FrameIndex.from_video_track(track)
    assert np.shares_memory(index.pts_ns, index.dts_ns) == (ctts_offset in (None, 0))
    assert np.shares_memory(index.edited_pts_ns, index.pts_ns) == (edit_ticks in (None, 0))
    pts_ticks = track.dts_ticks + (ctts_offset or 0)
    np.testing.assert_array_equal(index.pts_ns, _ticks_to_ns(pts_ticks, 1, track.timescale))
    np.testing.assert_array_equal(index.edited_pts_ns, _ticks_to_ns(pts_ticks - (edit_ticks or 0), 1, track.timescale))
    for timeline in (index.dts_ns, index.pts_ns, index.edited_pts_ns):
        assert not timeline.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            timeline[0] = 123


#: 29.97 fps on a 90 kHz track: each 3003-tick frame lasts 33_366_666 2/3 ns.
_NTSC_TIMESCALE, _NTSC_FRAME_TICKS, _NTSC_FRAME_COUNT = 90_000, 3003, 13
_INDEX_CONSTRUCTORS = ("video_track", "video_probe", "index_artifact")


def _floor_ns(ticks: npt.NDArray[np.int64]) -> list[int]:
    return [tick * 1_000_000_000 // _NTSC_TIMESCALE for tick in ticks.tolist()]


def _ntsc_frame_index(constructor: str, *, ctts_offset: int | None, edit_ticks: int | None) -> Mp4FrameIndex:
    """Index one 29.97 fps track through *constructor*, so every path converts the same ticks."""
    track = parse_video_track(
        bf.synthetic_moov(
            frame_count=_NTSC_FRAME_COUNT,
            keyframe_index=0,
            ctts_offset=ctts_offset,
            timescale=_NTSC_TIMESCALE,
            sample_delta=_NTSC_FRAME_TICKS,
            include_elst=edit_ticks is not None,
            elst_content=None
            if edit_ticks is None
            else bf.edit_list_box(entries=[(_NTSC_FRAME_COUNT * _NTSC_FRAME_TICKS, edit_ticks, 1, 0)]),
        )
    )
    if constructor == "video_track":
        return Mp4FrameIndex.from_video_track(track)
    dts_ticks, offset_ticks, is_keyframe = video_track_sample_arrays(track)
    if constructor == "video_probe":
        probe = attrs.evolve(
            _video_probe(dts_ticks.tolist(), None),
            time_base=Fraction(1, _NTSC_TIMESCALE),
            composition_offset=offset_ticks,
        )
        return Mp4FrameIndex.from_video_probe(probe, elst_bytes=track.elst_bytes)
    offsets = [None] * len(dts_ticks) if offset_ticks is None else offset_ticks.tolist()
    frames = pa.Table.from_pylist(
        [
            {"dts_ticks": dts, "composition_offset_ticks": offset, "is_keyframe": key, "offset": start, "size": size}
            for dts, offset, key, start, size in zip(
                dts_ticks.tolist(),
                offsets,
                is_keyframe.tolist(),
                track.offset.tolist(),
                track.size.tolist(),
                strict=True,
            )
        ],
        schema=FRAME_INDEX_SCHEMA,
    )
    return _read_back(frames, Mp4Metadata.from_video_track(track, ftyp_bytes=None))


def _read_back(frames: pa.Table, metadata: Mp4Metadata) -> Mp4FrameIndex:
    """Write *frames* and *metadata* as an index artifact and read its frame index back."""
    artifact = Mp4IndexArtifact(
        metadata=metadata,
        moov_bytes=b"",
        moofs=(),
        frames=frames,
        media_location="/data/video.mp4",
        media_size_bytes=int((frames["offset"].to_numpy() + frames["size"].to_numpy()).max()),
        content_contract={},
    )
    sink = io.BytesIO()
    write_index_artifact(artifact, sink)
    return read_index_artifact(sink.getvalue()).indexed_video().frame_index


def _offset_frame_index(
    dts_ticks: list[int], offset_ticks: list[int], *, time_base_den: int, via_artifact: bool
) -> Mp4FrameIndex:
    """Index decode-order ticks from a stored frame table, directly or through a written artifact."""
    frames = pa.Table.from_pylist(
        [
            {"dts_ticks": dts, "composition_offset_ticks": offset, "is_keyframe": True, "offset": i * 100, "size": 100}
            for i, (dts, offset) in enumerate(zip(dts_ticks, offset_ticks, strict=True))
        ],
        schema=FRAME_INDEX_SCHEMA,
    )
    if not via_artifact:
        return Mp4FrameIndex.from_frame_index_table(frames, time_base_num=1, time_base_den=time_base_den)
    count = len(dts_ticks)
    metadata = attrs.evolve(
        Mp4Metadata.from_row(_METADATA_ROW), time_base_den=time_base_den, frame_count=count, keyframe_count=count
    )
    return _read_back(frames, metadata)


@pytest.mark.parametrize("constructor", _INDEX_CONSTRUCTORS)
def test_presentation_times_floor_combined_decode_and_offset_ticks(constructor: str) -> None:
    """Frame 11 presents at 36036 ticks, exactly 400.4 ms, not the 400399999 ns its floored parts sum to."""
    frame_index = _ntsc_frame_index(constructor, ctts_offset=_NTSC_FRAME_TICKS, edit_ticks=None)

    assert (int(frame_index.dts_ticks[11]), frame_index.pts_ns[11]) == (33033, 400_400_000)
    assert frame_index.dts_ns.tolist() == _floor_ns(frame_index.dts_ticks)
    assert frame_index.pts_ns.tolist() == _floor_ns(frame_index.dts_ticks + _NTSC_FRAME_TICKS)
    assert np.shares_memory(frame_index.edited_pts_ns, frame_index.pts_ns)
    assert frame_index.composition_offset_ns is not None
    np.testing.assert_array_equal(frame_index.composition_offset_ns, frame_index.pts_ns - frame_index.dts_ns)


@pytest.mark.parametrize("constructor", _INDEX_CONSTRUCTORS)
def test_edited_presentation_times_shift_ticks_before_converting(constructor: str) -> None:
    """Frame 12 at 36036 ticks, shifted by 3003, presents at 367033333 ns, not 400400000 - 33366666."""
    frame_index = _ntsc_frame_index(constructor, ctts_offset=None, edit_ticks=_NTSC_FRAME_TICKS)

    assert (frame_index.pts_ns[12], frame_index.edited_pts_ns[12]) == (400_400_000, 367_033_333)
    assert np.shares_memory(frame_index.pts_ns, frame_index.dts_ns)
    assert frame_index.edited_pts_ns.tolist() == _floor_ns(frame_index.dts_ticks - _NTSC_FRAME_TICKS)


@pytest.mark.parametrize("via_artifact", [False, True])
def test_presentation_order_follows_ticks_finer_than_a_nanosecond(*, via_artifact: bool) -> None:
    """At 1/2e9 s, PTS ticks 6007 and 6006 both floor to 3003 ns; the earlier tick still presents first."""
    frame_index = _offset_frame_index([0, 3003], [6007, 3003], time_base_den=2_000_000_000, via_artifact=via_artifact)

    assert frame_index.pts_ns.tolist() == [3003, 3003]
    assert frame_index.pts_sort_order.tolist() == [1, 0]


@pytest.mark.parametrize("via_artifact", [False, True])
def test_equal_presentation_ticks_keep_decode_order(*, via_artifact: bool) -> None:
    """Frames presented at the same 90 kHz tick stay in decode order within the presentation order."""
    frame_index = _offset_frame_index(
        [0, 3003, 6006, 9009], [9009, 3003, 0, 0], time_base_den=_NTSC_TIMESCALE, via_artifact=via_artifact
    )

    assert frame_index.pts_sort_order.tolist() == [1, 2, 0, 3]


@pytest.mark.parametrize("via_artifact", [False, True])
def test_composition_offset_outside_int64_nanoseconds_raises(*, via_artifact: bool) -> None:
    """Decode and presentation times fit int64 nanoseconds, but their 1e19 ns difference does not."""
    with pytest.raises(OverflowError, match="composition offset"):
        _offset_frame_index([-5_000_000_000], [10_000_000_000], time_base_den=1, via_artifact=via_artifact)


_EDITED_AXIS = TimeAxis("edited_pts_ns", "container")
_FRAGMENTED = "frag_keyframe+empty_moov+default_base_moof"


def _presentation(
    data: bytes, *, indexer: Mp4Indexer = Mp4Indexer.PYAV, stream_idx: int = 0
) -> tuple[Mp4Index, npt.NDArray[np.int64]]:
    index = Mp4Index(
        index_video(io.BytesIO(data), indexer=indexer, stream_idx=stream_idx), {"edited_pts_ns": "container"}
    )
    return index, index.presentation_positions()


def _sequential_decode(data: bytes, stream_idx: int = 0) -> tuple[list[int], list[npt.NDArray[np.uint8]]]:
    """Return every frame libav presents, as floored nanoseconds of its edited stream ticks, and its RGB pixels.

    These equal ``edited_pts_ns`` when the edit starts on a frame; libav restarts an edit beginning mid-frame at zero.
    """
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[stream_idx]
        frames = [
            (
                frame.pts * 1_000_000_000 * frame.time_base.numerator // frame.time_base.denominator,
                frame.to_ndarray(format="rgb24"),
            )
            for frame in container.decode(stream)
        ]
    return [timestamp for timestamp, _ in frames], [pixels for _, pixels in frames]


def _fragmented_lead_in_clip(segment_duration: int) -> bytes:
    """Fragment :func:`rf.lead_in_clip` and give it an edit skipping the lead-in, lasting *segment_duration*."""
    return rf.with_edit(
        rf.lead_in_clip(_FRAGMENTED), segment_duration=segment_duration, media_time=12 * rf.CLIP_FRAME_TICKS
    )


_BOTH_INDEXERS = (Mp4Indexer.PYAV, Mp4Indexer.CUSTOM)


@pytest.mark.parametrize(
    ("build", "indexers", "stream_idx", "counts"),
    [
        pytest.param(rf.CLIP.read_bytes, _BOTH_INDEXERS, 0, (240, 240), id="ordinary"),
        pytest.param(rf.BFRAME_CLIP.read_bytes, _BOTH_INDEXERS, 0, (240, 240), id="bframes-priming-edit"),
        pytest.param(rf.lead_in_clip, _BOTH_INDEXERS, 0, (43, 31), id="trimmed-between-keyframes"),
        pytest.param(
            lambda: rf.with_edit(rf.lead_in_clip(), segment_duration=646),
            _BOTH_INDEXERS,
            0,
            (43, 16),
            id="segment-ends-early",
        ),
        *(
            pytest.param(
                partial(_fragmented_lead_in_clip, segment),
                _BOTH_INDEXERS,
                0,
                (43, 43),
                id=f"fragmented-segment-{segment}",
            )
            for segment in (0, 646)
        ),
        pytest.param(
            lambda: rf.without_stsz(_fragmented_lead_in_clip(646)),
            _BOTH_INDEXERS,
            0,
            (43, 43),
            id="fragmented-without-sample-size-table",
        ),
        pytest.param(rf.audio_then_two_video_tracks_clip, (Mp4Indexer.PYAV,), 0, (30, 30), id="video-stream-0-mjpeg"),
        pytest.param(rf.audio_then_two_video_tracks_clip, (Mp4Indexer.PYAV,), 1, (240, 240), id="video-stream-1-h264"),
    ],
)
def test_presentation_positions_select_the_frames_sequential_pyav_presents(
    build: Callable[[], bytes], indexers: tuple[Mp4Indexer, ...], stream_idx: int, counts: tuple[int, int]
) -> None:
    """Selected edited timestamps equal sequential PyAV's; the complete timeline keeps every sample."""
    data = build()
    expected_ns, _pixels = _sequential_decode(data, stream_idx)
    for indexer in indexers:
        index, positions = _presentation(data, indexer=indexer, stream_idx=stream_idx)

        assert (len(index.timestamps_ns(_EDITED_AXIS)), len(positions)) == counts
        assert index.timestamps_ns(_EDITED_AXIS)[positions].tolist() == expected_ns
        assert not positions.flags.writeable


def test_presentation_positions_keep_prerequisite_samples_and_decode_the_presented_pixels() -> None:
    """A trim between keyframes leaves 12 lead-in samples indexed, read for decoding, and never presented."""
    data = rf.lead_in_clip()
    expected_ns, expected_pixels = _sequential_decode(data)
    index, positions = _presentation(data)

    assert positions.tolist() == list(range(12, 43))
    assert index.observation_ids[positions].tolist() == list(range(12, 43))
    assert index.timestamps_ns(_EDITED_AXIS)[positions].tolist() == expected_ns
    assert int((index.timestamps_ns(_EDITED_AXIS) < 0).sum()) == 12
    with Mp4Container(io.BytesIO(data), index=index) as container:
        packets = list(container.packets(track_id=index.video.metadata.track_id).read(positions))
        camera = CpuVideoDecoder(CpuVideoDecodeConfig(thread_count=1)).decode_indexed(
            iter(packets), index=index, positions=positions, time_axis=_EDITED_AXIS
        )
        decoded = [pixels for _, _, pixels in camera.frames()]

    assert [packet.identity for packet in packets] == list(range(43))
    np.testing.assert_array_equal(np.stack(decoded), np.stack(expected_pixels))


@pytest.mark.parametrize("indexer", _BOTH_INDEXERS)
def test_presentation_positions_refuse_a_zero_length_edit_segment_that_still_indexes(indexer: Mp4Indexer) -> None:
    """A nonfragmented track whose only edit lasts zero presents no frame in libav."""
    data = rf.with_edit(rf.lead_in_clip(), segment_duration=0)
    index = Mp4Index(index_video(io.BytesIO(data), indexer=indexer), {})

    assert len(index.video.frame_index) == 43
    assert _sequential_decode(data)[0] == []
    with pytest.raises(UnsupportedEditListError, match="zero segment_duration"):
        index.presentation_positions()


def test_presentation_positions_refuse_an_edit_list_over_moov_and_fragment_samples() -> None:
    """A track with samples in both moov and fragments is refused: libav trims only the moov samples."""
    index = Mp4Index(index_video(io.BytesIO(rf.edited_moov_and_fragments_clip())), {})

    with pytest.raises(UnsupportedEditListError, match="both moov and fragments"):
        index.presentation_positions()


@pytest.mark.parametrize("indexer", _BOTH_INDEXERS)
def test_presentation_positions_apply_the_segment_to_an_mvex_track_with_no_fragments(indexer: Mp4Indexer) -> None:
    """An ``mvex`` beside a ``moov`` listing every sample is not fragmented: the edit's segment end still trims."""
    data = rf.with_edit(rf.mvex_without_fragments_clip(), segment_duration=646)
    expected_ns, _pixels = _sequential_decode(data)
    index, positions = _presentation(data, indexer=indexer)

    assert b"mvex" in rf.moov_box(data)
    assert not rf.moof_rows(data)
    assert (len(index.video.frame_index), len(positions)) == (43, 16)
    assert index.timestamps_ns(_EDITED_AXIS)[positions].tolist() == expected_ns


def test_presentation_positions_need_the_moov_only_under_an_edit_list() -> None:
    """An index without its moov selects every sample of an unedited track and refuses an edited one."""
    edited = attrs.evolve(index_video(io.BytesIO(rf.lead_in_clip())), moov_bytes=b"")
    unedited = attrs.evolve(index_video(io.BytesIO(rf.fragmented_clip())), moov_bytes=b"")

    with pytest.raises(ValueError, match="needs the moov box"):
        Mp4Index(edited, {}).presentation_positions()
    assert Mp4Index(unedited, {}).presentation_positions().tolist() == list(range(len(unedited.frame_index)))
