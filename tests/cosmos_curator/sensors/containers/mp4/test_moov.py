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
"""Tests for the faithful, struct-of-arrays ``moov`` decode in ``moov.py``.

Focus is on what makes this reader faithful rather than assembled: it never
resolves an absent ``stss``/``ctts`` into a default, and it never maps a
fourcc or profile byte to a friendly name.
"""

import struct
from collections.abc import Callable

import pytest

import cosmos_curator.sensors.containers.mp4.moov as st
from cosmos_curator.sensors.containers.mp4.box_primitives import BoxNotFoundError, MalformedBoxHeaderError, find_box
from cosmos_curator.sensors.containers.mp4.box_traversal import (
    BoxLocation,
    BoxScope,
    BoxTraversal,
    UuidCallbackError,
    UuidHandler,
)
from cosmos_curator.sensors.containers.mp4.moov_track import (
    AmbiguousSampleDescriptionError,
    MediaHeader,
    MovieHeader,
    StsdBox,
    TrackHeader,
    trak_track_id,
)
from tests.cosmos_curator.sensors.containers.mp4 import _box_fixtures as bf
from tests.cosmos_curator.sensors.containers.mp4._box_fixtures import pack_box as _box

_EXTRADATA = bytes([1, 0x42, 0xC0, 0x1E, 0xFF, 0xE1, 0, 0])


_NEXT_BOX = _box("free", bytes(64))


def test_parse_video_track_end_to_end() -> None:
    """A fully synthetic moov decodes into the expected SoA shape."""
    moov = bf.synthetic_moov(frame_count=4, keyframe_index=0, ctts_offset=None)

    table = st.parse_video_track(moov)

    assert table.timescale == 12288
    assert table.sample_description.fourcc == "avc1"
    assert table.sample_description.width == 640
    assert table.sample_description.height == 480
    assert table.sample_description.avc_profile_idc == 0x42
    assert table.sample_description.avc_constraint_flags == 0xC0
    assert table.sample_description.avc_level_idc == 0x1E
    assert table.dts_ticks.tolist() == [0, 512, 1024, 1536]
    assert table.size.tolist() == [1000, 1001, 1002, 1003]
    assert table.offset.tolist() == [5000, 6000, 7001, 8003]
    assert table.is_keyframe is not None
    assert table.is_keyframe.tolist() == [True, False, False, False]
    assert table.composition_offsets is None


def test_parse_video_track_leaves_is_keyframe_none_when_stss_is_absent() -> None:
    """No stss at all means this reader reports absence, not a defaulted all-True array."""
    moov = bf.synthetic_moov(frame_count=3, keyframe_index=None, ctts_offset=None)

    table = st.parse_video_track(moov)

    assert table.is_keyframe is None


def test_parse_video_track_carries_ctts_as_undecoded_run_length_pairs() -> None:
    """A nonzero ctts offset is carried through, not rejected and not folded into dts_ticks."""
    moov = bf.synthetic_moov(frame_count=2, keyframe_index=0, ctts_offset=2048)

    table = st.parse_video_track(moov)

    assert table.composition_offsets is not None
    assert table.composition_offsets.sample_counts.tolist() == [2]
    assert table.composition_offsets.sample_offsets.tolist() == [2048]
    # dts_ticks is untouched by the ctts offset -- combining them is a layer-2 decision.
    assert table.dts_ticks.tolist() == [0, 512]


def test_parse_video_track_carries_zero_offset_ctts_the_same_way_as_nonzero() -> None:
    """A present-but-zero ctts is not special-cased away -- it's still carried through as-is."""
    moov = bf.synthetic_moov(frame_count=2, keyframe_index=0, ctts_offset=0)

    table = st.parse_video_track(moov)

    assert table.composition_offsets is not None
    assert table.composition_offsets.sample_offsets.tolist() == [0]


def test_parse_video_track_rejects_ctts_whose_sample_count_disagrees_with_stts() -> None:
    """ISO/IEC 14496-12 8.6.1.3.3: CT(n) = DT(n) + CTTS(n) for the same samples stts defines.

    A ctts covering a different number of samples than stts is non-conformant
    -- refused outright, not silently truncated or left to crash a caller
    indexing past the shorter array.
    """
    moov = bf.synthetic_moov(frame_count=4, keyframe_index=0, ctts_offset=10, ctts_sample_count=3)

    with pytest.raises(st.MalformedCompositionOffsetError):
        st.parse_video_track(moov)


def test_parse_video_track_rejects_ctts_completing_its_entries_from_the_next_box() -> None:
    """A ctts storing one of its two entries must not take the second from the empty free box after it.

    Read as an entry, that box's header is a sample count of 8, which together with the stored 3
    matches stts's 11 samples, so the missing entry would otherwise pass every agreement check.
    """
    ctts = bf.pack_full_box("ctts", 0, struct.pack(">I", 2) + struct.pack(">Ii", 3, 512))
    moov = bf.synthetic_moov(
        frame_count=11, keyframe_index=0, ctts_offset=None, stbl_extra_children=ctts + _box("free", b"")
    )

    with pytest.raises(MalformedBoxHeaderError, match="declares 2 entries"):
        st.parse_video_track(moov)


def _ctts_content(version: int, entry_format: str, entries: list[tuple[int, int]]) -> bytes:
    """Pack ``ctts`` content (version/flags onward) holding *entries* packed as *entry_format*."""
    packed_entries = b"".join(struct.pack(entry_format, *entry) for entry in entries)
    return bytes([version, 0, 0, 0]) + struct.pack(">I", len(entries)) + packed_entries


@pytest.mark.parametrize("offset", [0x7FFFFFFF, 0x80000000, 0xFFFFFFFF])
def test_parse_ctts_reads_version_0_offsets_unsigned(offset: int) -> None:
    """Version 0 offsets keep their full unsigned range, big-endian, run by run."""
    content = _ctts_content(0, ">II", [(3, 512), (1, offset)])

    assert st.parse_ctts(content, 0, len(content)) == [(3, 512), (1, offset)]


@pytest.mark.parametrize("offset", [-1, -0x80000000, 0x7FFFFFFF])
def test_parse_ctts_reads_version_1_offsets_signed(offset: int) -> None:
    """Version 1 offsets are signed, so negative offsets survive."""
    content = _ctts_content(1, ">Ii", [(3, 512), (1, offset)])

    assert st.parse_ctts(content, 0, len(content)) == [(3, 512), (1, offset)]


@pytest.mark.parametrize("version", [0, 1])
@pytest.mark.parametrize("sample_count", [0x80000000, 0xFFFFFFFF])
def test_parse_ctts_reads_sample_counts_unsigned(version: int, sample_count: int) -> None:
    """Sample counts are unsigned in every supported version."""
    content = _ctts_content(version, ">II", [(sample_count, 7)])

    assert st.parse_ctts(content, 0, len(content)) == [(sample_count, 7)]


@pytest.mark.parametrize("version", [2, 255])
def test_parse_ctts_rejects_undefined_versions(version: int) -> None:
    """Only versions 0 and 1 define an entry layout; any other is refused, not guessed."""
    content = _ctts_content(version, ">II", [(1, 512)])

    with pytest.raises(st.MalformedCompositionOffsetError, match=f"ctts version {version}"):
        st.parse_ctts(content, 0, len(content))


def test_parse_ctts_checks_header_bounds_before_version() -> None:
    """A truncated header is malformed regardless of the version byte it holds."""
    with pytest.raises(MalformedBoxHeaderError):
        st.parse_ctts(bytes([2, 0, 0, 0]) + _NEXT_BOX, 0, 4)


def test_parse_video_track_rejects_undefined_ctts_version() -> None:
    """An undefined ctts version surfaces as an unindexable video, not a misread offset."""
    ctts = bf.pack_box("ctts", _ctts_content(2, ">II", [(2, 512)]))
    moov = bf.synthetic_moov(frame_count=2, keyframe_index=0, ctts_offset=None, stbl_extra_children=ctts)

    with pytest.raises(st.MalformedCompositionOffsetError):
        st.parse_video_track(moov)


def test_parse_video_track_rejects_stsz_sample_count_disagreeing_with_stts() -> None:
    """Stsz declaring fewer samples than stts defines is non-conformant, not silently truncated.

    Nothing else cross-checks stts/stsz/stsc agreement, so a mismatch here would otherwise
    reach VideoTrack with size shorter than dts_ticks and fail confusingly several layers up.
    """
    moov = bf.synthetic_moov(frame_count=4, keyframe_index=0, ctts_offset=None, stsz_sample_count=3)

    with pytest.raises(st.MalformedSampleTableError):
        st.parse_video_track(moov)


def test_parse_video_track_rejects_stsc_expansion_disagreeing_with_stts() -> None:
    """stsc/stco expanding to fewer offsets than stts defines is non-conformant, not silently truncated.

    Mirrors the stsz check: a single chunk declaring fewer samples-per-chunk than the
    track's total sample count expands to too few byte offsets for the frame count.
    """
    moov = bf.synthetic_moov(frame_count=4, keyframe_index=0, ctts_offset=None, stsc_samples_per_chunk=2)

    with pytest.raises(st.MalformedSampleTableError):
        st.parse_video_track(moov)


def test_parse_video_track_reports_undecoded_fourcc_not_a_friendly_codec_name() -> None:
    """The sample entry's own box type is kept verbatim -- no avc1/avc3 -> "h264" mapping."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None)

    table = st.parse_video_track(moov)

    assert table.sample_description.fourcc == "avc1"


def test_parse_video_track_leaves_avc_fields_none_for_an_entry_without_a_config_box() -> None:
    """An hev1 entry with no hvcC at all yields width/height but no profile/level -- no guess is made."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, fourcc="hevc")

    table = st.parse_video_track(moov)

    assert table.sample_description.fourcc == "hev1"
    assert table.sample_description.width == 640
    assert table.sample_description.extradata == b""
    assert table.sample_description.avc_profile_idc is None
    assert table.sample_description.avc_level_idc is None
    assert table.sample_description.nal_length_size is None
    assert table.sample_description.chroma_format_idc is None
    assert table.sample_description.buffer_size_db is None
    assert table.sample_description.stsd_extension_boxes == ()


def test_parse_video_track_rejects_a_non_moov_box() -> None:
    """A buffer that isn't a moov box at all fails loudly, not with a confusing downstream error."""
    not_moov = _box("free", b"payload")

    with pytest.raises(BoxNotFoundError):
        st.parse_video_track(not_moov)


def test_parse_video_track_raises_malformed_box_header_error_on_truncated_content() -> None:
    """A moov cut short partway through parsing (not just at the header) is refused, not crashed on."""
    moov = bf.synthetic_moov(frame_count=4, keyframe_index=0, ctts_offset=None)
    truncated = moov[: len(moov) // 2]

    with pytest.raises(MalformedBoxHeaderError, match="ran out mid-parse"):
        st.parse_video_track(truncated)


def test_parse_video_track_arrays_are_read_only() -> None:
    """Every array field comes back as a read-only view, per the sensor library's own convention."""
    moov = bf.synthetic_moov(frame_count=2, keyframe_index=0, ctts_offset=2048)

    table = st.parse_video_track(moov)

    assert table.dts_ticks.flags.writeable is False
    assert table.offset.flags.writeable is False
    assert table.size.flags.writeable is False
    assert table.is_keyframe is not None
    assert table.is_keyframe.flags.writeable is False
    assert table.composition_offsets is not None
    assert table.composition_offsets.sample_counts.flags.writeable is False
    assert table.composition_offsets.sample_offsets.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        table.dts_ticks[0] = 999


def test_parse_video_track_multi_chunk_offsets() -> None:
    """Offset assembly across multiple stsc groups and chunks still works under the SoA reader."""
    width, height = 640, 480
    extradata = bytes([1, 0x42, 0xC0, 0x1E])
    stsd = bf.avc1_stsd(width, height, extradata)
    stts = bf.pack_full_box("stts", 0, struct.pack(">I", 1) + struct.pack(">II", 4, 512))
    sizes = [10, 20, 30, 40]
    stsz = bf.pack_full_box("stsz", 0, struct.pack(">II", 0, 4) + struct.pack(">IIII", *sizes))
    # Two stsc groups: chunk 1 has 2 samples, chunks 2+ have 1 sample each.
    stsc = bf.pack_full_box("stsc", 0, struct.pack(">I", 2) + struct.pack(">IIIIII", 1, 2, 1, 2, 1, 1))
    stco = bf.pack_full_box("stco", 0, struct.pack(">I", 3) + struct.pack(">III", 1000, 2000, 3000))
    stbl = _box("stbl", stsd + stts + stsz + stsc + stco)
    minf = _box("minf", stbl)
    mdhd = bf.pack_full_box("mdhd", 0, struct.pack(">III", 0, 0, 12288) + struct.pack(">I", 4 * 512))
    mdia = _box("mdia", mdhd + minf)
    trak = _box("trak", bf.tkhd_box() + mdia)
    moov = _box("moov", bf.mvhd_box() + trak)

    table = st.parse_video_track(moov)

    assert table.offset.tolist() == [1000, 1010, 2000, 3000]


def test_parse_video_track_decodes_avcc_extension_fields_for_high_profile() -> None:
    """A real, hand-decoded High-profile avcC's extension fields decode exactly as verified by hand."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, extradata=bf.avcc_extradata(100))

    sd = st.parse_video_track(moov).sample_description

    assert sd.avc_profile_idc == 100
    assert sd.nal_length_size == 4
    assert sd.chroma_format_idc == 1
    assert sd.bit_depth_luma_minus8 == 0
    assert sd.bit_depth_chroma_minus8 == 0


def test_parse_video_track_extension_fields_none_for_high_profile_with_no_extension_bytes() -> None:
    """High profile alone isn't enough -- the extension bytes still have to actually be present."""
    moov = bf.synthetic_moov(
        frame_count=1, keyframe_index=0, ctts_offset=None, extradata=bf.avcc_extradata(100, include_extension=False)
    )

    sd = st.parse_video_track(moov).sample_description

    assert sd.avc_profile_idc == 100
    assert sd.chroma_format_idc is None
    assert sd.bit_depth_luma_minus8 is None
    assert sd.bit_depth_chroma_minus8 is None


def test_parse_video_track_extension_fields_none_below_high_profile_even_with_trailing_bytes() -> None:
    """Trailing bytes after PPS are not misread as the extension when profile_idc < 100."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, extradata=bf.avcc_extradata(66))

    sd = st.parse_video_track(moov).sample_description

    assert sd.avc_profile_idc == 66
    assert sd.chroma_format_idc is None
    assert sd.bit_depth_luma_minus8 is None
    assert sd.bit_depth_chroma_minus8 is None


def test_parse_video_track_btrt_present() -> None:
    """A btrt sibling of avcC decodes into the three undecoded bitrate fields."""
    btrt = _box("btrt", struct.pack(">III", 422464, 79977840, 481704))
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, stsd_extra_children=btrt)

    sd = st.parse_video_track(moov).sample_description

    assert sd.buffer_size_db == 422464
    assert sd.max_bitrate_bps == 79977840
    assert sd.avg_bitrate_bps == 481704


def test_parse_video_track_btrt_absent() -> None:
    """No btrt sibling means None, not a raised error."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None)

    sd = st.parse_video_track(moov).sample_description

    assert sd.buffer_size_db is None
    assert sd.max_bitrate_bps is None
    assert sd.avg_bitrate_bps is None


def test_parse_video_track_stsd_extension_boxes_present() -> None:
    """A uuid sibling of avcC/btrt is captured verbatim as an (extension_type, payload) pair."""
    uuid = bf.uuid_box(b"usrdef_gopsize\x00\x00", struct.pack(">I", 5))
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, stsd_extra_children=uuid)

    sd = st.parse_video_track(moov).sample_description

    assert sd.stsd_extension_boxes == ((b"usrdef_gopsize\x00\x00", struct.pack(">I", 5)),)


def test_parse_video_track_stsd_extension_boxes_empty_when_absent() -> None:
    """No uuid sibling means an empty tuple, not None."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None)

    sd = st.parse_video_track(moov).sample_description

    assert sd.stsd_extension_boxes == ()


def test_parse_video_track_raises_ambiguous_sample_description_for_multiple_entries() -> None:
    """stsd.entry_count > 1 refuses outright rather than parsing only the first entry silently."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, stsd_entry_count=2)

    with pytest.raises(AmbiguousSampleDescriptionError):
        st.parse_video_track(moov)


def test_parse_video_track_raises_box_not_found_for_an_stsd_with_no_entries() -> None:
    """stsd.entry_count == 0 leaves no sample description to parse, rather than reading the bytes after the count."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, stsd_entry_count=0)

    with pytest.raises(BoxNotFoundError, match="no sample-description entry"):
        st.parse_video_track(moov)


def _parse_stsd(stsd: bytes, following: bytes = b"") -> StsdBox:
    """Parse the ``avc1`` entry of *stsd*, followed in the buffer by *following* sibling boxes."""
    buf = stsd + following
    return StsdBox.parse(buf, BoxTraversal(buf), BoxScope(8, len(stsd), ("stsd",)), "avc1")


def test_stsd_entry_extending_past_stsd_cannot_take_extradata_from_a_sibling() -> None:
    """An avc1 entry whose size runs past stsd must not pick up the avcC sitting after stsd as its own."""
    fields = bf.visual_sample_entry_fields(640, 480)
    avcc = _box("avcC", _EXTRADATA)
    entry = struct.pack(">I", 8 + len(fields) + len(avcc)) + b"avc1" + fields

    with pytest.raises(MalformedBoxHeaderError, match="past stsd's end"):
        _parse_stsd(bf.stsd_box(entry), avcc)


def test_stsd_entry_shorter_than_its_fixed_fields_is_refused() -> None:
    """An avc1 entry too short for VisualSampleEntry's fixed fields must not read them from the next box."""
    entry = _box("avc1", bf.visual_sample_entry_fields(640, 480)[:-1])

    with pytest.raises(MalformedBoxHeaderError, match="fewer than VisualSampleEntry's 78-byte fixed fields"):
        _parse_stsd(bf.stsd_box(entry), _NEXT_BOX)


def test_stsd_btrt_shorter_than_its_fields_is_refused() -> None:
    """A btrt holding two of its three fields must not read the third from the box after stsd."""
    btrt = _box("btrt", struct.pack(">II", 422464, 79977840))
    entry = _box("avc1", bf.visual_sample_entry_fields(640, 480) + btrt)

    with pytest.raises(MalformedBoxHeaderError):
        _parse_stsd(bf.stsd_box(entry), _NEXT_BOX)


def test_parse_video_track_rejects_a_to_end_sized_sample_entry() -> None:
    """A size-0 sample entry is refused, as libav refuses it, rather than run to stsd's end before the stts."""
    moov = bytearray(bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None))
    stsd_start, _stsd_end = find_box(moov, ("moov", "trak", "mdia", "minf", "stbl", "stsd"), 0, len(moov))
    struct.pack_into(">I", moov, stsd_start + 8, 0)

    with pytest.raises(MalformedBoxHeaderError, match="32-bit size form"):
        st.parse_video_track(bytes(moov))


def test_stsd_entry_in_the_64_bit_size_form_is_refused() -> None:
    """A size-1 sample entry with an otherwise valid largesize is refused, as libav refuses it."""
    entry = bf.pack_extended_box("avc1", bf.visual_sample_entry_fields(320, 240) + _box("avcC", _EXTRADATA))

    with pytest.raises(MalformedBoxHeaderError, match="32-bit size form"):
        _parse_stsd(bf.stsd_box(entry), _NEXT_BOX)


@pytest.mark.parametrize("following", [b"", _NEXT_BOX], ids=["end of buffer", "next box"])
def test_stsd_entry_with_a_size_1_header_and_no_largesize_is_refused(following: bytes) -> None:
    """A size-1 entry ending after its type is malformed, without reading a largesize past stsd."""
    with pytest.raises(MalformedBoxHeaderError, match="32-bit size form"):
        _parse_stsd(bf.stsd_box(struct.pack(">I", 1) + b"avc1"), following)


def test_parse_video_track_movie_and_track_header_version_0() -> None:
    """A version-0 mvhd/tkhd decodes creation/modification time and the track's own display size."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, mvhd_version=0, tkhd_version=0)

    table = st.parse_video_track(moov)

    assert table.movie_header.creation_time == 0
    assert table.movie_header.modification_time == 0
    assert table.track_header.matrix == bf.TKHD_MATRIX_IDENTITY
    assert table.track_header.width == 640 << 16
    assert table.track_header.height == 480 << 16


def test_parse_video_track_movie_and_track_header_version_1() -> None:
    """A version-1 (64-bit time) mvhd/tkhd decodes through the same fields."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, mvhd_version=1, tkhd_version=1)

    table = st.parse_video_track(moov)

    assert table.movie_header.creation_time == 0
    assert table.movie_header.modification_time == 0
    assert table.track_header.width == 640 << 16
    assert table.track_header.height == 480 << 16


@pytest.mark.parametrize("version", [0, 1])
def test_track_header_preserves_unsigned_track_id(version: int) -> None:
    """Native track IDs use all 32 bits, independently of the header's time-field version."""
    moov = bytearray(bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, tkhd_version=version))
    start, _end = find_box(moov, ("moov", "trak", "tkhd"), 0, len(moov))
    track_id = 0xF0000001
    struct.pack_into(">I", moov, start + (20 if version == 1 else 12), track_id)

    track = st.parse_video_track(bytes(moov))

    assert track.track_header.track_id == track_id


def _mdhd_content(version: int) -> bytes:
    """Pack a ``mdhd``'s content with timescale 12288 and duration 4096 in the *version* layout."""
    if version == 1:
        return bytes([1, 0, 0, 0]) + struct.pack(">QQIQ", 0, 0, 12288, 4096)
    return bytes([0, 0, 0, 0]) + struct.pack(">IIII", 0, 0, 12288, 4096)


_HEADER_CASES = [
    pytest.param(
        MovieHeader.parse,
        lambda version: bf.mvhd_box(version=version, creation_time=1, modification_time=2)[8:],
        MovieHeader(creation_time=1, modification_time=2),
        id="mvhd",
    ),
    pytest.param(
        TrackHeader.parse,
        lambda version: bf.tkhd_box(version=version)[8:],
        TrackHeader(
            track_id=1,
            creation_time=0,
            modification_time=0,
            matrix=bf.TKHD_MATRIX_IDENTITY,
            width=640 << 16,
            height=480 << 16,
        ),
        id="tkhd",
    ),
    pytest.param(MediaHeader.parse, _mdhd_content, MediaHeader(timescale=12288, duration=4096), id="mdhd"),
]


@pytest.mark.parametrize("version", [0, 1])
@pytest.mark.parametrize(("parse", "content", "expected"), _HEADER_CASES)
def test_header_box_parses_exactly_the_fields_it_holds(
    parse: Callable[[bytes, int, int], object], content: Callable[[int], bytes], expected: object, version: int
) -> None:
    """A minimal header box holding just the fields read parses, ignoring the box after it."""
    payload = content(version)

    assert parse(payload + _NEXT_BOX, 0, len(payload)) == expected


@pytest.mark.parametrize("version", [0, 1])
@pytest.mark.parametrize("held", ["version/flags", "fields"])
@pytest.mark.parametrize(("parse", "content"), [pytest.param(*case.values[:2], id=case.id) for case in _HEADER_CASES])
def test_truncated_header_box_cannot_read_fields_from_the_next_box(
    parse: Callable[[bytes, int, int], object], content: Callable[[int], bytes], held: str, version: int
) -> None:
    """A header box missing part of its version/flags, or the last byte of its fields, is refused."""
    payload = content(version)
    payload = payload[:3] if held == "version/flags" else payload[:-1]

    with pytest.raises(MalformedBoxHeaderError):
        parse(payload + _NEXT_BOX, 0, len(payload))


@pytest.mark.parametrize(("version", "track_id_end"), [(0, 16), (1, 24)])
def test_trak_track_id_reads_only_within_tkhd(version: int, track_id_end: int) -> None:
    """A tkhd ending at its track ID is enough; one byte short must not take the ID from the next box."""
    tkhd_content = bf.tkhd_box(version=version)[8:]
    trak = _box("tkhd", tkhd_content[:track_id_end]) + _NEXT_BOX
    short_trak = _box("tkhd", tkhd_content[: track_id_end - 1]) + _NEXT_BOX

    assert trak_track_id(trak, 0, len(trak)) == 1
    with pytest.raises(MalformedBoxHeaderError):
        trak_track_id(short_trak, 0, len(short_trak))


def test_parse_video_track_moov_extension_boxes_captures_direct_children_only() -> None:
    """Two moov-level uuid boxes are both captured; a stsd-level one is not double-counted into this list."""
    uuid_a = bf.uuid_box(b"a" * 16, b"1111")
    uuid_b = bf.uuid_box(b"b" * 16, b"2222")
    stsd_uuid = bf.uuid_box(b"c" * 16, b"3333")
    moov = bf.synthetic_moov(
        frame_count=1,
        keyframe_index=0,
        ctts_offset=None,
        stsd_extra_children=stsd_uuid,
        moov_extra_children=uuid_a + uuid_b,
    )

    table = st.parse_video_track(moov)

    assert set(table.moov_extension_boxes) == {(b"a" * 16, b"1111"), (b"b" * 16, b"2222")}
    assert table.sample_description.stsd_extension_boxes == ((b"c" * 16, b"3333"),)


def test_parse_video_track_elst_bytes_present() -> None:
    """A track with an edts/elst carries its own bytes through verbatim, header included."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, include_elst=True)

    table = st.parse_video_track(moov)

    assert table.elst_bytes is not None
    assert table.elst_bytes[4:8] == b"elst"


def test_parse_video_track_elst_bytes_absent() -> None:
    """A track with no edts at all carries None, not an empty placeholder."""
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None)

    table = st.parse_video_track(moov)

    assert table.elst_bytes is None


def test_chunk_offsets_falls_back_to_co64_when_stco_is_absent() -> None:
    """A stbl with co64 but no stco (the >4GB shape) still yields chunk offsets, via the 64-bit path."""
    entries = [5_000_000_000, 5_000_001_000]  # past stco's own 32-bit range
    co64 = bf.pack_full_box("co64", 0, struct.pack(">I", len(entries)) + struct.pack(">2Q", *entries))
    stbl = _box("stbl", co64)

    offsets = st._chunk_offsets(stbl, BoxTraversal(stbl), BoxScope(8, len(stbl), ("stbl",)))

    assert offsets == entries


def test_chunk_offsets_prefers_stco_when_both_are_present() -> None:
    """``stco`` is tried first -- a stbl carrying both (never expected in practice) uses the 32-bit one."""
    stco = bf.pack_full_box("stco", 0, struct.pack(">I", 1) + struct.pack(">I", 1234))
    co64 = bf.pack_full_box("co64", 0, struct.pack(">I", 1) + struct.pack(">Q", 5_000_000_000))
    stbl = _box("stbl", stco + co64)

    offsets = st._chunk_offsets(stbl, BoxTraversal(stbl), BoxScope(8, len(stbl), ("stbl",)))

    assert offsets == [1234]


@pytest.mark.parametrize("error_type", [IndexError, struct.error, RuntimeError, ValueError])
def test_uuid_callback_errors_are_not_malformed_mp4_data(error_type: type[Exception]) -> None:
    """Handler failures remain distinct from standard buffer-read failures."""
    identifier = b"1234567890abcdef"
    moov = bf.synthetic_moov(
        frame_count=1,
        keyframe_index=0,
        ctts_offset=None,
        stbl_extra_children=bf.uuid_box(identifier, b"payload"),
    )
    error = error_type("handler failed")

    def fail(_payload: bytes, _box: BoxLocation) -> None:
        raise error

    handler = UuidHandler(identifier, frozenset({("moov", "trak", "mdia", "minf", "stbl")}), fail)
    with pytest.raises(UuidCallbackError) as caught:
        st.parse_video_track(moov, uuid_handlers=[handler])
    assert caught.value.error is error
    assert caught.value.__cause__ is error


@pytest.mark.parametrize("tkhd_version", [0, 1])
def test_uuid_handlers_follow_selected_video_scopes(tkhd_version: int) -> None:
    """Handlers receive video track context and leave preserved UUID bytes unchanged."""
    identifier = b"1234567890abcdef"
    events: list[tuple[bytes, BoxLocation]] = []
    moov = bf.synthetic_moov(
        frame_count=2,
        keyframe_index=0,
        ctts_offset=None,
        tkhd_version=tkhd_version,
        stbl_extra_children=bf.uuid_box(identifier, b"frames"),
        stsd_extra_children=bf.uuid_box(identifier, b"description"),
        moov_extra_children=bf.uuid_box(identifier, b"movie"),
    )
    paths = frozenset(
        {("moov",), ("moov", "trak", "mdia", "minf", "stbl"), ("moov", "trak", "mdia", "minf", "stbl", "stsd", "avc1")}
    )
    handler = UuidHandler(identifier, paths, lambda payload, box: events.append((payload, box)))
    track = st.parse_video_track(moov, uuid_handlers=[handler])
    assert len(events) == 3
    by_payload = dict(events)
    assert by_payload[b"movie"].parent.track_id is None
    assert by_payload[b"frames"].parent.track_id == 1
    assert by_payload[b"description"].parent.track_id == 1
    assert track.moov_extension_boxes == ((identifier, b"movie"),)
    assert track.sample_description.stsd_extension_boxes == ((identifier, b"description"),)
    assert track.size.tolist() == st.parse_video_track(moov).size.tolist()


def test_uuid_handlers_do_not_run_for_unselected_tracks() -> None:
    """An unselected track's UUID boxes cannot contribute to the video index."""
    identifier = b"1234567890abcdef"
    events: list[bytes] = []
    video = bf.synthetic_moov(
        frame_count=1, keyframe_index=0, ctts_offset=None, stbl_extra_children=bf.uuid_box(identifier, b"video")
    )
    other = video.replace(b"avc1", b"mp4a").replace(b"video", b"audio")
    start, end = find_box(other, ("trak",), 8, len(other))
    moov = _box("moov", _box("trak", other[start:end]) + video[8:])
    handler = UuidHandler(
        identifier, frozenset({("moov", "trak", "mdia", "minf", "stbl")}), lambda payload, _box: events.append(payload)
    )
    st.parse_video_track(moov, uuid_handlers=[handler])
    assert events == [b"video"]


@pytest.mark.parametrize("parent", ["mdia", "minf"])
def test_uuid_handlers_visit_intermediate_track_containers(parent: str) -> None:
    """Track-container UUIDs dispatch exactly once with the selected track identity."""
    identifier = b"1234567890abcdef"
    payload = b"track timing"
    extras = {f"{parent}_extra_children": bf.uuid_box(identifier, payload)}
    moov = bf.synthetic_moov(frame_count=1, keyframe_index=0, ctts_offset=None, **extras)
    events: list[tuple[bytes, BoxLocation]] = []
    parent_path = ("moov", "trak", "mdia") + (("minf",) if parent == "minf" else ())
    handler = UuidHandler(identifier, frozenset({parent_path}), lambda value, box: events.append((value, box)))

    track = st.parse_video_track(moov, uuid_handlers=[handler])

    assert track.size.tolist()
    assert len(events) == 1
    assert events[0][0] == payload
    assert events[0][1].parent.path == parent_path
    assert events[0][1].parent.track_id == 1
    assert events[0][1].parent.fragment_index is None
