# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject compact sample-count bombs before per-sample work, using source bounds."""

import struct
from collections.abc import Callable
from unittest.mock import Mock

import pytest

import cosmos_curator.sensors.containers.mp4.fragment_table as ft
from cosmos_curator.sensors.containers.mp4 import moov
from cosmos_curator.sensors.containers.mp4.box_primitives import MalformedBoxHeaderError, find_box
from cosmos_curator.sensors.containers.mp4.errors import InvalidFrameByteRangeError, UnindexableVideoError
from tests.cosmos_curator.sensors.containers.mp4 import _box_fixtures as bf


def _fragment(count: int, *, size: int = 20, offset: int = 32, explicit_sizes: list[int] | None = None) -> bytes:
    flags = ft._TRUN_DATA_OFFSET_PRESENT
    if explicit_sizes is not None:
        flags |= ft._TRUN_SAMPLE_SIZE_PRESENT
    payload = struct.pack(">IIi", flags, count, offset)
    if explicit_sizes is not None:
        payload += struct.pack(f">{len(explicit_sizes)}I", *explicit_sizes)
    trun = bf.pack_box("trun", payload)
    tfhd = bf.pack_box("tfhd", struct.pack(">IIIII", 0x020038, 1, 10, size, 0))
    return bf.pack_moof(bf.pack_box("traf", tfhd + bf.real_tfdt(base_media_decode_time=0) + trun))


@pytest.mark.parametrize("count", [100, 0xFFFFFFFF])
def test_stts_rejected_before_timestamp_expansion(count: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A forged stts cannot expand before its compact count agrees with stsz."""
    buf = bytearray(bf.synthetic_moov(frame_count=2, keyframe_index=0, ctts_offset=None))
    start, _end = find_box(buf, ("moov", "trak", "mdia", "minf", "stbl", "stts"), 0, len(buf))
    struct.pack_into(">I", buf, start + 8, count)
    arange = Mock(side_effect=AssertionError("timestamp expansion reached"))
    monkeypatch.setattr(moov.np, "arange", arange)
    with pytest.raises(UnindexableVideoError):
        moov.parse_video_track(bytes(buf), file_size=10_000)
    arange.assert_not_called()


@pytest.mark.parametrize("size", [0, 20])
def test_default_only_trun_bomb_rejected_before_first_sample(size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Huge counts with zero or positive defaults fail before any sample yield."""
    sample_value = Mock(side_effect=AssertionError("sample expansion reached"))
    monkeypatch.setattr(ft, "_sample_value", sample_value)
    with pytest.raises(UnindexableVideoError):
        ft.parse_fragment_table(
            bf.synthetic_fragmented_moov(), [(1000, _fragment(0xFFFFFFFF, size=size))], file_size=2000
        )
    sample_value.assert_not_called()


@pytest.mark.parametrize("file_size", [1071, 1072])
def test_default_run_checks_exact_source_boundary(file_size: int) -> None:
    """The second sample ends at 1072; equality at EOF is valid."""
    args = (bf.synthetic_fragmented_moov(), [(1000, _fragment(2))])
    if file_size == 1072:
        assert ft.parse_fragment_table(*args, file_size=file_size).size.tolist() == [20, 20]
    else:
        with pytest.raises(UnindexableVideoError):
            ft.parse_fragment_table(*args, file_size=file_size)


@pytest.mark.parametrize("offset", [-1001, 1001])
def test_default_run_rejects_invalid_start(offset: int) -> None:
    """Negative and past-EOF starts cannot make a range check pass."""
    with pytest.raises(UnindexableVideoError):
        ft.parse_fragment_table(bf.synthetic_fragmented_moov(), [(1000, _fragment(1, offset=offset))], file_size=2000)


def test_unused_zero_defaults_are_accepted() -> None:
    """Explicit positive trun sizes override a zero tfhd and zero trex default."""
    track = ft.parse_fragment_table(
        bf.synthetic_fragmented_moov(), [(1000, _fragment(2, size=0, explicit_sizes=[10, 20]))], file_size=1062
    )
    assert track.size.tolist() == [10, 20]


@pytest.mark.parametrize("offset", [-1001, 1001, 981])
def test_explicit_sample_ranges_must_fit_source(offset: int) -> None:
    """Reject negative starts, past-EOF starts, and a later sample crossing EOF."""
    with pytest.raises(InvalidFrameByteRangeError):
        ft.parse_fragment_table(
            bf.synthetic_fragmented_moov(),
            [(1000, _fragment(2, offset=offset, explicit_sizes=[10, 20]))],
            file_size=2000,
        )


@pytest.mark.parametrize("file_size", [None, 1062])
def test_explicit_samples_allow_exact_eof_and_zero_sizes(file_size: int | None) -> None:
    """Explicit sizes remain usable without source bounds and may include empty samples at EOF."""
    track = ft.parse_fragment_table(
        bf.synthetic_fragmented_moov(),
        [(1000, _fragment(3, explicit_sizes=[10, 20, 0]))],
        file_size=file_size,
    )
    assert track.offset.tolist() == [1032, 1042, 1062]
    assert track.size.tolist() == [10, 20, 0]


def test_used_zero_tfhd_size_does_not_fall_back_to_trex() -> None:
    """An explicit tfhd zero wins precedence and is rejected, even with a positive trex size."""
    buf = bytearray(bf.synthetic_fragmented_moov())
    start, _end = find_box(buf, ("moov", "mvex", "trex"), 0, len(buf))
    struct.pack_into(">I", buf, start + 16, 20)
    with pytest.raises(ft.FragmentLayoutUnsupportedError, match="sample size must be positive"):
        ft.parse_fragment_table(bytes(buf), [(1000, _fragment(2, size=0))], file_size=2000)


def test_default_run_requires_source_size() -> None:
    """A box-only caller must supply a trusted bound for compact default expansion."""
    with pytest.raises(ValueError, match="file_size is required"):
        ft.parse_fragment_table(bf.synthetic_fragmented_moov(), [(1000, _fragment(2))])


@pytest.mark.parametrize("file_size", [39, 40])
def test_constant_stsz_checked_before_repeat(file_size: int) -> None:
    """Constant-size stsz has the same multiplication risk as default-only trun."""
    buf = struct.pack(">III", 0, 20, 2)
    if file_size == 40:
        assert moov.parse_stsz(buf, 0, len(buf), file_size=file_size) == [20, 20]
    else:
        with pytest.raises(UnindexableVideoError):
            moov.parse_stsz(buf, 0, len(buf), file_size=file_size)


@pytest.mark.parametrize("sample_size", [1, 20])
def test_matching_stts_and_constant_stsz_bomb(sample_size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Matching attacker counts cannot bypass validation by agreeing with each other."""
    buf = bytearray(bf.synthetic_moov(frame_count=2, keyframe_index=0, ctts_offset=None))
    path = ("moov", "trak", "mdia", "minf", "stbl")
    start, _end = find_box(buf, (*path, "stts"), 0, len(buf))
    struct.pack_into(">II", buf, start + 8, 0xFFFFFFFF, 1)
    start, _end = find_box(buf, (*path, "stsz"), 0, len(buf))
    struct.pack_into(">II", buf, start + 4, sample_size, 0xFFFFFFFF)
    arange = Mock(side_effect=AssertionError("timestamp expansion reached"))
    monkeypatch.setattr(moov.np, "arange", arange)
    assert len(buf) < 1024
    with pytest.raises(InvalidFrameByteRangeError):
        moov.parse_video_track(bytes(buf), file_size=len(buf))
    arange.assert_not_called()


def test_no_fixed_sample_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """A source-backed count above the former cap reaches expansion without allocating it."""
    sample_value = Mock(side_effect=RuntimeError("validated expansion"))
    monkeypatch.setattr(ft, "_sample_value", sample_value)
    count = 1_000_001
    with pytest.raises(RuntimeError, match="validated expansion"):
        ft.parse_fragment_table(bf.synthetic_fragmented_moov(), [(1000, _fragment(count))], file_size=1032 + count * 20)


def test_constant_stsz_requires_source_size() -> None:
    """Missing storage bounds cannot leave the constant-size allocation unguarded."""
    buf = struct.pack(">III", 0, 20, 0xFFFFFFFF)
    with pytest.raises(ValueError, match="file_size is required"):
        moov.parse_stsz(buf, 0, len(buf))


def test_variable_stsz_cannot_borrow_sibling_bytes() -> None:
    """Keep explicit-size expansion within the stsz box, not the whole moov."""
    buf = struct.pack(">IIIII", 0, 0, 2, 10, 20)
    with pytest.raises(MalformedBoxHeaderError):
        moov.parse_stsz(buf, 0, len(buf) - 4, file_size=1000)


def test_truncated_stsz_cannot_borrow_count_from_next_box() -> None:
    """A stsz shorter than its 12-byte header must not read its count from the following box."""
    buf = struct.pack(">II", 0, 20) + struct.pack(">I", 12) + b"free"
    with pytest.raises(MalformedBoxHeaderError):
        moov.parse_stsz(buf, 0, 8, file_size=1000)


_NEXT_BOX = bf.pack_box("free", bytes(64))


_TABLE_CASES = [
    pytest.param(moov.parse_ctts, ">II", [(3, 512), (8, 1024)], [(3, 512), (8, 1024)], id="ctts"),
    pytest.param(moov.parse_stss, ">I", [(1,), (5,)], {1, 5}, id="stss"),
    pytest.param(moov.parse_stco, ">I", [(100,), (200,)], [100, 200], id="stco"),
    pytest.param(moov.parse_co64, ">Q", [(1 << 33,), (1 << 34,)], [1 << 33, 1 << 34], id="co64"),
    pytest.param(moov.parse_stsc, ">III", [(1, 2, 1), (3, 1, 1)], [(1, 2, 1), (3, 1, 1)], id="stsc"),
]


def _table_payload(entry_format: str, entries: list[tuple[int, ...]], *, stored: int) -> bytes:
    """Pack a table declaring every entry in *entries* but holding only the first *stored*."""
    return struct.pack(">II", 0, len(entries)) + b"".join(struct.pack(entry_format, *e) for e in entries[:stored])


@pytest.mark.parametrize("parse", [pytest.param(case.values[0], id=case.id) for case in _TABLE_CASES])
def test_truncated_table_header_cannot_borrow_count_from_next_box(parse: Callable[[bytes, int, int], object]) -> None:
    """A table shorter than its version/flags and entry_count must not read its count from the following box."""
    with pytest.raises(MalformedBoxHeaderError):
        parse(bytes(4) + _NEXT_BOX, 0, 4)


@pytest.mark.parametrize(("parse", "entry_format", "entries", "expected"), _TABLE_CASES)
def test_table_entries_cannot_extend_into_next_box(
    parse: Callable[[bytes, int, int], object], entry_format: str, entries: list[tuple[int, ...]], expected: object
) -> None:
    """A table storing fewer entries than it declares must not complete them from the following box."""
    del expected
    payload = _table_payload(entry_format, entries, stored=len(entries) - 1)
    with pytest.raises(MalformedBoxHeaderError):
        parse(payload + _NEXT_BOX, 0, len(payload))


@pytest.mark.parametrize(("parse", "entry_format", "entries", "expected"), _TABLE_CASES)
def test_table_entries_exactly_filling_their_box_parse(
    parse: Callable[[bytes, int, int], object], entry_format: str, entries: list[tuple[int, ...]], expected: object
) -> None:
    """Entries ending exactly at the box end are read in full, ignoring the following box."""
    payload = _table_payload(entry_format, entries, stored=len(entries))
    assert parse(payload + _NEXT_BOX, 0, len(payload)) == expected


_TWO_ENTRY_TABLE = _table_payload(">II", [(3, 512), (8, 1024)], stored=2)


_STSC_TABLE = _table_payload(">III", [(1, 2, 1), (3, 1, 1)], stored=2)


#: ``(box_type, payload, entry_bytes)``: a well-formed table and the width of its last entry.
_STBL_TABLE_CASES = [
    pytest.param("stts", _TWO_ENTRY_TABLE, 8, id="stts"),
    pytest.param("ctts", _TWO_ENTRY_TABLE, 8, id="ctts"),
    pytest.param("stss", _table_payload(">I", [(1,), (5,)], stored=2), 4, id="stss"),
    pytest.param("stsc", _STSC_TABLE, 12, id="stsc"),
    # libav's own stsc check allows a final entry missing its last 4-byte field.
    pytest.param("stsc", _STSC_TABLE, 4, id="stsc final field"),
    pytest.param("stco", _table_payload(">I", [(100,), (200,)], stored=2), 4, id="stco"),
    pytest.param("co64", _table_payload(">Q", [(1 << 33,), (1 << 34,)], stored=2), 8, id="co64"),
    pytest.param("stsz", struct.pack(">IIIII", 0, 0, 2, 10, 20), 4, id="stsz"),
    pytest.param("stz2", struct.pack(">I3xBIHH", 0, 16, 2, 10, 20), 2, id="stz2 16-bit"),
    # Three 4-bit entries take 12 bits, padded to two bytes.
    pytest.param("stz2", struct.pack(">I3xBI", 0, 4, 3) + bytes([0x12, 0x30]), 1, id="stz2 4-bit"),
]


def _stbl_content(*tables: tuple[str, bytes]) -> bytes:
    """Pack ``stbl`` content holding each ``(box_type, payload)`` table, then a box whose bytes could complete them."""
    return b"".join(bf.pack_box(box_type, payload) for box_type, payload in tables) + _NEXT_BOX


@pytest.mark.parametrize("trailing", [b"", bytes(4)], ids=["exact", "trailing bytes"])
@pytest.mark.parametrize(("box_type", "payload", "entry_bytes"), _STBL_TABLE_CASES)
def test_stbl_tables_ending_within_their_boxes_pass(
    box_type: str, payload: bytes, entry_bytes: int, trailing: bytes
) -> None:
    """Declared entries ending at or before the box end pass, whatever follows the box."""
    del entry_bytes
    stbl = _stbl_content((box_type, payload + trailing))

    moov.require_sample_tables_within_boxes(stbl, 0, len(stbl))


@pytest.mark.parametrize(("box_type", "payload", "entry_bytes"), _STBL_TABLE_CASES)
def test_stbl_tables_cannot_complete_their_entries_from_the_next_box(
    box_type: str, payload: bytes, entry_bytes: int
) -> None:
    """A table storing less of its last entry than it declares is refused, though the next box could supply it."""
    stbl = _stbl_content((box_type, payload[:-entry_bytes]))

    with pytest.raises(MalformedBoxHeaderError, match=f"^{box_type} box declares"):
        moov.require_sample_tables_within_boxes(stbl, 0, len(stbl))


@pytest.mark.parametrize("box_type", ["stts", "ctts", "stss", "stsc", "stco", "co64", "stsz", "stz2"])
def test_stbl_table_headers_cannot_borrow_from_the_next_box(box_type: str) -> None:
    """A table shorter than its header is refused before its count is read from the following box."""
    stbl = _stbl_content((box_type, bytes(4)))

    with pytest.raises(MalformedBoxHeaderError, match=f"^{box_type} box payload holds 4 byte"):
        moov.require_sample_tables_within_boxes(stbl, 0, len(stbl))


def test_stbl_tables_check_every_duplicate() -> None:
    """Libav reads each duplicate table, so a short second ``stts`` is refused after a well-formed first."""
    stbl = _stbl_content(("stts", _TWO_ENTRY_TABLE), ("stts", _TWO_ENTRY_TABLE[:-8]))

    with pytest.raises(MalformedBoxHeaderError, match=r"^stts box declares 2 entries"):
        moov.require_sample_tables_within_boxes(stbl, 0, len(stbl))


def test_constant_size_stsz_has_no_table_to_bound() -> None:
    """A nonzero sample_size leaves ``stsz`` a 12-byte header, however many samples it counts."""
    stbl = _stbl_content(("stsz", struct.pack(">III", 0, 20, 0xFFFFFFFF)))

    moov.require_sample_tables_within_boxes(stbl, 0, len(stbl))


def test_fragment_runs_cannot_jointly_claim_more_than_the_source() -> None:
    """Each 800-byte run fits alone in the 1100-byte source, but together they claim 1600."""
    rows = [(100, _fragment(40, offset=32)), (200, _fragment(40, offset=32))]
    with pytest.raises(InvalidFrameByteRangeError):
        ft.parse_fragment_table(bf.synthetic_fragmented_moov(), rows, file_size=1100)
