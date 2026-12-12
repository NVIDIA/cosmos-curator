# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parse MP4 movie metadata and sample tables."""

import struct
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.containers.mp4.box_primitives import (
    ENTRY_COUNT_HEADER_BYTES,
    FULL_BOX_VERSION_FLAGS_BYTES,
    BoxNotFoundError,
    MalformedBoxHeaderError,
    read_box_header,
    require_entries_within_box,
    require_header_within_box,
    walk_child_boxes,
)
from cosmos_curator.sensors.containers.mp4.box_traversal import BoxScope, BoxTraversal, UuidHandler
from cosmos_curator.sensors.containers.mp4.errors import InvalidFrameByteRangeError, UnindexableVideoError
from cosmos_curator.sensors.containers.mp4.moov_track import (
    CttsBox,
    MediaHeader,
    MovieHeader,
    StsdBox,
    TrackHeader,
    VideoTrack,
    video_track_scopes,
)


class MalformedCompositionOffsetError(UnindexableVideoError):
    """``ctts`` has a version other than 0 or 1, or its total sample count doesn't match ``stts``'s.

    ISO/IEC 14496-12 defines only ``ctts`` versions 0 and 1, so any other version has no
    defined entry layout.

    ISO/IEC 14496-12 8.6.1.3.3 defines ``CT(n) = DT(n) + CTTS(n)`` for
    sample ``n`` -- every sample in the track, the same domain ``stts``
    itself defines. A ``ctts`` whose run-length table covers a different
    number of samples than ``stts`` has no well-defined offset for at least
    one sample the formula requires one for, so the file is non-conformant.
    """


class MalformedSampleTableError(UnindexableVideoError):
    """``stsz``'s sample count or ``stsc``/``stco``'s expansion doesn't match ``stts``'s.

    ``stts`` defines the sample domain every other per-sample table
    (``stsz``, and ``stsc``/``stco`` after expansion) must cover exactly --
    a ``VideoTrack`` with ``dts_ticks``, ``size``, and ``offset`` of
    disagreeing lengths has no well-defined byte range for at least one
    sample, so the file is non-conformant.
    """


_UINT32_BYTES = 4


_UINT64_BYTES = 8


_STTS_ENTRY_BYTES = 2 * _UINT32_BYTES  # sample_count, sample_delta


_CTTS_ENTRY_BYTES = 2 * _UINT32_BYTES  # sample_count, sample_offset


#: ``ctts`` entry layouts indexed by version: ``sample_offset`` is unsigned in version 0, signed in version 1.
_CTTS_ENTRY_LAYOUTS = (struct.Struct(">II"), struct.Struct(">Ii"))


_STSC_ENTRY_BYTES = 3 * _UINT32_BYTES  # first_chunk, samples_per_chunk, sample_description_index


# version/flags, sample_size, sample_count. The per-sample table follows. ``stz2`` has the same
# layout, with reserved bytes and a field size in place of sample_size.
_STSZ_HEADER_BYTES = FULL_BOX_VERSION_FLAGS_BYTES + 2 * _UINT32_BYTES


_STSZ_SAMPLE_COUNT_OFFSET = FULL_BOX_VERSION_FLAGS_BYTES + _UINT32_BYTES


_STZ2_FIELD_SIZE_OFFSET = FULL_BOX_VERSION_FLAGS_BYTES + 3  # after 3 reserved bytes


#: Entry width of each ``stbl`` table whose entries follow an ``entry_count`` header.
_ENTRY_COUNT_TABLE_ENTRY_BYTES = {
    "stts": _STTS_ENTRY_BYTES,
    "ctts": _CTTS_ENTRY_BYTES,
    "stss": _UINT32_BYTES,
    "stsc": _STSC_ENTRY_BYTES,
    "stco": _UINT32_BYTES,
    "co64": _UINT64_BYTES,
}


def _entry_count(buf: bytes, start: int, end: int, entry_bytes: int) -> int:
    """Return a table's ``entry_count`` once its header and *entry_bytes*-wide entries fit within *end*."""
    require_header_within_box(ENTRY_COUNT_HEADER_BYTES, start, end)
    entry_count: int = struct.unpack_from(">I", buf, start + FULL_BOX_VERSION_FLAGS_BYTES)[0]
    require_entries_within_box(entry_count, entry_bytes, ENTRY_COUNT_HEADER_BYTES, start, end)
    return entry_count


def _stsz_header(buf: bytes, start: int, end: int) -> tuple[int, int]:
    """Return ``stsz``'s ``(sample_size, sample_count)`` once its header, and any per-sample table, fit within *end*."""
    require_header_within_box(_STSZ_HEADER_BYTES, start, end)
    sample_size, sample_count = struct.unpack_from(">II", buf, start + FULL_BOX_VERSION_FLAGS_BYTES)
    if sample_size == 0:
        require_entries_within_box(sample_count, _UINT32_BYTES, _STSZ_HEADER_BYTES, start, end)
    return sample_size, sample_count


def _require_stz2_entries_within_box(buf: bytes, start: int, end: int) -> None:
    """Reject a ``stz2`` whose header or packed per-sample table extends past *end*."""
    require_header_within_box(_STSZ_HEADER_BYTES, start, end)
    field_bits = buf[start + _STZ2_FIELD_SIZE_OFFSET]
    sample_count = struct.unpack_from(">I", buf, start + _STSZ_SAMPLE_COUNT_OFFSET)[0]
    table_bytes = end - start - _STSZ_HEADER_BYTES
    # Entries are packed, so the table ends on the byte holding the last entry's final bit.
    if -(-sample_count * field_bits // 8) > table_bytes:
        msg = f"box declares {sample_count} {field_bits}-bit entries but holds {table_bytes} byte(s) of them"
        raise MalformedBoxHeaderError(msg)


def require_sample_tables_within_boxes(buf: bytes, stbl_start: int, stbl_end: int) -> None:
    """Reject a sample table in the ``stbl`` content [*stbl_start*, *stbl_end*) that extends past its box.

    Walks the children one at a time, checking the header and declared entries of every ``stts``,
    ``ctts``, ``stss``, ``stsc``, ``stco``, ``co64``, ``stsz``, and ``stz2``, duplicates included,
    up to the first that extends past its box. Entry values are not checked.

    Raises:
        MalformedBoxHeaderError: a child extends past ``stbl``, or a table's header or declared
            entries extend past its own box, in which case the message starts with the table's type.

    """
    for box_type, start, end in walk_child_boxes(buf, stbl_start, stbl_end):
        try:
            if (entry_bytes := _ENTRY_COUNT_TABLE_ENTRY_BYTES.get(box_type)) is not None:
                _entry_count(buf, start, end, entry_bytes)
            elif box_type == "stsz":
                _stsz_header(buf, start, end)
            elif box_type == "stz2":
                _require_stz2_entries_within_box(buf, start, end)
        except MalformedBoxHeaderError as exc:
            msg = f"{box_type} {exc}"
            raise MalformedBoxHeaderError(msg) from exc


def parse_stts(buf: bytes, start: int, end: int) -> list[tuple[int, int]]:
    """Parse ``stts`` into ``[(sample_count, sample_delta), ...]`` run-length pairs."""
    entry_count = _entry_count(buf, start, end, _STTS_ENTRY_BYTES)
    pairs = struct.unpack_from(f">{2 * entry_count}I", buf, start + ENTRY_COUNT_HEADER_BYTES)
    return list(zip(pairs[0::2], pairs[1::2], strict=True))


def parse_ctts(buf: bytes, start: int, end: int) -> list[tuple[int, int]]:
    """Parse ``ctts`` into ``[(sample_count, sample_offset), ...]`` run-length pairs.

    ``sample_count`` is unsigned. ``sample_offset`` is in media-timescale ticks: unsigned in
    version 0 and signed in version 1.

    Raises:
        MalformedBoxHeaderError: the header or declared entries extend past *end*.
        MalformedCompositionOffsetError: the version is neither 0 nor 1.

    """
    entry_count = _entry_count(buf, start, end, _CTTS_ENTRY_BYTES)
    version = buf[start]
    if version not in (0, 1):
        msg = f"ctts version {version} is undefined (expected 0 or 1) -- non-conformant file"
        raise MalformedCompositionOffsetError(msg)
    entries_start = start + ENTRY_COUNT_HEADER_BYTES
    entries = memoryview(buf)[entries_start : entries_start + entry_count * _CTTS_ENTRY_BYTES]
    return list(_CTTS_ENTRY_LAYOUTS[version].iter_unpack(entries))


def parse_stss(buf: bytes, start: int, end: int) -> set[int]:
    """Parse ``stss`` into the 1-indexed sample numbers that are keyframes."""
    entry_count = _entry_count(buf, start, end, _UINT32_BYTES)
    return set(struct.unpack_from(f">{entry_count}I", buf, start + ENTRY_COUNT_HEADER_BYTES))


def parse_stsz(buf: bytes, start: int, end: int, *, file_size: int | None = None) -> list[int]:
    """Parse ``stsz`` into per-sample byte sizes.

    A constant-size table is only a count, so *file_size* is required to bound it before expansion.
    """
    sample_size, sample_count = _stsz_header(buf, start, end)
    if sample_size != 0:
        if sample_count:
            if file_size is None:
                msg = "file_size is required to expand constant-size stsz samples safely"
                raise ValueError(msg)
            if sample_count * sample_size > file_size:
                msg = f"stsz claims {sample_count} samples of {sample_size} bytes in a {file_size}-byte file"
                raise InvalidFrameByteRangeError(msg)
        return [sample_size] * sample_count
    return list(struct.unpack_from(f">{sample_count}I", buf, start + _STSZ_HEADER_BYTES))


def parse_stco(buf: bytes, start: int, end: int) -> list[int]:
    """Parse ``stco`` (32-bit chunk offsets)."""
    entry_count = _entry_count(buf, start, end, _UINT32_BYTES)
    return list(struct.unpack_from(f">{entry_count}I", buf, start + ENTRY_COUNT_HEADER_BYTES))


def parse_co64(buf: bytes, start: int, end: int) -> list[int]:
    """Parse ``co64`` (64-bit chunk offsets, used once a file exceeds 4 GB)."""
    entry_count = _entry_count(buf, start, end, _UINT64_BYTES)
    return list(struct.unpack_from(f">{entry_count}Q", buf, start + ENTRY_COUNT_HEADER_BYTES))


def parse_stsc(buf: bytes, start: int, end: int) -> list[tuple[int, int, int]]:
    """Parse ``stsc`` into ``[(first_chunk, samples_per_chunk, sample_description_index), ...]``."""
    entry_count = _entry_count(buf, start, end, _STSC_ENTRY_BYTES)
    triples = struct.unpack_from(f">{3 * entry_count}I", buf, start + ENTRY_COUNT_HEADER_BYTES)
    return list(zip(triples[0::3], triples[1::3], triples[2::3], strict=True))


def _expand_dts_ticks(stts: list[tuple[int, int]]) -> npt.NDArray[np.int64]:
    """Expand ``stts``'s run-length ``(sample_count, sample_delta)`` pairs into per-sample cumulative ticks.

    Vectorized per run (one ``np.arange`` per ``stts`` entry, not one Python
    step per sample) -- a run-length table typically has few entries even
    when the samples they cover number in the tens of thousands.
    """
    runs: list[npt.NDArray[np.int64]] = []
    tick = 0
    for sample_count, sample_delta in stts:
        runs.append(tick + np.arange(sample_count, dtype=np.int64) * sample_delta)
        tick += sample_count * sample_delta
    if not runs:
        return np.array([], dtype=np.int64)
    return np.concatenate(runs)


def _chunk_offsets(buf: bytes, traversal: BoxTraversal, scope: BoxScope) -> list[int]:
    try:
        start, end = traversal.find_bounds(scope, ("stco",))
        return parse_stco(buf, start, end)
    except BoxNotFoundError:
        start, end = traversal.find_bounds(scope, ("co64",))
        return parse_co64(buf, start, end)


def _expand_sample_offsets(
    stsc: list[tuple[int, int, int]], chunk_offsets: list[int], sample_sizes: list[int]
) -> npt.NDArray[np.int64]:
    """Walk ``stsc``'s run-length chunk groups -- samples within a chunk are packed contiguously, no padding."""
    offsets: list[int] = []
    sample_idx = 0
    num_chunks = len(chunk_offsets)
    for group_idx, (first_chunk, samples_per_chunk, _sample_desc_index) in enumerate(stsc):
        next_first_chunk = stsc[group_idx + 1][0] if group_idx + 1 < len(stsc) else num_chunks + 1
        for chunk_number in range(first_chunk, next_first_chunk):
            running_offset = chunk_offsets[chunk_number - 1]  # stco/co64 is 1-indexed, chunk_offsets isn't
            for _ in range(samples_per_chunk):
                offsets.append(running_offset)
                running_offset += sample_sizes[sample_idx]
                sample_idx += 1
    return np.array(offsets, dtype=np.int64)


def parse_video_track(
    buf: bytes, *, uuid_handlers: Sequence[UuidHandler] = (), file_size: int | None = None
) -> VideoTrack:
    """Parse one non-fragmented file's ``moov`` box (header included) into a faithful :class:`VideoTrack`.

    Args:
        buf: exactly one ``moov`` box, header included.
        uuid_handlers: invocation-local handlers for UUID boxes in visited scopes.
        file_size: Actual MP4 size from storage, not a box field. Required for constant-size
            stsz expansion; checks sample data size before allocating per-sample arrays.

    Raises:
        BoxNotFoundError: *buf* is not a ``moov`` box, or carries no video
            ``trak``.
        MalformedBoxHeaderError: *buf* is truncated or corrupt partway through parsing.
        MalformedCompositionOffsetError: see that class's own docstring.
        InvalidFrameByteRangeError: the declared sample bytes exceed the source size.
        ValueError: *file_size* is missing for constant-size expansion.
        UuidCallbackError: a registered UUID handler failed; ``error`` retains its exception.

    """
    try:
        return _parse_video_track(buf, uuid_handlers=uuid_handlers, file_size=file_size)
    except (struct.error, IndexError) as exc:
        msg = f"moov buffer ({len(buf)} byte(s)) ran out mid-parse -- truncated or corrupt: {exc}"
        raise MalformedBoxHeaderError(msg) from exc


def _check_sample_count(actual: int, frame_count: int, source: str) -> None:
    """Raise :class:`MalformedSampleTableError` if *actual* (from *source*) disagrees with ``stts``'s *frame_count*."""
    if actual != frame_count:
        msg = f"stts defines {frame_count} sample(s) but {source} has {actual} -- non-conformant file"
        raise MalformedSampleTableError(msg)


def _parse_timing_and_sizes(
    buf: bytes, traversal: BoxTraversal, stbl_scope: BoxScope, *, file_size: int | None
) -> tuple[npt.NDArray[np.int64], list[int]]:
    """Validate compact counts and agreement before expanding either sample table."""
    stts_start, stts_end = traversal.find_bounds(stbl_scope, ("stts",))
    stts = parse_stts(buf, stts_start, stts_end)
    frame_count = sum(count for count, _delta in stts)
    stsz_start, stsz_end = traversal.find_bounds(stbl_scope, ("stsz",))
    require_header_within_box(_STSZ_HEADER_BYTES, stsz_start, stsz_end)
    declared_sample_count = struct.unpack_from(">I", buf, stsz_start + _STSZ_SAMPLE_COUNT_OFFSET)[0]
    _check_sample_count(declared_sample_count, frame_count, "stsz")
    sample_sizes = parse_stsz(buf, stsz_start, stsz_end, file_size=file_size)
    return _expand_dts_ticks(stts), sample_sizes


def _parse_video_track(buf: bytes, *, uuid_handlers: Sequence[UuidHandler], file_size: int | None) -> VideoTrack:
    box_type, box_size, header_len = read_box_header(buf, 0, len(buf))
    if box_type != "moov":
        msg = f"expected a moov box, found {box_type!r}"
        raise BoxNotFoundError(msg)
    moov_start, moov_end = header_len, box_size

    traversal = BoxTraversal(buf, uuid_handlers=uuid_handlers)
    moov_scope = BoxScope(moov_start, moov_end, ("moov",))
    trak_scope, stbl_scope, stsd_scope, fourcc = video_track_scopes(buf, moov_scope)
    # Visit the selected track's intermediate containers as well as stbl,
    # so UUID handlers registered for mdia/minf are dispatched with track context.
    traversal.find(trak_scope, ("mdia", "minf", "stbl"))
    traversal.scan_children(stbl_scope)

    mvhd_start, mvhd_end = traversal.find_bounds(moov_scope, ("mvhd",))
    movie_header = MovieHeader.parse(buf, mvhd_start, mvhd_end)
    moov_extension_boxes = traversal.extension_boxes(moov_scope)

    tkhd_start, tkhd_end = traversal.find_bounds(trak_scope, ("tkhd",))
    track_header = TrackHeader.parse(buf, tkhd_start, tkhd_end)
    try:
        elst_bytes = traversal.find_bytes(trak_scope, ("edts", "elst"))
    except BoxNotFoundError:
        elst_bytes = None

    mdhd_start, mdhd_end = traversal.find_bounds(trak_scope, ("mdia", "mdhd"))
    media_header = MediaHeader.parse(buf, mdhd_start, mdhd_end)

    sample_description = StsdBox.parse(buf, traversal, stsd_scope, fourcc)

    dts_ticks, sample_sizes = _parse_timing_and_sizes(buf, traversal, stbl_scope, file_size=file_size)
    frame_count = len(dts_ticks)

    try:
        stss_start, stss_end = traversal.find_bounds(stbl_scope, ("stss",))
        keyframe_numbers = parse_stss(buf, stss_start, stss_end)
        is_keyframe = np.array([(i + 1) in keyframe_numbers for i in range(frame_count)], dtype=np.bool_)
    except BoxNotFoundError:
        is_keyframe = None  # faithful: stss absent, not defaulted to "every sample is a keyframe"

    ctts_boxes = [(box.content_start, box.end) for box in traversal.scan_children(stbl_scope) if box.box_type == "ctts"]
    if ctts_boxes:
        ctts_start, ctts_end = ctts_boxes[0]
        ctts_pairs = parse_ctts(buf, ctts_start, ctts_end)
        ctts_sample_count = sum(count for count, _offset in ctts_pairs)
        if ctts_sample_count != frame_count:
            msg = f"ctts covers {ctts_sample_count} sample(s) but stts defines {frame_count} -- non-conformant file"
            raise MalformedCompositionOffsetError(msg)
        composition_offsets = CttsBox(
            sample_counts=np.array([count for count, _offset in ctts_pairs], dtype=np.int64),
            sample_offsets=np.array([offset for _count, offset in ctts_pairs], dtype=np.int64),
        )
    else:
        composition_offsets = None

    stsc_start, stsc_end = traversal.find_bounds(stbl_scope, ("stsc",))
    stsc = parse_stsc(buf, stsc_start, stsc_end)
    chunk_offsets = _chunk_offsets(buf, traversal, stbl_scope)
    offsets = _expand_sample_offsets(stsc, chunk_offsets, sample_sizes)
    _check_sample_count(len(offsets), frame_count, "stsc/stco expansion")

    return VideoTrack(
        timescale=media_header.timescale,
        duration=media_header.duration,
        sample_description=sample_description,
        movie_header=movie_header,
        track_header=track_header,
        moov_extension_boxes=moov_extension_boxes,
        elst_bytes=elst_bytes,
        dts_ticks=dts_ticks,
        offset=offsets,
        size=np.array(sample_sizes, dtype=np.int64),
        is_keyframe=is_keyframe,
        composition_offsets=composition_offsets,
    )
