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
"""Tests for per-video extraction and indexing, including index artifact reuse.

Builds real, minimal box layouts (reusing ``_box_fixtures.py``'s
``synthetic_moov``/``synthetic_fragmented_moov``/``pack_moof``/``real_traf`` for a real,
``get_moov_auto``-locatable ``moov``), since this recipe fetches ``moov``/``moof`` from the video
file itself when no reusable artifact exists. ``container_kind`` is passed in by every test here,
not detected. PyAV indexes the extracted boxes without reading media, so no file needs decodable
samples, only an ``mdat`` long enough that every sample's byte range ends inside the file.

The reuse tests monkeypatch ``box_locate.get_moov_auto``/``walk_moofs`` to raise if called at all,
so a wrongly-triggered refetch fails the test loudly rather than just being slow.
"""

import io
import pathlib
import struct
import sys
from typing import Any, Self

import attrs
import pyarrow as pa
import pytest
import smart_open  # type: ignore[import-untyped]
from av.container import InputContainer
from botocore.stub import Stubber

from cosmos_curator.core.utils.storage.s3_client import S3Client, S3ClientConfig
from cosmos_curator.next.recipes.mp4_index import processing
from cosmos_curator.next.recipes.mp4_index.config import ResolvedMp4IndexConfig
from cosmos_curator.next.recipes.mp4_index.contracts import (
    CONTAINER_KIND_FRAGMENTED,
    CONTAINER_KIND_NONFRAGMENTED,
    VIDEO_MANIFEST_SCHEMA,
    make_video_id,
)
from cosmos_curator.sensors.containers.mp4 import box_locate, box_probe
from cosmos_curator.sensors.containers.mp4.box_primitives import AmbiguousVideoTrackError, find_box
from cosmos_curator.sensors.containers.mp4.box_traversal import BoxLocation, UuidHandler
from cosmos_curator.sensors.containers.mp4.errors import UnindexableVideoError
from cosmos_curator.sensors.containers.mp4.fragment_table import CompositionOffsetUnsupportedError
from cosmos_curator.sensors.containers.mp4.index import InvalidTimeBaseError
from cosmos_curator.sensors.containers.mp4.index_artifact import (
    VIDEO_METADATA_SCHEMA,
    read_index_artifact,
    write_index_artifact,
)
from cosmos_curator.sensors.containers.mp4.moov_track import EmptySampleTableError
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.containers.mp4.probing import probe_open_video_stream
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from tests.cosmos_curator.next.recipes.mp4_index._record_fixtures import (
    artifact_record,
    artifact_row,
    write_artifact_row,
)
from tests.cosmos_curator.sensors.containers.mp4 import _box_fixtures as bf
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as real_mp4


def _write_synthetic_nonfragmented_mp4(
    path: pathlib.Path,
    *,
    frame_count: int = 1,
    keyframe_index: int | None = 0,
    ctts_offset: int | None = None,
    include_elst: bool = False,
    elst_content: bytes | None = None,
    timescale: int = 12288,
    tkhd_width: int = 640 << 16,
    tkhd_height: int = 480 << 16,
) -> bytes:
    """Write a minimal real ftyp/moov/mdat file and return moov's own bytes (header included)."""
    moov_box = bf.synthetic_moov(
        frame_count=frame_count,
        keyframe_index=keyframe_index,
        ctts_offset=ctts_offset,
        include_elst=include_elst,
        elst_content=elst_content,
        timescale=timescale,
        tkhd_width=tkhd_width,
        tkhd_height=tkhd_height,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bf.synthetic_nonfragmented_mp4(moov_box, frame_count=frame_count))
    return moov_box


def _write_synthetic_fragmented_mp4(
    path: pathlib.Path, *, moof_rows: list[tuple[int, bytes]] | None = None
) -> tuple[bytes, list[tuple[int, bytes]]]:
    """Write a minimal real ftyp/moov/(moof/mdat)* file, return (moov bytes, [(start, moof bytes), ...]).

    Each ``mdat`` is long enough that the default ``trun`` sample it follows ends inside the file.
    """
    moov_box = bf.synthetic_fragmented_moov()
    rows = (
        moof_rows
        if moof_rows is not None
        else [
            (0, bf.pack_moof(bf.real_traf(decode_time=0, data_offset=32, sample_size=500, is_keyframe=True))),
            (0, bf.pack_moof(bf.real_traf(decode_time=1, data_offset=32, sample_size=400, is_keyframe=False))),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bf.ftyp_box() + moov_box
    written_rows: list[tuple[int, bytes]] = []
    for _, supplied_moof in rows:
        moof_box = supplied_moof
        if moof_rows is None:
            moof = bytearray(moof_box)
            start, _end = find_box(moof, ("moof", "traf", "trun"), 0, len(moof))
            struct.pack_into(">i", moof, start + 8, len(moof) + 8)
            moof_box = bytes(moof)
        written_rows.append((len(buf), moof_box))
        buf += moof_box
        buf += bf.pack_box("mdat", b"video-bytes" * 50)
    path.write_bytes(buf)
    return moov_box, written_rows


def _config_stub(
    tmp_path: pathlib.Path,
    *,
    container_kind: str = CONTAINER_KIND_NONFRAGMENTED,
    session_id_path_depth: int = 2,
    output_path: pathlib.Path | None = None,
    index_placement: dict[str, str] | None = None,
) -> ResolvedMp4IndexConfig:
    """Return a resolved config whose output roots land under tmp_path, for constructing a real _ProcessOneVideo."""
    return ResolvedMp4IndexConfig.model_validate(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {"path_prefix": str(tmp_path), "globs": ["*.mp4"], "container_kind": container_kind},
            "output": {
                "path": str(output_path if output_path is not None else tmp_path / "output"),
                "index_placement": index_placement or {},
            },
            "execution": {
                "storage_profile": "default",
                "chunk_bytes": 1024,
                "session_id_path_depth": session_id_path_depth,
            },
        }
    )


def _call(
    tmp_path: pathlib.Path,
    media_path: pathlib.Path,
    *,
    container_kind: str,
    session_id_path_depth: int = 2,
    with_extension: bool = False,
    output_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Index *media_path* with PyAV, or with the box walker when *with_extension*."""
    config = _config_stub(
        tmp_path,
        container_kind=container_kind,
        session_id_path_depth=session_id_path_depth,
        output_path=output_path or tmp_path,
    )
    return processing.process_one_video(
        {"video_id": make_video_id(str(media_path)), "media_location": str(media_path)},
        config=config,
        extension_factory=(lambda _media_location: _NoOpExtension()) if with_extension else None,
    )


@pytest.fixture
def fragmented_mp4(tmp_path: pathlib.Path) -> pathlib.Path:
    """Copy the real 48-frame, two-fragment MP4 into a discoverable source path."""
    fixture = pathlib.Path(__file__).parents[3] / "sensors/containers/mp4/data/multi_sample_trun.mp4"
    media_path = tmp_path / "session-a" / "unit-00" / "video.mp4"
    media_path.parent.mkdir(parents=True)
    media_path.write_bytes(fixture.read_bytes())
    return media_path


@pytest.fixture(params=["negative_start", "start_past_eof", "end_past_eof"])
def invalid_fragmented_mp4(fragmented_mp4: pathlib.Path, request: pytest.FixtureRequest) -> pathlib.Path:
    """Corrupt a sample range in the real MP4's second fragment without changing its payload."""
    data = bytearray(fragmented_mp4.read_bytes())
    with fragmented_mp4.open("rb") as handle:
        moofs = list(processing.walk_moofs(len(data), handle, chunk_bytes=1024))
    moof_start, moof_bytes = moofs[-1]
    trun_start, _end = find_box(moof_bytes, ("moof", "traf", "trun"), 0, len(moof_bytes))
    # This fixture has data-offset, first-sample-flags, and a size for each sample.
    assert int.from_bytes(moof_bytes[trun_start + 1 : trun_start + 4], "big") == 0x205
    sample_count = struct.unpack_from(">I", moof_bytes, trun_start + 4)[0]
    if request.param == "end_past_eof":
        struct.pack_into(">I", data, moof_start + trun_start + 16 + 4 * (sample_count - 1), len(data) + 1)
    else:
        offset = -(2**31) if request.param == "negative_start" else 2**31 - 1
        struct.pack_into(">i", data, moof_start + trun_start + 8, offset)
    fragmented_mp4.write_bytes(data)
    return fragmented_mp4


def test_process_one_video_rejects_invalid_sample_ranges_without_demuxing(
    tmp_path: pathlib.Path,
    invalid_fragmented_mp4: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Out-of-file sample ranges become failed rows with no derived frame index."""

    def captured_warning(message: str, *args: object) -> None:
        sys.stderr.write(message.format(*args) + "\n")

    def header_index_only(
        container: InputContainer,
        stream_idx: int,
        index_method: VideoIndexCreationMethod,
        *,
        require_complete_header: bool = True,
    ) -> VideoProbe:
        if index_method is not VideoIndexCreationMethod.FROM_HEADER:
            pytest.fail("Invalid sample ranges must be rejected from the header index, without a demux")
        return probe_open_video_stream(
            container, stream_idx, index_method, require_complete_header=require_complete_header
        )

    monkeypatch.setattr(processing.logger, "warning", captured_warning)
    monkeypatch.setattr(box_probe, "probe_open_video_stream", header_index_only)

    result = _call(tmp_path, invalid_fragmented_mp4, container_kind=CONTAINER_KIND_FRAGMENTED)

    assert result["status"] == "failed"
    assert result["error_type"] == "InvalidFrameByteRangeError"
    assert "byte range" in result["error_message"]
    assert result["index_location"] is None
    assert not (tmp_path / "index").exists()
    assert "could not be indexed" in capfd.readouterr().err


def test_process_one_video_indexes_real_multi_sample_fragments(
    fragmented_mp4: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The unmodified fixture still yields a complete 48-frame index."""
    result = _call(tmp_path, fragmented_mp4, container_kind=CONTAINER_KIND_FRAGMENTED)

    assert result["status"] == "success"
    frame_table, metadata = artifact_record(result)
    assert frame_table.num_rows == metadata["frame_count"] == 48


@pytest.mark.parametrize("layout", ["negative_relative_offset", "end_at_eof"])
def test_process_one_video_accepts_valid_sample_range_boundaries(
    fragmented_mp4: pathlib.Path, tmp_path: pathlib.Path, layout: str
) -> None:
    """Valid signed offsets and samples ending exactly at EOF preserve the full index."""
    original = _call(tmp_path, fragmented_mp4, container_kind=CONTAINER_KIND_FRAGMENTED)
    original_frames, _metadata = artifact_record(original)
    data = bytearray(fragmented_mp4.read_bytes())
    if layout == "end_at_eof":
        last = original_frames.to_pylist()[-1]
        del data[last["offset"] + last["size"] :]
    else:
        with fragmented_mp4.open("rb") as handle:
            moof_start, moof_bytes = list(processing.walk_moofs(len(data), handle, chunk_bytes=1024))[-1]
        tfhd_start, _end = find_box(moof_bytes, ("moof", "traf", "tfhd"), 0, len(moof_bytes))
        trun_start, _end = find_box(moof_bytes, ("moof", "traf", "trun"), 0, len(moof_bytes))
        assert int.from_bytes(moof_bytes[tfhd_start + 1 : tfhd_start + 4], "big") & 1
        base = struct.unpack_from(">Q", moof_bytes, tfhd_start + 8)[0]
        relative_offset = struct.unpack_from(">i", moof_bytes, trun_start + 8)[0]
        struct.pack_into(">Q", data, moof_start + tfhd_start + 8, base + relative_offset + 32)
        struct.pack_into(">i", data, moof_start + trun_start + 8, -32)
    fragmented_mp4.write_bytes(data)

    result = _call(tmp_path, fragmented_mp4, container_kind=CONTAINER_KIND_FRAGMENTED, output_path=tmp_path / "fresh")

    assert result["status"] == "success"
    frames, _metadata = artifact_record(result)
    assert frames.num_rows == 48
    assert frames.equals(original_frames)


def test_make_fetch_range_threads_transport_params_through_unmodified(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm _make_fetch_range doesn't interpret transport_params -- it just threads it to smart_open.open.

    The real local:// round trip through smart_open is already proven by the extraction tests
    below (they fetch a real file via _make_fetch_range end to end); this test is only for the
    one thing those don't cover -- that transport_params passes through byte for byte.
    """
    seen: dict[str, Any] = {}

    class _FakeHandle:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def seek(self, offset: int) -> None:
            seen["offset"] = offset

        def read(self, length: int) -> bytes:
            seen["length"] = length
            return b"x" * length

    def fake_open(uri: str, mode: str, transport_params: dict[str, Any] | None) -> _FakeHandle:
        seen["uri"] = uri
        seen["mode"] = mode
        seen["transport_params"] = transport_params
        return _FakeHandle()

    monkeypatch.setattr(smart_open, "open", fake_open)

    fake_client = object()
    fetch_range = processing._make_fetch_range("s3://bucket/key.mp4", {"client": fake_client})
    result = fetch_range(100, 50)

    assert seen["uri"] == "s3://bucket/key.mp4"
    assert seen["mode"] == "rb"
    assert seen["transport_params"] == {"client": fake_client}
    assert seen["offset"] == 100
    assert seen["length"] == 50
    assert result == b"x" * 50


def test_process_one_video_nonfragmented_extracts_indexes_and_writes_an_artifact(tmp_path: pathlib.Path) -> None:
    """No artifact exists yet -- everything is fetched, extracted, and written under the separate root."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "success"
    assert result["video_id"] == make_video_id(str(media_path))
    assert result["container_kind"] == "nonfragmented"
    assert set(VIDEO_MANIFEST_SCHEMA.names) <= set(result)
    assert result["index_location"] == f"{tmp_path}/index/session-a/unit-00/video-1.mp4.index.arrow"

    frame_table, metadata_row = artifact_record(result)
    assert frame_table.num_rows == 1
    for name in ("eof_ns", "sof_ns", "moe_ns"):
        assert frame_table.schema.field(name).type == pa.int64()
        assert frame_table.column(name).null_count == frame_table.num_rows
    assert set(VIDEO_METADATA_SCHEMA.names) <= set(metadata_row)


def test_process_one_video_records_the_source_identity_in_its_artifact(tmp_path: pathlib.Path) -> None:
    """The artifact names its source, size, and recorded stat details, with the run's content contract."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    moov_box = _write_synthetic_nonfragmented_mp4(media_path)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    artifact = read_index_artifact(pathlib.Path(result["index_location"]).read_bytes())
    assert artifact.media_location == str(media_path)
    assert artifact.media_size_bytes == media_path.stat().st_size == result["media_size_bytes"]
    assert artifact.media_last_modified is not None
    assert artifact.media_etag is None
    assert artifact.moov_bytes == moov_box
    assert artifact.moofs == ()
    assert artifact.content_contract == _config_stub(tmp_path).artifact_contract(indexer="pyav")


def test_process_one_video_manifest_summary_columns_match_nested_metadata(tmp_path: pathlib.Path) -> None:
    """Manifest summaries agree with known source values and nested metadata."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path, frame_count=1, keyframe_index=0)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "success"
    assert result["source_width"] == 640
    assert result["source_height"] == 480
    assert result["source_frame_rate"] == 24.0
    assert result["source_frame_count"] == 1
    assert result["source_duration_ns"] == 41_666_666  # 1 sample * 512 ticks, 1e9 // 12288 ticks/sec
    assert result["source_video_codec"] == "h264"

    _frame_table, metadata_row = artifact_record(result)
    assert result["source_width"] == metadata_row["width"]
    assert result["source_height"] == metadata_row["height"]
    assert result["source_frame_rate"] == metadata_row["avg_frame_rate_num"] / metadata_row["avg_frame_rate_den"]
    assert result["source_frame_count"] == metadata_row["frame_count"]
    assert result["source_duration_ns"] == metadata_row["duration_ns"]
    assert result["source_video_codec"] == metadata_row["codec_name"]


def test_process_one_video_publishes_an_mpeg4_part2_frame_size(tmp_path: pathlib.Path) -> None:
    """An ``mp4v`` row carries its sample entry's frame size, which libav cannot read from the boxes alone."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    media_path.parent.mkdir(parents=True)
    media_path.write_bytes(real_mp4.mpeg4_part2_clip())

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "success"
    assert (result["source_width"], result["source_height"]) == (64, 48)


def test_process_one_video_fails_an_mpeg4_part2_sample_entry_too_short_for_its_frame_size(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Libav lacks an ``mp4v`` frame size, so a sample entry that cannot supply one fails the video."""
    _capture_warnings(monkeypatch)
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    media_path.parent.mkdir(parents=True)
    data = bytearray(real_mp4.mpeg4_part2_clip())
    struct.pack_into(">I", data, data.index(b"stsd") + 12, 85)
    media_path.write_bytes(bytes(data))

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "failed"
    assert result["error_type"] == "MalformedBoxHeaderError"


def test_process_one_video_indexes_a_ctts_completing_its_entries_from_the_next_box(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """PyAV warns on a ``ctts`` storing one of its two runs and keeps the offsets libav reads from the next box."""
    _capture_warnings(monkeypatch)
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    media_path.parent.mkdir(parents=True)
    moov = bytearray(
        bf.synthetic_moov(
            frame_count=16,
            keyframe_index=0,
            ctts_offset=None,
            ctts_entries=[(8, 512)],
            stbl_extra_children=bf.pack_box("free", b""),
        )
    )
    struct.pack_into(">I", moov, moov.index(b"ctts") + 8, 2)
    media_path.write_bytes(bf.synthetic_nonfragmented_mp4(bytes(moov), frame_count=16))

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "success"
    frame_table, _metadata = artifact_record(result)
    assert frame_table.column("composition_offset_ticks").to_pylist() == [512] * 8 + [0x66726565] * 8
    assert "ctts box declares 2 entries" in capfd.readouterr().err


@pytest.mark.parametrize("timescale", [0, 0x90000000])
def test_process_one_video_refuses_a_timescale_libav_replaces(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], timescale: int
) -> None:
    """Libav reads mdhd's unsigned timescale as signed and substitutes 1/1, so PyAV cannot index the ticks."""
    _capture_warnings(monkeypatch)
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path, timescale=timescale)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "failed"
    assert result["error_type"] == box_probe.UnsupportedTimescaleError.__name__
    assert f"mdhd timescale {timescale}" in capfd.readouterr().err


def test_process_one_video_with_an_extension_tolerates_a_zero_timescale(tmp_path: pathlib.Path) -> None:
    """The box walker indexes a malformed zero mdhd timescale with zero rate and duration."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path, frame_count=1, keyframe_index=0, timescale=0)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED, with_extension=True)

    assert result["status"] == "success"
    assert result["source_frame_rate"] == 0.0
    assert result["source_duration_ns"] == 0


def test_process_one_video_with_an_extension_indexes_unsigned_32_bit_box_fields(tmp_path: pathlib.Path) -> None:
    """The box walker keeps mdhd's timescale and tkhd's display size above int32's signed max.

    Both are unsigned 32-bit per ISO/IEC 14496-12 (tkhd's as 16.16 fixed point).
    """
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path, timescale=0x90000000, tkhd_width=0x90000000, tkhd_height=0x90000000)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED, with_extension=True)

    assert result["status"] == "success"
    _frame_table, metadata_row = artifact_record(result)
    assert metadata_row["time_base_den"] == 0x90000000
    assert metadata_row["track_display_width"] == 0x90000000
    assert metadata_row["track_display_height"] == 0x90000000


def test_process_one_video_publishes_null_for_metadata_libav_does_not_report(tmp_path: pathlib.Path) -> None:
    """PyAV rows carry the decoder setup and stream rates; avcC, btrt, mvhd, and tkhd fields are null."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path, frame_count=3)

    pyav_result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)
    walker_result = _call(
        tmp_path,
        media_path,
        container_kind=CONTAINER_KIND_NONFRAGMENTED,
        with_extension=True,
        output_path=tmp_path / "walker",
    )

    assert pyav_result["status"] == walker_result["status"] == "success"
    _frames, pyav_metadata = artifact_record(pyav_result)
    _frames, walker_metadata = artifact_record(walker_result)
    box_only = {
        "avc_profile_idc",
        "avc_constraint_flags",
        "avc_level_idc",
        "nal_length_size",
        "chroma_format_idc",
        "bit_depth_luma_minus8",
        "bit_depth_chroma_minus8",
        "buffer_size_db",
        "max_bitrate_bps",
        "avg_bitrate_bps",
        "movie_creation_time",
        "movie_modification_time",
        "track_creation_time",
        "track_modification_time",
        "track_matrix",
        "track_display_width",
        "track_display_height",
    }
    assert {name: pyav_metadata[name] for name in box_only} == dict.fromkeys(box_only)
    assert walker_metadata["track_display_width"] == 640 << 16
    shared = set(VIDEO_METADATA_SCHEMA.names) - box_only - {"encoder_tag"}
    assert {name: pyav_metadata[name] for name in shared} == {name: walker_metadata[name] for name in shared}
    assert pyav_result["extraction_contract_id"] != walker_result["extraction_contract_id"]


def test_process_one_video_succeeds_on_an_edit_list_elst_decoding_cannot_apply_to_pts_ns(
    tmp_path: pathlib.Path,
) -> None:
    """A common ffmpeg output_ts_offset shape (empty edit + normal edit) must not fail extraction.

    ``ffmpeg -i in.mp4 -c copy -output_ts_offset 0.5 out.mp4`` writes a two-entry elst: an empty
    edit (``media_time=-1``) followed by a normal one -- a real, common pattern PyAV indexes fine,
    but ``Mp4FrameIndex.pts_ns`` interpretation supports only single-entry playback edits.
    """
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    elst_content = bf.edit_list_box(entries=[(0, -1, 1, 0), (1000, 500, 1, 0)])
    _write_synthetic_nonfragmented_mp4(media_path, include_elst=True, elst_content=elst_content)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "success"
    assert result["error_type"] is None


def test_process_one_video_fragmented_extracts_and_indexes_without_an_artifact(tmp_path: pathlib.Path) -> None:
    """A fragmented video with no artifact gets moov/moof real-fetched, plus a real frame index."""
    media_path = tmp_path / "session-a" / "unit-00" / "extra" / "video-1.mp4"
    _write_synthetic_fragmented_mp4(media_path)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_FRAGMENTED, session_id_path_depth=3)

    assert result["status"] == "success"
    assert result["container_kind"] == "fragmented"
    frame_table, _metadata_row = artifact_record(result)
    assert frame_table.column("dts_ticks").to_pylist() == [0, 1]
    assert frame_table.column("size").to_pylist() == [500, 400]
    assert len(artifact_row(result["index_location"])["moofs"]) == 2


def _fail_if_called(name: str) -> Any:  # noqa: ANN401
    def fail(*_args: object, **_kwargs: object) -> None:
        pytest.fail(f"{name} must not be called when a current artifact exists")

    return fail


@pytest.mark.parametrize("container_kind", [CONTAINER_KIND_NONFRAGMENTED, CONTAINER_KIND_FRAGMENTED])
def test_process_one_video_reuses_a_current_artifact_without_reading_source_boxes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, container_kind: str
) -> None:
    """Same contract, source, and size: the artifact's boxes and index are reused, ftyp included."""
    media_path = tmp_path / "session-a" / "unit-00" / "extra" / "video-1.mp4"
    if container_kind == CONTAINER_KIND_FRAGMENTED:
        _write_synthetic_fragmented_mp4(media_path)
    else:
        _write_synthetic_nonfragmented_mp4(media_path, frame_count=3)
    first = _call(tmp_path, media_path, container_kind=container_kind, session_id_path_depth=3)
    assert first["status"] == "success"
    stored = pathlib.Path(first["index_location"]).read_bytes()
    for owner, name in ((box_locate, "get_moov_auto"), (box_locate, "get_ftyp"), (processing, "walk_moofs")):
        monkeypatch.setattr(owner, name, _fail_if_called(name))
    monkeypatch.setattr(processing, "write_media", _fail_if_called("write_media"))

    second = _call(tmp_path, media_path, container_kind=container_kind, session_id_path_depth=3)

    assert {name: second[name] for name in VIDEO_MANIFEST_SCHEMA.names} == {
        name: first[name] for name in VIDEO_MANIFEST_SCHEMA.names
    }
    assert pathlib.Path(second["index_location"]).read_bytes() == stored


def test_process_one_video_re_extracts_an_artifact_whose_source_size_changed(tmp_path: pathlib.Path) -> None:
    """A replaced source of a different size is re-indexed and its artifact overwritten."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path, frame_count=3)
    assert _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)["source_frame_count"] == 3
    _write_synthetic_nonfragmented_mp4(media_path, frame_count=2)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["source_frame_count"] == 2
    frames, _metadata = artifact_record(result)
    assert frames.num_rows == 2


def test_process_one_video_re_extracts_an_unreadable_artifact(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A truncated artifact is replaced from the source rather than failing a video whose source is fine."""
    _capture_warnings(monkeypatch)
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path, frame_count=3)
    first = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)
    artifact = pathlib.Path(first["index_location"])
    stored = artifact.read_bytes()
    artifact.write_bytes(stored[: len(stored) // 2])

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "success"
    assert artifact.read_bytes() == stored
    assert "re-extracting it from the source" in capfd.readouterr().err


def test_process_one_video_refuses_to_overwrite_an_artifact_of_another_contract(tmp_path: pathlib.Path) -> None:
    """A run with another indexer stops rather than replacing, or quarantining, the existing artifact."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)
    first = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)
    stored = pathlib.Path(first["index_location"]).read_bytes()

    with pytest.raises(processing.IndexArtifactConflictError, match="content contract"):
        _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED, with_extension=True)
    assert pathlib.Path(first["index_location"]).read_bytes() == stored


def test_process_one_video_refuses_to_overwrite_an_artifact_naming_another_source(tmp_path: pathlib.Path) -> None:
    """Two sources mapping to one artifact path (e.g. two roots sharing session IDs) stop the run."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)
    first = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)
    other = str(tmp_path / "elsewhere" / "session-a" / "unit-00" / "video-1.mp4")
    write_artifact_row(
        {**artifact_row(first["index_location"]), "media_location": other, "index_location": first["index_location"]}
    )

    with pytest.raises(processing.IndexArtifactConflictError, match=f"already indexes {other!r}"):
        _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)


def _lose_the_create_race(monkeypatch: pytest.MonkeyPatch, **winner: object) -> dict[str, bytes]:
    """Make another run create the artifact, as this run's artifact with *winner* fields, just before this write."""
    created: dict[str, bytes] = {}
    real_write_if_absent = processing.write_if_absent

    def concurrent_create(location: str, data: bytes, **kwargs: Any) -> bool:  # noqa: ANN401
        sink = io.BytesIO()
        write_index_artifact(attrs.evolve(read_index_artifact(data), **winner), sink)
        created[location] = sink.getvalue()
        assert real_write_if_absent(location, created[location], **kwargs)
        return real_write_if_absent(location, data, **kwargs)

    monkeypatch.setattr(processing, "write_if_absent", concurrent_create)
    return created


def test_process_one_video_detects_another_source_creating_its_artifact_concurrently(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runs that both found no artifact cannot both publish: the second sees the first's source and stops."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)
    other = str(tmp_path / "elsewhere" / "session-a" / "unit-00" / "video-1.mp4")
    created = _lose_the_create_race(monkeypatch, media_location=other)

    with pytest.raises(processing.IndexArtifactConflictError, match=f"already indexes {other!r}"):
        _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)
    [(location, winner)] = created.items()
    assert pathlib.Path(location).read_bytes() == winner


def test_process_one_video_reuses_a_matching_artifact_created_concurrently(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A concurrent run indexing the same source wins the create, and its artifact is kept rather than replaced."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)
    created = _lose_the_create_race(monkeypatch, media_etag="winner")
    monkeypatch.setattr(processing, "write_media", _fail_if_called("write_media"))

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "success"
    assert pathlib.Path(result["index_location"]).read_bytes() == created[result["index_location"]]


def test_process_one_video_places_an_artifact_beside_its_source(tmp_path: pathlib.Path) -> None:
    """Beside-source placement nests below the session in the source's own tree."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)
    config = _config_stub(tmp_path, index_placement={"mode": "beside_source", "optional_path": "derived"})

    result = processing.process_one_video(
        {"video_id": make_video_id(str(media_path)), "media_location": str(media_path)}, config=config
    )

    assert result["index_location"] == f"{tmp_path}/session-a/derived/unit-00/video-1.mp4.index.arrow"
    assert pathlib.Path(result["index_location"]).is_file()


def test_process_one_video_propagates_a_denied_artifact_write(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A destination that refuses the write is an environment failure, not a per-video error row."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)

    def deny(*_args: object, **_kwargs: object) -> None:
        msg = "write denied"
        raise PermissionError(msg)

    monkeypatch.setattr(processing, "write_if_absent", deny)
    with pytest.raises(PermissionError, match="write denied"):
        _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)


def test_process_one_video_does_not_retry_a_source_parse_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source that fails to parse is read once; retrying walks a possibly large source for the same failure."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    media_path.parent.mkdir(parents=True, exist_ok=True)
    media_path.write_bytes(bf.pack_box("ftyp", b"isom") + bf.pack_box("moov", b"not-real-content"))

    calls: list[str] = []
    real_get_moov_auto = box_locate.get_moov_auto

    def _counting_get_moov_auto(*args: Any, **kwargs: Any) -> bytes:  # noqa: ANN401
        calls.append("get_moov_auto")
        return real_get_moov_auto(*args, **kwargs)

    monkeypatch.setattr(box_locate, "get_moov_auto", _counting_get_moov_auto)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "failed"
    assert len(calls) == 1
    assert not (tmp_path / "index").exists()


def test_process_one_video_does_not_rewalk_a_moof_walk_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A walk that finds no fragments failed on source bytes and is not retried."""
    _capture_warnings(monkeypatch)
    media_path = tmp_path / "session-a" / "unit-00" / "extra" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)
    moof_walks = _count_calls(monkeypatch, processing, "walk_moofs")

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_FRAGMENTED, session_id_path_depth=3)

    assert result["status"] == "failed"
    assert result["error_type"] == "NoFragmentsFoundError"
    assert len(moof_walks) == 1
    assert "no moof boxes found" in capfd.readouterr().err


def _count_calls(monkeypatch: pytest.MonkeyPatch, owner: object, name: str) -> list[None]:
    calls: list[None] = []
    original = getattr(owner, name)

    def counting(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        calls.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, counting)
    return calls


def test_process_one_video_sibling_unit_dirs_do_not_share_artifacts(tmp_path: pathlib.Path) -> None:
    """Videos with the same filename in sibling unit directories retain distinct identities and indexes."""
    media_path_a = tmp_path / "session-a" / "unit-00" / "video.mp4"
    media_path_b = tmp_path / "session-a" / "unit-01" / "video.mp4"
    _write_synthetic_nonfragmented_mp4(media_path_a, frame_count=1, keyframe_index=0, ctts_offset=None)
    _write_synthetic_nonfragmented_mp4(media_path_b, frame_count=2, keyframe_index=0, ctts_offset=None)

    result_a = _call(tmp_path, media_path_a, container_kind=CONTAINER_KIND_NONFRAGMENTED)
    result_b = _call(tmp_path, media_path_b, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result_a["status"] == "success"
    assert result_b["status"] == "success"
    assert result_a["video_id"] != result_b["video_id"]

    # The first video's own frame index is still exactly its own -- not clobbered by the second.
    frame_table_a, _metadata_row_a = artifact_record(result_a)
    frame_table_b, _metadata_row_b = artifact_record(result_b)
    assert frame_table_a.num_rows == 1
    assert frame_table_b.num_rows == 2


def test_process_one_video_with_an_extension_fails_an_ambiguous_track(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """The box walker's refusal of two video traks lands as a failed result, same error type."""
    _capture_warnings(monkeypatch)
    video_entry = struct.pack(">6sH", b"\x00" * 6, 1) + b"\x00" * 78
    video_stsd = bf.pack_box("stsd", struct.pack(">II", 0, 1) + bf.pack_box("avc1", video_entry))
    video_trak = bf.pack_box(
        "trak", bf.tkhd_box() + bf.pack_box("mdia", bf.pack_box("minf", bf.pack_box("stbl", video_stsd)))
    )
    moov = bf.pack_box("moov", bf.mvhd_box() + video_trak + video_trak)
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    media_path.parent.mkdir(parents=True, exist_ok=True)
    media_path.write_bytes(bf.pack_box("ftyp", b"isom") + moov + bf.pack_box("mdat", b"data"))

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED, with_extension=True)

    assert result["status"] == "failed"
    assert result["error_type"] == AmbiguousVideoTrackError.__name__
    assert set(VIDEO_MANIFEST_SCHEMA.names) <= set(result)
    assert "could not be indexed" in capfd.readouterr().err


class _NoOpExtension:
    """An extension that registers no UUID decoders and contributes one null column."""

    uuid_handlers = ()
    frame_schema = pa.schema([pa.field("eof_ns", pa.int64())])

    def frame_columns(self, extraction: processing.Mp4Extraction) -> pa.RecordBatch:
        return pa.RecordBatch.from_arrays(
            [pa.nulls(len(extraction.video_track.size), type=pa.int64())], schema=self.frame_schema
        )


def test_process_one_video_indexes_fragment_composition_offsets_only_without_an_extension(
    tmp_path: pathlib.Path,
) -> None:
    """PyAV indexes a fragment shape the box walker refuses; an extension still needs the walker to read it."""
    media_path = tmp_path / "session-a" / "unit-00" / "extra" / "video-1.mp4"
    _write_synthetic_fragmented_mp4(
        media_path,
        moof_rows=[
            (0, bf.pack_moof(bf.real_traf(decode_time=0, data_offset=32, sample_size=500, composition_offset=100))),
        ],
    )
    config = _config_stub(tmp_path, container_kind=CONTAINER_KIND_FRAGMENTED, session_id_path_depth=3)
    row = {"video_id": make_video_id(str(media_path)), "media_location": str(media_path)}

    indexed = processing.process_one_video(row, config=config)
    with_extension = processing.process_one_video(
        row,
        config=_config_stub(
            tmp_path,
            container_kind=CONTAINER_KIND_FRAGMENTED,
            session_id_path_depth=3,
            output_path=tmp_path / "walker",
        ),
        extension_factory=lambda _media_location: _NoOpExtension(),
    )

    assert indexed["status"] == "success"
    frame_table, _metadata_row = artifact_record(indexed)
    assert frame_table.column("composition_offset_ticks").to_pylist() == [100]
    assert with_extension["status"] == "failed"
    assert with_extension["error_type"] == CompositionOffsetUnsupportedError.__name__


def test_process_one_video_never_runs_the_box_walker_without_an_extension(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PyAV alone builds the standard frame index; the walker runs only when an extension decodes UUID boxes."""

    def unexpected_walk(*_args: object, **_kwargs: object) -> None:
        pytest.fail("the box walker must not run without an extension")

    monkeypatch.setattr(processing, "parse_video_track", unexpected_walk)
    monkeypatch.setattr(processing, "parse_fragment_table", unexpected_walk)
    nonfragmented = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(nonfragmented, frame_count=3)
    fragmented = tmp_path / "session-a" / "unit-00" / "extra" / "video-1.mp4"
    _write_synthetic_fragmented_mp4(fragmented)

    assert _call(tmp_path, nonfragmented, container_kind=CONTAINER_KIND_NONFRAGMENTED)["status"] == "success"
    fragmented_result = _call(tmp_path, fragmented, container_kind=CONTAINER_KIND_FRAGMENTED, session_id_path_depth=3)
    assert fragmented_result["status"] == "success"


def test_process_one_video_with_an_extension_never_runs_pyav(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The box walker alone indexes a video when an extension decodes its UUID boxes."""

    def unexpected_index(*_args: object, **_kwargs: object) -> None:
        pytest.fail("PyAV must not index a video an extension reads")

    monkeypatch.setattr(processing, "index_from_boxes", unexpected_index)
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path, frame_count=3)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED, with_extension=True)

    assert result["status"] == "success"


def _capture_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route expected warnings through the current capture stream, including in -s runs."""

    def captured_warning(message: str, *args: object) -> None:
        sys.stderr.write(message.format(*args) + "\n")

    monkeypatch.setattr(processing.logger, "warning", captured_warning)


def test_process_one_video_metadata_construction_failure_is_a_failed_row_not_a_crash(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """A probe that indexes fine but fails Mp4Metadata's own construction is one failed row, not a crash."""
    _capture_warnings(monkeypatch)
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)

    def _raise_invalid_time_base(*_args: object, **_kwargs: object) -> None:
        msg = "time base denominator is 0"
        raise InvalidTimeBaseError(msg)

    monkeypatch.setattr(processing.Mp4Metadata, "from_video_probe", _raise_invalid_time_base)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "failed"
    assert result["error_type"] == InvalidTimeBaseError.__name__
    assert "time base denominator is 0" in capfd.readouterr().err


def test_process_one_video_arrow_construction_failure_is_a_failed_row_not_a_crash(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Arrow construction errors become per-video failures after successful parsing."""
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)

    def _raise_arrow_invalid(*args: object, **kwargs: object) -> None:  # noqa: ARG001
        msg = "Value too large to fit in C integer type"
        raise pa.ArrowInvalid(msg)

    monkeypatch.setattr(processing, "_frame_table", _raise_arrow_invalid)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "failed"
    assert result["error_type"] == pa.ArrowInvalid.__name__


def test_process_one_video_missing_media_location_fails_cleanly(tmp_path: pathlib.Path) -> None:
    """An explicit input URI has no upfront HEAD; a missing file at stat time fails only its video."""
    media_path = tmp_path / "session-a" / "unit-00" / "does-not-exist.mp4"

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "failed"
    assert result["error_type"] == "FileNotFoundError"
    assert result["video_id"] == make_video_id(str(media_path))
    assert result["media_location"] == str(media_path)


def _index_with_s3_error(tmp_path: pathlib.Path, operation: str, code: str) -> dict[str, Any]:
    client = S3Client(
        S3ClientConfig(aws_access_key_id="testing", aws_secret_access_key="testing", region="us-east-1")  # noqa: S106
    )
    uri = "s3://example-bucket/session-a/unit-00/video.mp4"
    with Stubber(client.s3) as s3:
        if operation == "get_object":
            s3.add_response("head_object", {"ContentLength": 4096})
        s3.add_client_error(operation, code, http_status_code=404)
        result = processing.process_one_video(
            {"video_id": make_video_id(uri), "media_location": uri},
            config=_config_stub(tmp_path),
            input_storage_client=client,
        )
        s3.assert_no_pending_responses()
        return result


@pytest.mark.parametrize(
    ("operation", "code", "message"),
    [("head_object", "404", "Object does not exist"), ("get_object", "NoSuchKey", "NoSuchKey")],
)
def test_process_one_video_records_missing_s3_video(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    operation: str,
    code: str,
    message: str,
) -> None:
    """A bare HEAD 404 or a key lost before the range GET is still a retryable per-video failure."""
    _capture_warnings(monkeypatch)
    result = _index_with_s3_error(tmp_path, operation, code)
    assert result["status"] == "failed"
    assert message in result["error_message"]
    assert "could not be indexed" in capfd.readouterr().err


def test_process_one_video_propagates_missing_s3_bucket(tmp_path: pathlib.Path) -> None:
    """A range GET that identifies a missing bucket must stop the run, not produce a failed-video row."""
    with pytest.raises(OSError, match="NoSuchBucket"):
        _index_with_s3_error(tmp_path, "get_object", "NoSuchBucket")


def test_process_one_video_nonfragmented_zero_samples_fails(tmp_path: pathlib.Path) -> None:
    """A moov-only video whose sample table parses to zero samples is refused, not reported success.

    Real finding from a real corpus's own validation: a video with no real fragments
    parsed "successfully" via this fallback path with frame_count=0 -- a genuinely fragmented
    moov's own stbl is always empty by design, so an empty result here can't be trusted to mean
    "genuinely non-fragmented."
    """
    media_path = tmp_path / "session-a" / "unit-00" / "video-1.mp4"
    _write_synthetic_nonfragmented_mp4(media_path, frame_count=0, keyframe_index=None, ctts_offset=None)

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_NONFRAGMENTED)

    assert result["status"] == "failed"
    assert result["error_type"] == EmptySampleTableError.__name__
    assert set(VIDEO_MANIFEST_SCHEMA.names) <= set(result)


def test_process_one_video_fragmented_zero_samples_fails(tmp_path: pathlib.Path) -> None:
    """A fragmented run whose file has zero real moof boxes is refused (NoFragmentsFoundError), not reported success."""
    media_path = tmp_path / "session-a" / "unit-00" / "extra" / "video-1.mp4"
    _write_synthetic_fragmented_mp4(media_path, moof_rows=[])

    result = _call(tmp_path, media_path, container_kind=CONTAINER_KIND_FRAGMENTED, session_id_path_depth=3)

    assert result["status"] == "failed"
    assert result["error_type"] == "NoFragmentsFoundError"


def test_process_one_video_instance_lazily_builds_and_caches_a_local_client(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_ProcessOneVideo resolves get_storage_client on the first row, once per role, and reuses it after."""
    calls: list[tuple[str, bool]] = []

    def _fake_get_storage_client(target_path: str, *, profile_name: str, can_overwrite: bool = False) -> None:
        calls.append((target_path, can_overwrite))
        assert profile_name == "default"

    monkeypatch.setattr(processing, "get_storage_client", _fake_get_storage_client)

    media_path_a = tmp_path / "session-a" / "unit-00" / "camera_a.mp4"
    media_path_b = tmp_path / "session-a" / "unit-00" / "camera_b.mp4"
    _write_synthetic_nonfragmented_mp4(media_path_a)
    _write_synthetic_nonfragmented_mp4(media_path_b)

    config = _config_stub(tmp_path)
    instance = processing._ProcessOneVideo(config=config)
    result_a = instance(
        pa.Table.from_pylist([{"video_id": make_video_id(str(media_path_a)), "media_location": str(media_path_a)}])
    ).to_pylist()[0]
    result_b = instance(
        pa.Table.from_pylist([{"video_id": make_video_id(str(media_path_b)), "media_location": str(media_path_b)}])
    ).to_pylist()[0]

    assert result_a["status"] == "success"
    assert result_b["status"] == "success"
    assert calls == [(str(media_path_a), False), (config.output.index_root, True)]  # only the first row resolves


def test_process_one_video_instance_resolves_a_separate_client_per_storage_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run mixing local and s3:// media_locations gets the right client for each, not just the first row's."""
    resolved: dict[str, object] = {}
    overwrite: dict[str, bool] = {}

    def _fake_get_storage_client(target_path: str, *, profile_name: str, can_overwrite: bool = False) -> object:
        assert profile_name == "default"
        client = object() if target_path.startswith("s3://") else None
        resolved[target_path] = client
        overwrite[target_path] = can_overwrite
        return client

    monkeypatch.setattr(processing, "get_storage_client", _fake_get_storage_client)

    seen_clients: list[object] = []

    def _fake_process_one_video(
        row: dict[str, Any],
        *,
        input_storage_client: object,
        output_storage_client: object,
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, Any]:
        del kwargs, output_storage_client
        seen_clients.append(input_storage_client)
        return {"status": "success", "video_id": row["video_id"], "media_location": row["media_location"]}

    monkeypatch.setattr(processing, "process_one_video", _fake_process_one_video)

    config_stub = ResolvedMp4IndexConfig.model_validate(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {"uris": ["/local/a.mp4"], "container_kind": "nonfragmented"},
            "output": {"path": "/local"},
        }
    )
    instance = processing._ProcessOneVideo(config=config_stub)
    instance(pa.Table.from_pylist([{"video_id": "a", "media_location": "/local/a.mp4"}])).to_pylist()[0]
    instance(pa.Table.from_pylist([{"video_id": "b", "media_location": "s3://bucket/b.mp4"}])).to_pylist()[0]
    instance(pa.Table.from_pylist([{"video_id": "c", "media_location": "/local/c.mp4"}])).to_pylist()[0]

    # One resolution per scheme and write permission, not per row -- the local index root only
    # resolves once, with overwrite permission, for every local row.
    assert sorted(resolved) == ["/local/a.mp4", "/local/index", "s3://bucket/b.mp4"]
    assert overwrite == {"/local/a.mp4": False, "/local/index": True, "s3://bucket/b.mp4": False}
    assert seen_clients[0] is None
    assert seen_clients[1] is resolved["s3://bucket/b.mp4"]
    assert seen_clients[1] is not None
    assert seen_clients[2] is None


@pytest.mark.parametrize(
    ("input_location", "output_root"),
    [("s3://bucket/a.mp4", "/local"), ("/local/a.mp4", "s3://bucket/out")],
)
def test_process_one_video_instance_resolves_a_separate_output_client_from_the_input_one(
    monkeypatch: pytest.MonkeyPatch,
    input_location: str,
    output_root: str,
) -> None:
    """Local/S3 inputs and artifact destinations resolve independent clients in both directions."""
    resolved: dict[str, object] = {}
    overwrite: dict[str, bool] = {}

    def _fake_get_storage_client(target_path: str, *, profile_name: str, can_overwrite: bool = False) -> object:
        assert profile_name == "default"
        client = object() if target_path.startswith("s3://") else None
        resolved[target_path] = client
        overwrite[target_path] = can_overwrite
        return client

    monkeypatch.setattr(processing, "get_storage_client", _fake_get_storage_client)

    seen: dict[str, object] = {}

    def _fake_process_one_video(
        row: dict[str, Any],
        *,
        input_storage_client: object,
        output_storage_client: object,
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, Any]:
        del kwargs
        seen["input_storage_client"] = input_storage_client
        seen["output_storage_client"] = output_storage_client
        return {"status": "success", "video_id": row["video_id"], "media_location": row["media_location"]}

    monkeypatch.setattr(processing, "process_one_video", _fake_process_one_video)

    config_stub = ResolvedMp4IndexConfig.model_validate(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {"uris": [input_location], "container_kind": "nonfragmented"},
            "output": {"path": output_root},
        }
    )
    instance = processing._ProcessOneVideo(config=config_stub)
    instance(pa.Table.from_pylist([{"video_id": "a", "media_location": input_location}])).to_pylist()[0]

    assert seen["input_storage_client"] is resolved[input_location]
    assert config_stub.output.index_root is not None
    assert seen["output_storage_client"] is resolved[config_stub.output.index_root]
    assert overwrite[config_stub.output.index_root] is True
    assert (seen["input_storage_client"] is not None) == input_location.startswith("s3://")
    assert (seen["output_storage_client"] is not None) == output_root.startswith("s3://")


def test_extension_uses_extracted_bytes_in_the_complete_record(tmp_path: pathlib.Path) -> None:
    """Extension columns and standard samples are assembled together from one extraction."""
    media = tmp_path / "session" / "unit-00" / "camera.mp4"
    moov = _write_synthetic_nonfragmented_mp4(media)
    calls: list[processing.Mp4Extraction] = []

    class Extension:
        uuid_handlers = ()
        frame_schema = pa.schema([pa.field(name, pa.int64()) for name in ("eof_ns", "sof_ns", "moe_ns")])

        def frame_columns(self, extraction: processing.Mp4Extraction) -> pa.RecordBatch:
            calls.append(extraction)
            return pa.RecordBatch.from_arrays(
                [pa.array([123], type=pa.int64()), pa.nulls(1, type=pa.int64()), pa.array([100], type=pa.int64())],
                schema=self.frame_schema,
            )

    result = processing.process_one_video(
        {"video_id": make_video_id(str(media)), "media_location": str(media)},
        config=_config_stub(tmp_path),
        extension_factory=lambda _media_location: Extension(),
    )

    frames, metadata = artifact_record(result)
    assert result["status"] == "success"
    assert len(calls) == 1
    assert calls[0].media_location == str(media)
    assert calls[0].moov_bytes == moov
    assert calls[0].moof_rows is None
    assert metadata["frame_count"] == len(calls[0].video_track.size) == 1
    assert frames.select(["eof_ns", "sof_ns", "moe_ns"]).to_pylist() == [{"eof_ns": 123, "sof_ns": None, "moe_ns": 100}]


@pytest.mark.parametrize("invalid", ["standard", "unknown", "duplicate", "type", "count", "schema", "nulls"])
def test_invalid_extension_columns_propagate(tmp_path: pathlib.Path, invalid: str) -> None:
    """Extension contract violations fail the attempt without quarantining the video or writing an artifact."""
    media = tmp_path / "session" / "unit-00" / "video.mp4"
    _write_synthetic_nonfragmented_mp4(media)
    row = {"video_id": make_video_id(str(media)), "media_location": str(media)}
    config = _config_stub(tmp_path)

    class Extension:
        uuid_handlers = ()
        frame_schema = pa.schema([pa.field("eof_ns", pa.int64())])

        def frame_columns(self, _extraction: processing.Mp4Extraction) -> pa.RecordBatch:
            name = {"standard": "dts_ticks", "unknown": "custom"}.get(invalid, "eof_ns")
            dtype = pa.string() if invalid == "type" else pa.int64()
            fields = [pa.field(name, dtype, nullable=invalid != "nulls")]
            arrays = [pa.array(["value"] if invalid == "type" else [123], type=dtype)]
            if invalid == "duplicate":
                fields *= 2
                arrays *= 2
            elif invalid == "count":
                arrays = [pa.array([123, 456], type=dtype)]
            elif invalid == "nulls":
                arrays = [pa.nulls(1, type=dtype)]
            schema = pa.schema(fields)
            if invalid != "schema":
                self.frame_schema = schema
            else:
                self.frame_schema = pa.schema([pa.field("sof_ns", pa.int64())])
            return pa.RecordBatch.from_arrays(arrays, schema=schema)

    message = {
        "standard": "supplied more than once",
        "unknown": "Unknown frame column",
        "duplicate": "supplied more than once",
        "type": "incompatible type",
        "count": "rows for",
        "schema": "declared schema",
        "nulls": "non-nullable but contains nulls",
    }[invalid]
    with pytest.raises(ValueError, match=message):
        processing.process_one_video(row, config=config, extension_factory=lambda _media_location: Extension())
    assert not (tmp_path / "output" / "index").exists()


@pytest.mark.parametrize(
    "error_type",
    [ValueError, pa.ArrowInvalid, OverflowError, FileNotFoundError, RuntimeError, IndexError, struct.error],
)
def test_uuid_callback_bugs_propagate(tmp_path: pathlib.Path, error_type: type[Exception]) -> None:
    """Handler bugs must not be mistaken for truncated standard MP4 data."""
    media = tmp_path / "session" / "unit-00" / "video.mp4"
    media.parent.mkdir(parents=True)
    identifier = b"1234567890abcdef"
    moov = bf.synthetic_moov(
        frame_count=1,
        keyframe_index=0,
        ctts_offset=None,
        stbl_extra_children=bf.uuid_box(identifier, b"payload"),
    )
    media.write_bytes(bf.synthetic_nonfragmented_mp4(moov, frame_count=1))
    row = {"video_id": make_video_id(str(media)), "media_location": str(media)}
    config = _config_stub(tmp_path)
    error = error_type("callback bug")

    class Extension:
        frame_schema = pa.schema([pa.field("eof_ns", pa.int64())])

        def __init__(self, _media_location: str) -> None:
            self.uuid_handlers = (
                UuidHandler(identifier, frozenset({("moov", "trak", "mdia", "minf", "stbl")}), self.parse),
            )

        def parse(self, _payload: bytes, _box: BoxLocation) -> None:
            raise error

        def frame_columns(self, _extraction: processing.Mp4Extraction) -> pa.RecordBatch:
            pytest.fail("Failed callbacks must not reach record assembly")

    with pytest.raises(error_type) as caught:
        processing.process_one_video(row, config=config, extension_factory=Extension)
    assert caught.value is error


@pytest.mark.parametrize("failure_stage", ["factory", "uuid_handlers"])
def test_extension_setup_refusal_does_not_refetch(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    failure_stage: str,
) -> None:
    """Setup refusals retain their per-video error after a single source read."""

    def captured_warning(message: str, *args: object) -> None:
        sys.stderr.write(message.format(*args) + "\n")

    monkeypatch.setattr(processing.logger, "warning", captured_warning)
    media = tmp_path / "session" / "unit-00" / "video.mp4"
    _write_synthetic_nonfragmented_mp4(media)
    row = {"video_id": make_video_id(str(media)), "media_location": str(media)}
    config = _config_stub(tmp_path)

    class SetupRefusalError(UnindexableVideoError):
        pass

    error = SetupRefusalError("extension setup refused this video")
    setup_calls: list[str] = []

    class Extension:
        def __init__(self, _media_location: str) -> None:
            setup_calls.append(_media_location)
            if failure_stage == "factory":
                raise error

        @property
        def uuid_handlers(self) -> tuple[UuidHandler, ...]:
            raise error

    source_reads: list[str] = []
    original_get_moov_auto = processing.box_locate.get_moov_auto

    def get_moov_auto(file_size: int, fetch_range: processing.FetchRange, *, source_name: str) -> bytes:
        source_reads.append(source_name)
        if len(source_reads) > 1:
            msg = "source unavailable on unexpected refetch"
            raise FileNotFoundError(msg)
        return original_get_moov_auto(file_size, fetch_range, source_name=source_name)

    monkeypatch.setattr(processing.box_locate, "get_moov_auto", get_moov_auto)
    result = processing.process_one_video(row, config=config, extension_factory=Extension)

    assert result["status"] == "failed"
    assert result["error_type"] == "SetupRefusalError"
    assert result["error_message"] == str(error)
    assert setup_calls == [str(media)]
    assert len(source_reads) == 1
    assert str(error) in capfd.readouterr().err


@pytest.mark.parametrize("error_type", [ValueError, pa.ArrowInvalid, OverflowError, FileNotFoundError])
@pytest.mark.parametrize("failure_stage", ["factory", "columns"])
def test_extension_bugs_propagate(tmp_path: pathlib.Path, error_type: type[Exception], failure_stage: str) -> None:
    """Unexpected extension failures retain their original exception and do not become failed rows."""
    media = tmp_path / "session" / "unit-00" / "video.mp4"
    _write_synthetic_nonfragmented_mp4(media)
    row = {"video_id": make_video_id(str(media)), "media_location": str(media)}
    config = _config_stub(tmp_path)
    error = error_type("extension bug")

    class Extension:
        uuid_handlers = ()
        frame_schema = pa.schema([pa.field("eof_ns", pa.int64())])

        def __init__(self, _media_location: str) -> None:
            if failure_stage == "factory":
                raise error

        def frame_columns(self, _extraction: processing.Mp4Extraction) -> pa.RecordBatch:
            raise error

    with pytest.raises(error_type) as caught:
        processing.process_one_video(row, config=config, extension_factory=Extension)
    assert caught.value is error
