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
"""Round-trip and validation of single-row MP4 index artifacts."""

import io
from collections.abc import Callable
from datetime import UTC, datetime

import attrs
import pyarrow as pa
import pytest
from pyarrow import ipc

from cosmos_curator.sensors.containers.mp4 import index_artifact
from cosmos_curator.sensors.containers.mp4.index import Mp4Metadata
from cosmos_curator.sensors.containers.mp4.index_artifact import (
    FRAME_INDEX_SCHEMA,
    InvalidIndexArtifactError,
    Mp4IndexArtifact,
    read_index_artifact,
    write_index_artifact,
)
from tests.cosmos_curator.next.recipes.mp4_index._record_fixtures import _FRAME_ROWS, _METADATA_ROW

_FRAMES = pa.Table.from_pylist(
    [{**row, "composition_offset_ticks": 0} for row in _FRAME_ROWS], schema=FRAME_INDEX_SCHEMA
)


def _artifact(**overrides: object) -> Mp4IndexArtifact:
    fields: dict[str, object] = {
        "metadata": Mp4Metadata.from_row(_METADATA_ROW),
        "moov_bytes": b"\x00\x00\x00\x08moov",
        "moofs": ((100, b"\x00\x00\x00\x08moof"), (300, b"\x00\x00\x00\x09moof!")),
        "frames": _FRAMES,
        "media_location": "s3://bucket/session/unit-00/front.mp4",
        "media_size_bytes": 1234,
        "content_contract": {"format_version": 1, "indexer": "pyav"},
        "media_last_modified": datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        "media_etag": "abc-2",
    }
    fields.update(overrides)
    return Mp4IndexArtifact(**fields)  # type: ignore[arg-type]


def _encoded(artifact: Mp4IndexArtifact) -> bytes:
    sink = io.BytesIO()
    write_index_artifact(artifact, sink)
    return sink.getvalue()


def _stored_table(artifact: Mp4IndexArtifact) -> pa.Table:
    with ipc.open_file(pa.BufferReader(_encoded(artifact))) as reader:
        return reader.read_all()


def _ipc_bytes(table: pa.Table) -> bytes:
    sink = io.BytesIO()
    with ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue()


@pytest.mark.parametrize("as_stream", [False, True])
def test_artifact_round_trips_every_field(*, as_stream: bool) -> None:
    """Bytes or a non-seekable read yield the same typed artifact, frames kept Arrow-native."""
    artifact = _artifact()
    data = _encoded(artifact)

    restored = read_index_artifact(io.BufferedReader(io.BytesIO(data)) if as_stream else data)

    assert restored == artifact
    assert restored.frames.schema == FRAME_INDEX_SCHEMA


def test_artifact_bytes_alone_yield_an_indexed_video() -> None:
    """The frame index, metadata, and moov come from the artifact, with no source or libav."""
    indexed = read_index_artifact(_encoded(_artifact())).indexed_video()

    assert len(indexed.frame_index) == _METADATA_ROW["frame_count"]
    assert indexed.frame_index.offset.tolist() == [row["offset"] for row in _FRAME_ROWS]
    assert indexed.metadata.codec_name == _METADATA_ROW["codec_name"]
    assert indexed.moov_bytes == b"\x00\x00\x00\x08moov"


def test_artifact_preserves_int64_timing_and_independent_nulls() -> None:
    """Sensor clocks keep integer precision past float64's range, with SOF/MOE nulls kept apart."""
    frames = _FRAMES.set_column(
        _FRAMES.schema.get_field_index("eof_ns"),
        FRAME_INDEX_SCHEMA.field("eof_ns"),
        pa.array([9_007_199_254_740_993 + index for index in range(len(_FRAMES))], type=pa.int64()),
    ).set_column(
        _FRAMES.schema.get_field_index("moe_ns"),
        FRAME_INDEX_SCHEMA.field("moe_ns"),
        pa.array([9_007_199_254_740_001, None, 9_007_199_254_740_003], type=pa.int64()),
    )

    restored = read_index_artifact(_encoded(_artifact(frames=frames))).indexed_video().frame_index

    assert restored.eof_ns is not None
    assert restored.eof_ns.tolist() == frames["eof_ns"].to_pylist()
    assert restored.sof_ns is None
    assert restored.moe_ns is not None
    assert restored.moe_ns.mask.tolist() == [False, True, False]


def test_reader_rejects_a_frame_field_arrow_could_cast() -> None:
    """Float timing is refused rather than cast, which could conceal lost precision."""
    float_frames = pa.schema(
        [field.with_type(pa.float64()) if field.name == "eof_ns" else field for field in FRAME_INDEX_SCHEMA]
    )
    table = _stored_table(_artifact())
    frames = pa.array(
        [[{**row, "eof_ns": 1.0} for row in _FRAMES.to_pylist()]],
        type=pa.large_list(pa.field("item", pa.struct(float_frames), nullable=False)),
    )
    corrupt = _replace_column(table, "frames", pa.field("frames", frames.type, nullable=False), frames)
    with pytest.raises(InvalidIndexArtifactError, match="'frames' must have type"):
        read_index_artifact(_ipc_bytes(corrupt))


def test_artifact_without_fragments_or_frames_round_trips() -> None:
    """A nonfragmented, empty index stores empty lists rather than nulls."""
    artifact = _artifact(
        moofs=(),
        frames=_FRAMES.slice(0, 0),
        metadata=attrs.evolve(Mp4Metadata.from_row(_METADATA_ROW), frame_count=0),
        media_last_modified=None,
        media_etag=None,
    )
    assert read_index_artifact(_encoded(artifact)) == artifact


def _replace_column(table: pa.Table, name: str, field: pa.Field, values: pa.Array) -> pa.Table:
    return table.set_column(table.schema.get_field_index(name), field, values)


_CORRUPTIONS: dict[str, tuple[Callable[[pa.Table], pa.Table], str]] = {
    "unsupported version": (
        lambda table: table.replace_schema_metadata({**table.schema.metadata, b"mp4_index.format_version": b"2"}),
        "format version '2' is not supported",
    ),
    "undecodable version": (
        lambda table: table.replace_schema_metadata({**table.schema.metadata, b"mp4_index.format_version": b"\xff"}),
        "is not supported",
    ),
    "foreign format": (
        lambda table: table.replace_schema_metadata({**table.schema.metadata, b"mp4_index.format": b"something-else"}),
        "format is",
    ),
    "multiple rows": (lambda table: pa.concat_tables([table, table]), "exactly one row"),
    "wrong type": (
        lambda table: _replace_column(
            table, "media_size_bytes", pa.field("media_size_bytes", pa.string()), pa.array(["1234"])
        ),
        "must have type int64",
    ),
    "missing column": (lambda table: table.drop_columns(["moov_bytes"]), "missing"),
    "null column": (
        lambda table: _replace_column(
            table, "moov_bytes", table.schema.field("moov_bytes"), pa.nulls(1, type=pa.binary())
        ),
        "'moov_bytes' contains nulls",
    ),
    "frame count": (
        lambda table: _replace_column(
            table,
            "metadata",
            table.schema.field("metadata"),
            pa.array([{**_METADATA_ROW, "frame_count": 99}], type=table.schema.field("metadata").type),
        ),
        "metadata states 99",
    ),
}


@pytest.mark.parametrize("corruption", sorted(_CORRUPTIONS))
def test_reader_rejects_invalid_artifacts(corruption: str) -> None:
    """Readers accept only supported versions of the exact single-row typed shape."""
    corrupt, message = _CORRUPTIONS[corruption]
    with pytest.raises(InvalidIndexArtifactError, match=message):
        read_index_artifact(_ipc_bytes(corrupt(_stored_table(_artifact()))))


def test_reader_rejects_bytes_that_are_not_arrow_ipc() -> None:
    """Truncated or foreign bytes are an invalid artifact, not an Arrow-specific error."""
    data = _encoded(_artifact())
    with pytest.raises(InvalidIndexArtifactError, match="not a readable Arrow IPC file"):
        read_index_artifact(data[: len(data) // 2])


def test_supported_versions_include_the_written_version() -> None:
    """A writer never produces an artifact its own reader refuses."""
    assert index_artifact.FORMAT_VERSION in index_artifact.SUPPORTED_FORMAT_VERSIONS


@pytest.mark.parametrize("fault", ["schema", "nulls"])
def test_writer_rejects_frames_outside_the_frame_schema(fault: str) -> None:
    """Frames must match FRAME_INDEX_SCHEMA exactly, without nulls in required fields."""
    if fault == "schema":
        frames = _FRAMES.drop_columns(["moe_ns"])
    else:
        nullable = pa.schema([pa.field(field.name, field.type) for field in FRAME_INDEX_SCHEMA])
        frames = pa.Table.from_pylist([{**row, "dts_ticks": None} for row in _FRAMES.to_pylist()], schema=nullable)
    with pytest.raises(InvalidIndexArtifactError):
        _encoded(_artifact(frames=frames))
