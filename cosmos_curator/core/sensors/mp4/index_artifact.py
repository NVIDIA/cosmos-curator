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

"""One video's MP4 index as a self-contained, single-row Arrow IPC file.

The row holds the stream metadata, the source's ``moov``, every ``moof`` at its source offset,
the decode-order frame index, and the identity of the source it was built from. Schema metadata
records the format name, the format version, and the producer's content contract.

Readers and writers take bytes or binary streams only; locating and storing artifacts is the
caller's concern.
"""

import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any, BinaryIO, Final

import attrs
import pyarrow as pa
from pyarrow import ipc

from cosmos_curator.core.sensors.data.mp4 import IndexedVideo, Mp4FrameIndex, Mp4Metadata

FORMAT_NAME: Final = "cosmos-curator.mp4-index"
FORMAT_VERSION: Final = 1
#: Every format version :func:`read_index_artifact` accepts.
SUPPORTED_FORMAT_VERSIONS: Final = frozenset({1})

_FORMAT_NAME_KEY = b"mp4_index.format"
_FORMAT_VERSION_KEY = b"mp4_index.format_version"
_CONTENT_CONTRACT_KEY = b"mp4_index.content_contract"

#: One struct per sample, in decode order. Ticks use the video's metadata time base,
#: without edit-list shifts. Upstream-provided EOF/SOF/MOE are expressed in nanoseconds
#: and are all-null for ordinary MP4s. Composition offsets are null
#: when absent; explicit offsets, including zero, remain signed integers.
FRAME_INDEX_SCHEMA = pa.schema(
    [
        pa.field("dts_ticks", pa.int64(), nullable=False),
        pa.field("composition_offset_ticks", pa.int64(), nullable=True),
        pa.field("is_keyframe", pa.bool_(), nullable=False),
        pa.field("offset", pa.int64(), nullable=False),  # packet data start
        pa.field("size", pa.int64(), nullable=False),
        pa.field("eof_ns", pa.int64(), nullable=True),
        pa.field("sof_ns", pa.int64(), nullable=True),
        pa.field("moe_ns", pa.int64(), nullable=True),
    ]
)


#: Stream metadata, mirrored in memory by ``Mp4Metadata``.
VIDEO_METADATA_SCHEMA = pa.schema(
    [
        pa.field("track_id", pa.int64(), nullable=False),  # native unsigned 32-bit MP4 ID, not a stream position
        pa.field("codec_name", pa.string(), nullable=False),
        pa.field("extradata", pa.binary(), nullable=False),
        pa.field("time_base_num", pa.int32(), nullable=False),
        # mdhd's own timescale is unsigned 32-bit -- int64, not int32, so a real value above
        # int32's signed max (observed: 0x90000000) still fits.
        pa.field("time_base_den", pa.int64(), nullable=False),
        pa.field("frame_count", pa.int64(), nullable=False),
        pa.field("keyframe_count", pa.int64(), nullable=False),
        pa.field("width", pa.int32(), nullable=False),
        pa.field("height", pa.int32(), nullable=False),
        # avcC fields, also in extradata: null when PyAV indexed the video
        pa.field("avc_profile_idc", pa.int32(), nullable=True),
        pa.field("avc_constraint_flags", pa.int32(), nullable=True),
        pa.field("avc_level_idc", pa.int32(), nullable=True),
        pa.field("nal_length_size", pa.int32(), nullable=True),
        pa.field("chroma_format_idc", pa.int32(), nullable=True),
        pa.field("bit_depth_luma_minus8", pa.int32(), nullable=True),
        pa.field("bit_depth_chroma_minus8", pa.int32(), nullable=True),
        # btrt -- the encoder's own claimed bitrate, distinct from this schema's own measured bit_rate_bps;
        # null when PyAV indexed the video
        pa.field("buffer_size_db", pa.int64(), nullable=True),
        pa.field("max_bitrate_bps", pa.int64(), nullable=True),
        pa.field("avg_bitrate_bps", pa.int64(), nullable=True),
        # mvhd/tkhd fields libav does not report: null when PyAV indexed the video
        pa.field("movie_creation_time", pa.int64(), nullable=True),
        pa.field("movie_modification_time", pa.int64(), nullable=True),
        pa.field("track_creation_time", pa.int64(), nullable=True),
        pa.field("track_modification_time", pa.int64(), nullable=True),
        pa.field("track_matrix", pa.list_(pa.int32()), nullable=True),
        # tkhd's own width/height are unsigned 32-bit (16.16 fixed-point) -- int64, not int32,
        # for the same reason as time_base_den above.
        pa.field("track_display_width", pa.int64(), nullable=True),
        pa.field("track_display_height", pa.int64(), nullable=True),
        # edts/elst box, verbatim, header included; null when the track has no edit list
        pa.field("elst_bytes", pa.binary(), nullable=True),
        # The source's first top-level ftyp ahead of moov, verbatim, header included; null when it has
        # none. Decoder setup lays it out ahead of moov, so libav reads the brand it would from the source.
        pa.field("ftyp_bytes", pa.binary(), nullable=True),
        pa.field("avg_frame_rate_num", pa.int32(), nullable=False),
        pa.field("avg_frame_rate_den", pa.int32(), nullable=False),
        pa.field("bit_rate_bps", pa.int64(), nullable=False),
        pa.field("duration_ns", pa.int64(), nullable=False),
        pa.field("encoder_tag", pa.string(), nullable=True),
    ]
)

#: One ``moof`` box, header included, at its offset in the source.
MOOF_SCHEMA = pa.schema(
    [
        pa.field("moof_start", pa.int64(), nullable=False),
        pa.field("moof_bytes", pa.binary(), nullable=False),
    ]
)

INDEX_ARTIFACT_SCHEMA = pa.schema(
    [
        pa.field("metadata", pa.struct(VIDEO_METADATA_SCHEMA), nullable=False),
        # The source's moov, header included.
        pa.field("moov_bytes", pa.binary(), nullable=False),
        # Empty for a nonfragmented source.
        pa.field("moofs", pa.list_(pa.field("item", pa.struct(MOOF_SCHEMA), nullable=False)), nullable=False),
        pa.field(
            "frames", pa.large_list(pa.field("item", pa.struct(FRAME_INDEX_SCHEMA), nullable=False)), nullable=False
        ),
        pa.field("media_location", pa.string(), nullable=False),
        # The source's size when indexed: the staleness check.
        pa.field("media_size_bytes", pa.int64(), nullable=False),
        # Recorded where the store reports them; advisory only.
        pa.field("media_last_modified", pa.timestamp("us", tz="UTC"), nullable=True),
        pa.field("media_etag", pa.string(), nullable=True),
    ]
)


class InvalidIndexArtifactError(ValueError):
    """Bytes are not a valid index artifact of a supported format version."""


@attrs.define(frozen=True)
class Mp4IndexArtifact:
    """One video's persisted index and the identity of the source it describes.

    ``frames`` is a ``FRAME_INDEX_SCHEMA`` table in decode order. ``moofs`` pairs each ``moof``
    with its source offset, in file order. ``content_contract`` is the producer's JSON object
    describing what determined the content.
    """

    metadata: Mp4Metadata
    moov_bytes: bytes
    moofs: tuple[tuple[int, bytes], ...]
    frames: pa.Table
    media_location: str
    media_size_bytes: int
    content_contract: Mapping[str, Any]
    media_last_modified: datetime | None = None
    media_etag: str | None = None

    def indexed_video(self) -> IndexedVideo:
        """Build the in-memory frame index, metadata, and ``moov`` without opening the source.

        Raises:
            ValueError: The frame index cannot be interpreted; see
                :meth:`Mp4FrameIndex.from_frame_index_table`.

        """
        frame_index = Mp4FrameIndex.from_frame_index_table(
            self.frames,
            time_base_num=self.metadata.time_base_num,
            time_base_den=self.metadata.time_base_den,
            elst_bytes=self.metadata.elst_bytes,
        )
        return IndexedVideo(frame_index, self.metadata, self.moov_bytes)


def artifact_schema(content_contract: Mapping[str, Any]) -> pa.Schema:
    """Return :data:`INDEX_ARTIFACT_SCHEMA` with the format and *content_contract* in its metadata."""
    return INDEX_ARTIFACT_SCHEMA.with_metadata(
        {
            _FORMAT_NAME_KEY: FORMAT_NAME,
            _FORMAT_VERSION_KEY: str(FORMAT_VERSION),
            _CONTENT_CONTRACT_KEY: json.dumps(
                dict(content_contract), sort_keys=True, separators=(",", ":"), allow_nan=False
            ),
        }
    )


def write_index_artifact(artifact: Mp4IndexArtifact, sink: BinaryIO) -> None:
    """Write *artifact* to *sink* as one Arrow IPC file at :data:`FORMAT_VERSION`.

    Raises:
        InvalidIndexArtifactError: The artifact violates the schema, for example frames that do
            not match ``FRAME_INDEX_SCHEMA`` or disagree with ``metadata.frame_count``.

    """
    frames = artifact.frames
    if frames.schema.names != FRAME_INDEX_SCHEMA.names or frames.schema.types != FRAME_INDEX_SCHEMA.types:
        msg = f"index artifact frames must match FRAME_INDEX_SCHEMA, got {frames.schema}"
        raise InvalidIndexArtifactError(msg)
    values = pa.StructArray.from_arrays(
        [frames.column(name).combine_chunks() for name in FRAME_INDEX_SCHEMA.names], fields=list(FRAME_INDEX_SCHEMA)
    )
    frames_array = pa.LargeListArray.from_arrays(
        pa.array([0, len(values)], type=pa.int64()), values, type=INDEX_ARTIFACT_SCHEMA.field("frames").type
    )
    row = {
        "metadata": attrs.asdict(artifact.metadata),
        "moov_bytes": artifact.moov_bytes,
        "moofs": [{"moof_start": start, "moof_bytes": moof} for start, moof in artifact.moofs],
        "media_location": artifact.media_location,
        "media_size_bytes": artifact.media_size_bytes,
        "media_last_modified": artifact.media_last_modified,
        "media_etag": artifact.media_etag,
    }
    schema = artifact_schema(artifact.content_contract)
    table = pa.Table.from_arrays(
        [frames_array if field.name == "frames" else pa.array([row[field.name]], type=field.type) for field in schema],
        schema=schema,
    )
    _validate_table(table)
    with ipc.new_file(sink, schema) as writer:
        writer.write_table(table)


def read_index_artifact(source: bytes | BinaryIO) -> Mp4IndexArtifact:
    """Read and validate one artifact, whole; a stream need not be seekable.

    Frame columns stay Arrow-native and share the artifact's buffers.

    Raises:
        InvalidIndexArtifactError: *source* is not an artifact of a supported format version,
            or violates the schema.

    """
    data = source if isinstance(source, bytes) else source.read()
    try:
        with ipc.open_file(pa.BufferReader(data)) as reader:
            table = reader.read_all()
    except pa.ArrowException as exc:
        msg = f"index artifact is not a readable Arrow IPC file: {exc}"
        raise InvalidIndexArtifactError(msg) from exc
    content_contract = _content_contract(table.schema.metadata or {})
    _validate_table(table)
    row = {name: table.column(name)[0] for name in INDEX_ARTIFACT_SCHEMA.names}
    values = row["frames"].values
    try:
        metadata = Mp4Metadata.from_row(row["metadata"].as_py())
    except (TypeError, ValueError) as exc:
        msg = f"index artifact metadata is invalid: {exc}"
        raise InvalidIndexArtifactError(msg) from exc
    return Mp4IndexArtifact(
        metadata=metadata,
        moov_bytes=row["moov_bytes"].as_py(),
        moofs=tuple((moof["moof_start"], moof["moof_bytes"]) for moof in row["moofs"].as_py()),
        frames=pa.Table.from_arrays(
            [values.field(name) for name in FRAME_INDEX_SCHEMA.names], schema=FRAME_INDEX_SCHEMA
        ),
        media_location=row["media_location"].as_py(),
        media_size_bytes=row["media_size_bytes"].as_py(),
        content_contract=content_contract,
        media_last_modified=row["media_last_modified"].as_py(),
        media_etag=row["media_etag"].as_py(),
    )


def _content_contract(schema_metadata: Mapping[bytes, bytes]) -> dict[str, Any]:
    """Check the format name and version and return the embedded content contract."""
    if schema_metadata.get(_FORMAT_NAME_KEY) != FORMAT_NAME.encode():
        msg = f"index artifact format is {schema_metadata.get(_FORMAT_NAME_KEY)!r}, expected {FORMAT_NAME!r}"
        raise InvalidIndexArtifactError(msg)
    version = schema_metadata.get(_FORMAT_VERSION_KEY, b"").decode(errors="replace")
    if not version.isdigit() or int(version) not in SUPPORTED_FORMAT_VERSIONS:
        msg = (
            f"index artifact format version {version!r} is not supported; "
            f"this reader supports {sorted(SUPPORTED_FORMAT_VERSIONS)}"
        )
        raise InvalidIndexArtifactError(msg)
    try:
        contract = json.loads(schema_metadata.get(_CONTENT_CONTRACT_KEY, b""))
    except ValueError as exc:
        msg = f"index artifact content contract is not JSON: {exc}"
        raise InvalidIndexArtifactError(msg) from exc
    if not isinstance(contract, dict):
        msg = "index artifact content contract must be a JSON object"
        raise InvalidIndexArtifactError(msg)
    return contract


def _validate_table(table: pa.Table) -> None:
    """Require one row whose columns have the artifact's types, nulls only where nullable, and consistent counts."""
    if table.num_rows != 1:
        msg = f"index artifact must hold exactly one row, got {table.num_rows}"
        raise InvalidIndexArtifactError(msg)
    for field in INDEX_ARTIFACT_SCHEMA:
        index = table.schema.get_field_index(field.name)
        if index < 0:
            msg = f"index artifact column {field.name!r} is missing or duplicated"
            raise InvalidIndexArtifactError(msg)
        stored_type = table.schema.field(index).type
        if stored_type != field.type:
            msg = f"index artifact column {field.name!r} must have type {field.type}, got {stored_type}"
            raise InvalidIndexArtifactError(msg)
        for chunk in table.column(index).chunks:
            _require_values(chunk, field, field.name)
    frame_count = table.column("metadata")[0]["frame_count"].as_py()
    frames = table.column("frames")[0]
    if len(frames) != frame_count:
        msg = f"index artifact holds {len(frames)} frame(s) but its metadata states {frame_count}"
        raise InvalidIndexArtifactError(msg)


def _require_values(array: pa.Array, field: pa.Field, path: str) -> None:
    """Reject nulls in *array* and its children wherever *field* declares them non-nullable."""
    if array.null_count and not field.nullable:
        msg = f"index artifact column {path!r} contains nulls"
        raise InvalidIndexArtifactError(msg)
    if pa.types.is_struct(field.type):
        for index in range(field.type.num_fields):
            child = field.type.field(index)
            _require_values(array.field(index), child, f"{path}.{child.name}")
    elif pa.types.is_list(field.type) or pa.types.is_large_list(field.type):
        _require_values(array.values, field.type.value_field, f"{path}[]")
