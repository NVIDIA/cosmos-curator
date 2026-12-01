# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persist MCAP measurement indexes with source and extraction contracts."""

import io
import json
from collections.abc import Buffer, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, BinaryIO, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
from mcap.records import Channel, Schema
from mcap.stream_reader import MAGIC_SIZE
from pyarrow import ipc

from cosmos_curator.sensors.containers.mcap.container import _metadata
from cosmos_curator.sensors.containers.mcap.index import (
    _MIN_MESSAGE_RECORD_BYTES,
    McapChunk,
    McapIndex,
    McapStreamIndex,
    _MessageLocations,
)

FORMAT_NAME = "cosmos-curator.mcap-index"


FORMAT_VERSION = 1


_FORMAT_KEY = b"mcap_index.format"


_VERSION_KEY = b"mcap_index.format_version"


_CONTRACT_KEY = b"mcap_index.content_contract"


def _required(name: str, dtype: pa.DataType) -> pa.Field:
    return pa.field(name, dtype, nullable=False)


def _many(dtype: pa.DataType) -> pa.LargeListType:
    return pa.large_list(_required("item", dtype))


SCHEMA_RECORD = pa.struct(
    [
        _required("schema_id", pa.uint16()),
        _required("name", pa.string()),
        _required("encoding", pa.string()),
        _required("data", pa.binary()),
    ]
)


CHANNEL = pa.struct(
    [
        _required("channel_id", pa.uint16()),
        _required("schema_id", pa.uint16()),
        _required("topic", pa.string()),
        _required("message_encoding", pa.string()),
        _required("metadata", pa.map_(pa.string(), _required("value", pa.string()))),
    ]
)


CHUNK = pa.struct(
    [
        _required("file_offset", pa.int64()),
        _required("record_length_bytes", pa.int64()),
        _required("uncompressed_size_bytes", pa.int64()),
        _required("compression", pa.string()),
    ]
)


MESSAGE = pa.struct(
    [
        pa.field("chunk_id", pa.int64()),
        pa.field("file_offset", pa.int64()),
        pa.field("message_offset_in_chunk", pa.int64()),
        _required("record_length_bytes", pa.int64()),
    ]
)


TIME_AXIS = pa.struct(
    [
        _required("field", pa.string()),
        _required("clock", pa.string()),
        _required("values", _many(pa.int64())),
    ]
)


STREAM = pa.struct(
    [
        _required("channel_id", pa.uint16()),
        _required("message_count", pa.int64()),
        _required("messages", _many(MESSAGE)),
        _required("time_axes", _many(TIME_AXIS)),
    ]
)


INDEX_ARTIFACT_SCHEMA = pa.schema(
    [
        _required("source_id", pa.string()),
        _required("source_size_bytes", pa.int64()),
        pa.field("source_revision", pa.string()),
        _required("schemas", _many(SCHEMA_RECORD)),
        _required("channels", _many(CHANNEL)),
        _required("chunks", _many(CHUNK)),
        _required("streams", _many(STREAM)),
    ]
)


class InvalidIndexArtifactError(ValueError):
    """The artifact is malformed, unsupported, or incompatible with the expected source/configuration."""


def _canonical(contract: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            dict(contract), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode()
    except (TypeError, ValueError) as exc:
        msg = f"MCAP index content contract must be a JSON object: {exc}"
        raise InvalidIndexArtifactError(msg) from exc


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            msg = f"duplicate JSON key in MCAP index content contract: {key}"
            raise InvalidIndexArtifactError(msg)
        result[key] = value
    return result


def _contract(metadata: Mapping[bytes, bytes]) -> dict[str, Any]:
    if metadata.get(_FORMAT_KEY) != FORMAT_NAME.encode() or metadata.get(_VERSION_KEY) != str(FORMAT_VERSION).encode():
        msg = "unsupported MCAP index artifact format or version"
        raise InvalidIndexArtifactError(msg)
    try:
        contract = json.loads(metadata.get(_CONTRACT_KEY, b""), object_pairs_hook=_json_object)
    except (ValueError, UnicodeError) as exc:
        msg = f"invalid MCAP index content contract JSON: {exc}"
        raise InvalidIndexArtifactError(msg) from exc
    if not isinstance(contract, dict) or _canonical(contract) != metadata[_CONTRACT_KEY]:
        msg = "MCAP index content contract must be a canonical JSON object"
        raise InvalidIndexArtifactError(msg)
    if type(contract.get("indexing_version")) is not int or contract["indexing_version"] <= 0:
        msg = "MCAP index content contract requires a positive indexing_version"
        raise InvalidIndexArtifactError(msg)
    if not isinstance(contract.get("streams"), list):
        msg = "MCAP index content contract requires a streams list"
        raise InvalidIndexArtifactError(msg)
    return contract


def _require_values(array: pa.Array, field: pa.Field) -> None:
    if not field.nullable and array.null_count:
        msg = f"MCAP index field {field.name!r} contains nulls"
        raise InvalidIndexArtifactError(msg)
    if pa.types.is_struct(field.type):
        for child in field.type:
            _require_values(array.field(child.name), child)
    elif pa.types.is_large_list(field.type):
        _require_values(array.values, field.type.value_field)
    elif pa.types.is_map(field.type):
        _require_values(array.keys, field.type.key_field)
        _require_values(array.items, field.type.item_field)


def _ordered_ids(records: pa.StructArray, field: str, *, minimum: int = 0) -> npt.NDArray[Any]:
    ids: npt.NDArray[Any] = records.field(field).to_numpy()
    if np.any(ids < minimum) or np.any(ids[1:] <= ids[:-1]):
        msg = f"MCAP index {field} values must be unique and increasing"
        raise InvalidIndexArtifactError(msg)
    return ids


def _ranges(offsets: npt.NDArray[Any], lengths: npt.NDArray[Any], limits: int | npt.NDArray[Any]) -> None:
    if np.any(offsets < 0) or np.any(lengths <= 0) or np.any(offsets > limits - lengths):
        msg = "MCAP index record range is outside source or chunk bounds"
        raise InvalidIndexArtifactError(msg)


def _no_overlap(offsets: npt.NDArray[Any], lengths: npt.NDArray[Any], groups: npt.NDArray[Any]) -> None:
    order = np.lexsort((offsets, groups))
    offsets, lengths, groups = offsets[order], lengths[order], groups[order]
    if np.any((groups[1:] == groups[:-1]) & (offsets[1:] < offsets[:-1] + lengths[:-1])):
        msg = "MCAP index record ranges overlap or repeat a physical address"
        raise InvalidIndexArtifactError(msg)


def _validate_table(table: pa.Table) -> None:
    if table.num_rows != 1 or not table.schema.remove_metadata().equals(INDEX_ARTIFACT_SCHEMA, check_metadata=True):
        msg = "MCAP index artifact requires exactly one row with INDEX_ARTIFACT_SCHEMA"
        raise InvalidIndexArtifactError(msg)
    table.validate(full=True)
    for field in INDEX_ARTIFACT_SCHEMA:
        for values in table[field.name].chunks:
            _require_values(values, field)
    contract = _contract(table.schema.metadata or {})
    row = {name: table[name][0] for name in INDEX_ARTIFACT_SCHEMA.names}
    size = row["source_size_bytes"].as_py()
    if not row["source_id"].as_py() or size < MAGIC_SIZE:
        msg = "MCAP index requires a source identity and possible MCAP source size"
        raise InvalidIndexArtifactError(msg)
    schemas, channels, chunks, streams = (row[name].values for name in ("schemas", "channels", "chunks", "streams"))
    _validate_channels(schemas, channels, streams)
    chunk_offsets = _ordered_ids(chunks, "file_offset", minimum=MAGIC_SIZE)
    chunk_lengths = chunks.field("record_length_bytes").to_numpy()
    chunk_sizes = chunks.field("uncompressed_size_bytes").to_numpy()
    _ranges(chunk_offsets, chunk_lengths, size)
    if np.any(chunk_sizes < 0):
        msg = "MCAP index uncompressed chunk sizes must be nonnegative"
        raise InvalidIndexArtifactError(msg)
    file_ranges = [(chunk_offsets, chunk_lengths)]
    chunk_ranges = []
    descriptions = contract["streams"]
    if len(descriptions) != len(streams):
        msg = "MCAP content contract channels do not match indexed streams"
        raise InvalidIndexArtifactError(msg)
    for stream, description in zip(streams, descriptions, strict=True):
        file_range, chunk_range = _validate_stream(stream, description, chunks, size)
        file_ranges.append(file_range)
        chunk_ranges.append(chunk_range)
    offsets, lengths = (np.concatenate([item[i] for item in file_ranges]) for i in (0, 1))
    _no_overlap(offsets, lengths, np.zeros(len(offsets), dtype=np.int64))
    if chunk_ranges:
        groups, offsets, lengths = (np.concatenate([item[i] for item in chunk_ranges]) for i in (0, 1, 2))
        _no_overlap(offsets, lengths, groups)


def _validate_channels(schemas: pa.StructArray, channels: pa.StructArray, streams: pa.StructArray) -> None:
    schema_ids = _ordered_ids(schemas, "schema_id", minimum=1)
    channel_ids = _ordered_ids(channels, "channel_id")
    stream_ids = _ordered_ids(streams, "channel_id")
    referenced_schemas = channels.field("schema_id").to_numpy()
    if not np.all(np.isin(referenced_schemas, np.append(schema_ids, 0))) or not np.all(
        np.isin(stream_ids, channel_ids)
    ):
        msg = "MCAP index contains an unknown schema or channel reference"
        raise InvalidIndexArtifactError(msg)
    for channel in channels:
        keys = channel["metadata"].values.field("key").to_pylist()
        if len(set(keys)) != len(keys):
            msg = "MCAP channel metadata keys must be unique"
            raise InvalidIndexArtifactError(msg)


def _validate_stream(
    stream: pa.StructScalar,
    description: object,
    chunks: pa.StructArray,
    source_size: int,
) -> tuple[tuple[npt.NDArray[Any], npt.NDArray[Any]], tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]]:
    chunk_offsets = chunks.field("file_offset").to_numpy()
    chunk_sizes = chunks.field("uncompressed_size_bytes").to_numpy()
    messages, axes = stream["messages"].values, stream["time_axes"].values
    count = stream["message_count"].as_py()
    if count != len(messages) or not len(axes):
        msg = "MCAP indexed stream requires matching message count and at least one time axis"
        raise InvalidIndexArtifactError(msg)
    declared_axes = []
    for axis in axes:
        field, clock = axis["field"].as_py(), axis["clock"].as_py()
        if not field or not clock or len(axis["values"].values) != count:
            msg = "MCAP index requires complete time axes with nonempty fields and clocks"
            raise InvalidIndexArtifactError(msg)
        declared_axes.append({"field": field, "clock": clock})
    fields = [axis["field"] for axis in declared_axes]
    if fields != sorted(set(fields)):
        msg = "MCAP index time axis fields must be unique and increasing"
        raise InvalidIndexArtifactError(msg)
    if (
        not isinstance(description, dict)
        or type(description.get("channel_id")) is not int
        or description["channel_id"] != stream["channel_id"].as_py()
        or not isinstance(description.get("configuration"), dict)
        or any(
            not isinstance(description.get(key), str) or not description[key]
            for key in ("extractor_id", "extractor_version")
        )
        or description.get("time_axes") != declared_axes
    ):
        msg = "MCAP extraction content contract does not match channel or time axes"
        raise InvalidIndexArtifactError(msg)
    ids = pc.fill_null(messages.field("chunk_id"), -1).to_numpy()
    offsets = pc.fill_null(messages.field("file_offset"), -1).to_numpy()
    relative = pc.fill_null(messages.field("message_offset_in_chunk"), -1).to_numpy()
    lengths = messages.field("record_length_bytes").to_numpy()
    chunked = messages.field("chunk_id").is_valid().to_numpy(zero_copy_only=False)
    file_present = messages.field("file_offset").is_valid().to_numpy(zero_copy_only=False)
    relative_present = messages.field("message_offset_in_chunk").is_valid().to_numpy(zero_copy_only=False)
    if (
        np.any(chunked == file_present)
        or np.any(chunked != relative_present)
        or np.any(ids[chunked] < 0)
        or np.any(ids[chunked] >= len(chunk_offsets))
        or np.any(lengths < _MIN_MESSAGE_RECORD_BYTES)
    ):
        msg = "MCAP index message location has invalid chunk reference or location fields"
        raise InvalidIndexArtifactError(msg)
    _ranges(offsets[~chunked], lengths[~chunked], source_size)
    _ranges(relative[chunked], lengths[chunked], chunk_sizes[ids[chunked]])
    physical = offsets.copy()
    physical[chunked] = chunk_offsets[ids[chunked]]
    relative = np.where(chunked, relative, 0)
    if np.any(physical < MAGIC_SIZE) or np.any(
        (physical[1:] < physical[:-1]) | ((physical[1:] == physical[:-1]) & (relative[1:] <= relative[:-1]))
    ):
        msg = "MCAP index message locations must be strictly increasing in source order"
        raise InvalidIndexArtifactError(msg)
    return (offsets[~chunked], lengths[~chunked]), (ids[chunked], relative[chunked], lengths[chunked])


def _lists(arrays: Sequence[pa.Array], dtype: pa.DataType) -> pa.LargeListArray:
    offsets = np.cumsum([0, *(len(array) for array in arrays)], dtype=np.int64)
    values = arrays[0] if len(arrays) == 1 else pa.concat_arrays(arrays) if arrays else pa.array([], type=dtype)
    return pa.LargeListArray.from_arrays(pa.array(offsets), values, type=_many(dtype))


@dataclass(frozen=True)
class McapIndexArtifact:
    """Validated Arrow columns for one source and extraction contract."""

    table: pa.Table

    def __post_init__(self) -> None:
        """Validate structure and references without opening the MCAP source."""
        _validate_table(self.table)

    @property
    def source_id(self) -> str:
        """Caller-supplied source identity, never interpreted as a path."""
        return cast("str", self.table["source_id"][0].as_py())

    @property
    def source_size_bytes(self) -> int:
        """Source size at index construction."""
        return cast("int", self.table["source_size_bytes"][0].as_py())

    @property
    def source_revision(self) -> str | None:
        """Optional caller-supplied source revision or fingerprint."""
        return cast("str | None", self.table["source_revision"][0].as_py())

    @property
    def content_contract(self) -> dict[str, Any]:
        """Resolved timestamp extraction configuration and declared clocks."""
        return _contract(self.table.schema.metadata or {})

    def validate_compatibility(
        self,
        *,
        source_id: str,
        source_size_bytes: int,
        content_contract: Mapping[str, Any],
        source_revision: str | None = None,
    ) -> None:
        """Require matching source identity, size, revision, and extraction semantics."""
        if (
            source_id != self.source_id
            or type(source_size_bytes) is not int
            or source_size_bytes != self.source_size_bytes
            or source_revision != self.source_revision
            or _canonical(content_contract) != self.table.schema.metadata[_CONTRACT_KEY]
        ):
            msg = "MCAP index source or content contract does not match the expected recording/configuration"
            raise InvalidIndexArtifactError(msg)

    @classmethod
    def from_index(cls, index: McapIndex, *, source_id: str, source_revision: str | None = None) -> "McapIndexArtifact":
        """Capture an index built with an explicit content contract, without reading its source."""
        if index.content_contract is None:
            msg = "persistent MCAP indexes require content_contract at index construction"
            raise InvalidIndexArtifactError(msg)
        if set(index.channels) != set(index.streams) or any(
            channel.id != key or _metadata(channel, index.schemas) != index.streams[key]
            for key, channel in index.channels.items()
        ):
            msg = "persistent MCAP index channel definitions disagree with stream metadata"
            raise InvalidIndexArtifactError(msg)
        chunks = sorted(index.chunks.values(), key=lambda chunk: chunk.file_offset)
        chunk_ids = {chunk.file_offset: position for position, chunk in enumerate(chunks)}
        message_arrays, axis_arrays = [], []
        stream_ids = sorted(index.stream_indexes)
        for channel_id in stream_ids:
            stream = index.stream_indexes[channel_id]
            if isinstance(stream.locations, _MessageLocations):
                offsets = stream.locations.record_offsets
                chunked = stream.locations.message_offsets.is_valid()
                positions = pc.index_in(offsets, value_set=pa.array(list(chunk_ids), type=pa.int64()))
                columns = [
                    pc.if_else(chunked, pc.cast(positions, pa.int64()), None),
                    pc.if_else(chunked, None, offsets),
                    stream.locations.message_offsets,
                    stream.locations.record_lengths,
                ]
                messages = pa.StructArray.from_arrays(columns, fields=list(MESSAGE))
            else:
                columns = [
                    pa.array(
                        [
                            chunk_ids.get(location.record_offset) if location.message_offset is not None else None
                            for location in stream.locations
                        ],
                        type=pa.int64(),
                    ),
                    pa.array(
                        [
                            location.record_offset if location.message_offset is None else None
                            for location in stream.locations
                        ],
                        type=pa.int64(),
                    ),
                    pa.array([location.message_offset for location in stream.locations], type=pa.int64()),
                    pa.array([location.record_length_bytes for location in stream.locations], type=pa.int64()),
                ]
                messages = pa.StructArray.from_arrays(columns, fields=list(MESSAGE))
            fields = sorted(stream.time_axes)
            axes = pa.StructArray.from_arrays(
                [
                    pa.array(fields, type=pa.string()),
                    pa.array([stream.time_axes[field] for field in fields], type=pa.string()),
                    _lists([pa.array(stream.timelines[field]) for field in fields], pa.int64()),
                ],
                fields=list(TIME_AXIS),
            )
            message_arrays.append(messages)
            axis_arrays.append(axes)
        streams = pa.StructArray.from_arrays(
            [
                pa.array(stream_ids, type=pa.uint16()),
                pa.array([len(values) for values in message_arrays], type=pa.int64()),
                _lists(message_arrays, MESSAGE),
                _lists(axis_arrays, TIME_AXIS),
            ],
            fields=list(STREAM),
        )
        rows = {
            "source_id": source_id,
            "source_size_bytes": index.source_size,
            "source_revision": source_revision,
            "schemas": [
                {"schema_id": key, "name": value.name, "encoding": value.encoding, "data": value.data}
                for key, value in sorted(index.schemas.items())
            ],
            "channels": [
                {
                    "channel_id": key,
                    "schema_id": value.schema_id,
                    "topic": value.topic,
                    "message_encoding": value.message_encoding,
                    "metadata": value.metadata,
                }
                for key, value in sorted(index.channels.items())
            ],
            "chunks": [asdict(chunk) for chunk in chunks],
        }
        schema = INDEX_ARTIFACT_SCHEMA.with_metadata(
            {
                _FORMAT_KEY: FORMAT_NAME.encode(),
                _VERSION_KEY: str(FORMAT_VERSION).encode(),
                _CONTRACT_KEY: _canonical(index.content_contract),
            }
        )
        table = pa.Table.from_arrays(
            [
                _lists([streams], STREAM) if field.name == "streams" else pa.array([rows[field.name]], type=field.type)
                for field in schema
            ],
            schema=schema,
        )
        return cls(table)

    def mcap_index(self) -> McapIndex:
        """Create a column-backed index without reading MCAP payloads or copying timelines."""
        schemas = {
            item["schema_id"]: Schema(item["schema_id"], item["data"], item["encoding"], item["name"])
            for item in self.table["schemas"][0].as_py()
        }
        channels = {
            item["channel_id"]: Channel(
                item["channel_id"], item["topic"], item["message_encoding"], dict(item["metadata"]), item["schema_id"]
            )
            for item in self.table["channels"][0].as_py()
        }
        chunk_values = self.table["chunks"][0].values
        chunks = {item["file_offset"]: McapChunk(**item) for item in chunk_values.to_pylist()}
        metadata = {key: _metadata(channel, schemas) for key, channel in channels.items()}
        indexes = {}
        for stream in self.table["streams"][0].values:
            channel_id = stream["channel_id"].as_py()
            messages = stream["messages"].values
            offsets = pc.coalesce(
                messages.field("file_offset"), pc.take(chunk_values.field("file_offset"), messages.field("chunk_id"))
            )
            axes = stream["time_axes"].values
            indexes[channel_id] = McapStreamIndex(
                metadata[channel_id],
                _MessageLocations(
                    offsets, messages.field("message_offset_in_chunk"), messages.field("record_length_bytes")
                ),
                {axis["field"].as_py(): axis["clock"].as_py() for axis in axes},
                {axis["field"].as_py(): axis["values"].values.to_numpy(zero_copy_only=True) for axis in axes},
            )
        return McapIndex(self.source_size_bytes, metadata, indexes, schemas, channels, chunks, self.content_contract)


class _ArrowSink(io.BufferedIOBase):
    """Adapt a borrowed write/tell stream to Arrow's Python file interface."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream

    def writable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._stream.tell()

    def write(self, data: Buffer) -> int:
        view = memoryview(data).cast("B")
        written = 0
        while written < len(view):
            size = self._stream.write(view[written:])
            if size is None or size <= 0:
                msg = "Arrow sink stopped accepting bytes"
                raise OSError(msg)
            written += size
        return written


def write_index_artifact(artifact: McapIndexArtifact, sink: BinaryIO) -> None:
    """Write a complete Arrow IPC artifact, leaving the borrowed sink open."""
    _validate_table(artifact.table)
    with ipc.new_file(_ArrowSink(sink), artifact.table.schema) as writer:
        writer.write_table(artifact.table)


def read_index_artifact(source: bytes | BinaryIO) -> McapIndexArtifact:
    """Read and validate an artifact without opening its MCAP source; leave the input open."""
    data = source if isinstance(source, bytes) else source.read()
    try:
        with ipc.open_file(pa.BufferReader(data)) as reader:
            return McapIndexArtifact(reader.read_all())
    except pa.ArrowException as exc:
        msg = f"MCAP index artifact is not a valid Arrow IPC file: {exc}"
        raise InvalidIndexArtifactError(msg) from exc
