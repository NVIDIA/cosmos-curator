# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: SLF001 -- container, cursors, and packet producers share source ownership.
"""MCAP packet streams over borrowed seekable sources."""

import io
from collections.abc import Generator, Iterator, Mapping
from dataclasses import dataclass
from itertools import chain, islice
from threading import RLock
from types import MappingProxyType
from typing import BinaryIO, Self, cast

import numpy as np
import numpy.typing as npt
from mcap.data_stream import ReadDataStream
from mcap.exceptions import McapError
from mcap.opcode import Opcode
from mcap.reader import FOOTER_SIZE, make_reader
from mcap.records import Attachment, Channel, Chunk, DataEnd, Footer, McapRecord, Message, Schema, Statistics
from mcap.stream_reader import MAGIC_SIZE, CRCValidationError, StreamReader, get_chunk_data_stream, read_magic
from mcap.summary import Summary

from cosmos_curator.sensors.containers.mcap.index import (
    _RECORD_HEADER,
    McapChunk,
    McapIndex,
    McapMessageLocation,
    McapStreamIndex,
)
from cosmos_curator.sensors.contracts import Packet, StreamMetadata
from cosmos_curator.sensors.data._validation import require_1d

_MAX_RECORD_BYTES = 4 * 2**30  # Match the MCAP reader's record-size limit.
_MAX_ATTACHMENT_STRING_BYTES = 64 * 1024
_ATTACHMENT_MIN_BODY_BYTES = 36  # Two timestamps, two string lengths, a data length, and a CRC.
_ATTACHMENT_DATA_LENGTH_AND_CRC_BYTES = 8 + 4


_RECORD_PARSERS = {
    Opcode.CHANNEL: Channel.read,
    Opcode.SCHEMA: Schema.read,
    Opcode.CHUNK: Chunk.read,
    Opcode.DATA_END: DataEnd.read,
}


def _summary_at_end(source: BinaryIO, source_size: int) -> Summary | None:
    reader = make_reader(source)
    # SeekingReader expects a footer in a fixed location.
    footer_offset = source_size - FOOTER_SIZE - MAGIC_SIZE
    if footer_offset >= MAGIC_SIZE:
        source.seek(footer_offset)
        footer_header = _RECORD_HEADER.pack(Opcode.FOOTER, FOOTER_SIZE - _RECORD_HEADER.size)
        if source.read(_RECORD_HEADER.size) == footer_header:
            return reader.get_summary()
    return None


def _attachment_string(stream: ReadDataStream, record_length: int) -> str:
    available = record_length - stream.count - 4
    if available < 0:
        msg = "MCAP attachment is missing a string length"
        raise ValueError(msg)
    size = stream.read4()
    if size > min(available, _MAX_ATTACHMENT_STRING_BYTES):
        msg = "MCAP attachment string exceeds record bounds or metadata byte limit"
        raise ValueError(msg)
    value = stream.read(size)
    if len(value) != size:
        msg = "Truncated MCAP attachment string"
        raise EOFError(msg)
    return value.decode("utf-8")


def _unindexed_attachment_locations(source: BinaryIO, source_size: int, name: str) -> Iterator[tuple[int, int]]:
    """Find top-level attachment records without reading packet or chunk bodies."""
    name_bytes = name.encode("utf-8")
    if len(name_bytes) > _MAX_ATTACHMENT_STRING_BYTES:
        msg = "MCAP attachment name exceeds metadata byte limit"
        raise ValueError(msg)
    source.seek(MAGIC_SIZE)
    while source.tell() <= source_size - _RECORD_HEADER.size:
        offset = source.tell()
        header = source.read(_RECORD_HEADER.size)
        if len(header) != _RECORD_HEADER.size:
            msg = "Truncated MCAP record header"
            raise EOFError(msg)
        opcode, length = _RECORD_HEADER.unpack(header)
        end = source.tell() + length
        if end > source_size:
            msg = "MCAP record exceeds source bounds"
            raise ValueError(msg)
        if opcode == Opcode.DATA_END:
            return
        if opcode == Opcode.ATTACHMENT:
            if length < _ATTACHMENT_MIN_BODY_BYTES:
                msg = "Truncated MCAP attachment record"
                raise ValueError(msg)
            source.seek(2 * 8, io.SEEK_CUR)  # log_time and create_time
            stream = ReadDataStream(source)
            name_size = stream.read4()
            if name_size > end - source.tell():
                msg = "MCAP attachment name exceeds record bounds"
                raise ValueError(msg)
            if name_size == len(name_bytes) and stream.read(name_size) == name_bytes:
                yield offset, _RECORD_HEADER.size + length
        source.seek(end)
    msg = "MCAP data section is missing its end record"
    raise ValueError(msg)


def _read_attachment(source: BinaryIO, name: str, record_size: int, max_bytes: int) -> Attachment:
    header = source.read(_RECORD_HEADER.size)
    length = record_size - _RECORD_HEADER.size
    if length < _ATTACHMENT_MIN_BODY_BYTES or header != _RECORD_HEADER.pack(Opcode.ATTACHMENT, length):
        msg = "MCAP attachment record length or type disagrees with its location"
        raise ValueError(msg)
    # The SDK's Attachment.read skips the checksum and reads the declared data length directly.
    stream = ReadDataStream(source, calculate_crc=True)
    log_time, create_time = stream.read8(), stream.read8()
    attachment_name = _attachment_string(stream, length)
    media_type = _attachment_string(stream, length)
    if attachment_name != name or length - stream.count < _ATTACHMENT_DATA_LENGTH_AND_CRC_BYTES:
        msg = f"MCAP attachment {name!r} has inconsistent metadata"
        raise ValueError(msg)
    data_size = stream.read8()
    if data_size > max_bytes or data_size > length - stream.count - 4:
        msg = f"MCAP attachment {name!r} exceeds its byte limit or record bounds"
        raise ValueError(msg)
    data = stream.read(data_size)
    if len(data) != data_size:
        msg = "Truncated MCAP attachment data"
        raise EOFError(msg)
    actual_crc = stream.checksum()
    expected_crc = stream.read4()
    attachment = Attachment(create_time=create_time, log_time=log_time, name=name, media_type=media_type, data=data)
    if expected_crc and expected_crc != actual_crc:
        raise CRCValidationError(expected_crc, actual_crc, attachment)
    return attachment


def _record_at(source: BinaryIO, source_size: int) -> McapRecord | None:
    offset = source.tell()
    if not 0 <= offset <= source_size - _RECORD_HEADER.size:
        msg = f"record location {offset} is outside the source"
        raise ValueError(msg)
    header = source.read(_RECORD_HEADER.size)
    if len(header) != _RECORD_HEADER.size:
        msg = "truncated MCAP record header"
        raise EOFError(msg)
    opcode, length = _RECORD_HEADER.unpack(header)
    if length > min(_MAX_RECORD_BYTES, source_size - source.tell()):
        msg = f"MCAP record at {offset} exceeds source bounds or the record-size limit"
        raise ValueError(msg)
    end = source.tell() + length
    if opcode not in (Opcode.CHANNEL, Opcode.SCHEMA, Opcode.MESSAGE, Opcode.CHUNK, Opcode.DATA_END):
        source.seek(end)
        return None
    payload = source.read(length)
    if len(payload) != length:
        msg = "truncated MCAP record payload"
        raise EOFError(msg)
    stream = ReadDataStream(io.BytesIO(payload))
    record: McapRecord = Message.read(stream, length) if opcode == Opcode.MESSAGE else _RECORD_PARSERS[opcode](stream)
    # A Chunk may carry extension fields after its length-prefixed data.
    if opcode != Opcode.CHUNK and stream.count != length:
        msg = f"MCAP record at {offset} has inconsistent length"
        raise ValueError(msg)
    return record


def _chunk_source(chunk: Chunk) -> io.BytesIO:
    stream, size = get_chunk_data_stream(chunk, validate_crc=True)
    if size != chunk.uncompressed_size:
        msg = "MCAP chunk size disagrees with its decompressed data"
        raise ValueError(msg)
    return io.BytesIO(stream.read(size))


def _chunk_records(chunk: Chunk) -> Iterator[tuple[int, int, McapRecord]]:
    stream = ReadDataStream(_chunk_source(chunk))
    size = chunk.uncompressed_size
    while stream.count < size:
        offset = stream.count
        if size - offset < _RECORD_HEADER.size:
            msg = "truncated record header in MCAP chunk"
            raise EOFError(msg)
        opcode, length = stream.read1(), stream.read8()
        if length > size - stream.count:
            msg = "MCAP chunk record exceeds chunk bounds"
            raise ValueError(msg)
        end = stream.count + length
        if opcode == Opcode.MESSAGE:
            record = Message.read(stream, length)
        elif opcode == Opcode.SCHEMA:
            record = Schema.read(stream)
        elif opcode == Opcode.CHANNEL:
            record = Channel.read(stream)
        else:
            stream.read(length)
            continue
        if stream.count > end:
            msg = "MCAP chunk record has inconsistent length"
            raise ValueError(msg)
        if stream.count < end:
            stream.read(end - stream.count)
        yield offset, end - offset, record


def _data_records(source: BinaryIO) -> Iterator[McapRecord]:
    """Read records in physical order, including messages stored outside chunks."""
    records = StreamReader(source, validate_crcs=True, emit_chunks=True).records
    for record in records:
        if isinstance(record, (DataEnd, Footer)):
            break
        if isinstance(record, Chunk):
            for _, _, nested in _chunk_records(record):
                yield nested
        else:
            yield record
    else:
        msg = "MCAP file has no footer"
        raise EOFError(msg)

    # The footer gives the trailer's start even if the file is missing some closing bytes.
    # Some writers omit DataEnd; a complete footer and trailer still terminate the file.
    for trailer_record in chain((record,), records):
        if isinstance(trailer_record, Footer):
            trailer = source.read(MAGIC_SIZE)
            if len(trailer) != MAGIC_SIZE:
                msg = (
                    f"Truncated MCAP trailer: expected {MAGIC_SIZE} closing bytes after the footer, got {len(trailer)}"
                )
                raise EOFError(msg)
            read_magic(ReadDataStream(io.BytesIO(trailer)))
            return
    msg = "MCAP file has no footer after DataEnd"
    raise EOFError(msg)


def _packet(metadata: StreamMetadata, message: Message, identity: int | None = None) -> Packet:
    return Packet(
        data=message.data,
        metadata=metadata,
        timestamps_ns=MappingProxyType({"log_time_ns": message.log_time, "publish_time_ns": message.publish_time}),
        sequence=message.sequence,
        identity=identity,
    )


class _Cursor(io.BufferedIOBase):
    """An independent logical position over a container's shared source."""

    def __init__(self, container: "McapContainer") -> None:
        super().__init__()
        self._container = container
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._container._require_open()
        if self.closed:
            msg = "cursor is closed"
            raise ValueError(msg)
        with self._container._lock:
            if whence == io.SEEK_SET:
                position = offset
            elif whence == io.SEEK_CUR:
                position = self._position + offset
            elif whence == io.SEEK_END:
                position = self._container._source.seek(0, io.SEEK_END) + offset
            else:
                msg = f"unsupported seek origin: {whence}"
                raise ValueError(msg)
        if position < 0:
            msg = "negative seek position"
            raise ValueError(msg)
        self._position = position
        return position

    def read(self, size: int = -1) -> bytes:
        self._container._require_open()
        if self.closed:
            msg = "cursor is closed"
            raise ValueError(msg)
        with self._container._lock:
            source = self._container._source
            source.seek(self._position)
            data = source.read(size)
            if data and len(data) < size:
                # The MCAP SDK expects a filled read or EOF, even on a caller-owned stream.
                buffer = bytearray(data)
                while len(buffer) < size:
                    chunk = source.read(size - len(buffer))
                    if not chunk:
                        break
                    buffer.extend(chunk)
                data = bytes(buffer)
        self._position += len(data)
        return data


def _metadata(channel: Channel, schemas: Mapping[int, Schema]) -> StreamMetadata:
    schema = schemas.get(channel.schema_id)
    if channel.schema_id and schema is None:
        msg = f"channel {channel.id} references missing schema {channel.schema_id}"
        raise ValueError(msg)
    return StreamMetadata(
        stream_id=channel.id,
        name=channel.topic,
        encoding=channel.message_encoding,
        schema_name=schema.name if schema else "",
        schema_encoding=schema.encoding if schema else "",
        schema_data=schema.data if schema else b"",
    )


def _remember[RecordT: (Schema, Channel)](
    definitions: dict[int, RecordT], record: RecordT, expected: Mapping[int, RecordT] | None = None
) -> None:
    if definitions.get(record.id, record) != record or (
        expected is not None and expected.get(record.id, record) != record
    ):
        msg = f"{type(record).__name__} definition changed for ID {record.id}"
        raise ValueError(msg)
    definitions[record.id] = record


class McapContainer:
    """Discover MCAP streams and provide channel-bound packet producers.

    Discovery and scans tolerate omitted DataEnd records when the footer and closing magic are complete.
    Building an index still requires DataEnd. Writers emit DataEnd as required by the format.
    """

    def __init__(self, source: BinaryIO, *, index: McapIndex | None = None, topic: str | None = None) -> None:
        """Borrow a readable, seekable source and optionally expose only channels on a topic.

        With a supplied index or complete summary, expose every matching channel.
        When discovering definitions in the data section, stop at the first matching
        channel and reject a second channel on that topic during a sequential scan.
        """
        if not source.readable() or not source.seekable():
            msg = "MCAP source must be readable and seekable"
            raise ValueError(msg)
        self._source = source
        self._size = source.seek(0, io.SEEK_END)
        self._lock = RLock()
        self._closed = False
        self._index = index
        self._selected_topic = topic
        self._chunks: dict[int, McapChunk] = {}
        if index is not None:
            if index.source_size != self._size:
                msg = "MCAP index source size does not match the supplied source"
                raise ValueError(msg)
            self._channels = dict(index.channels)
            self._schemas = dict(index.schemas)
            streams = {key: stream for key, stream in index.streams.items() if topic is None or stream.name == topic}
        else:
            channels, schemas, self._statistics = self._discover_definitions(topic=topic)
            self._channels, self._schemas = dict(channels), dict(schemas)
            streams = {
                key: _metadata(channel, schemas)
                for key, channel in channels.items()
                if topic is None or channel.topic == topic
            }
        self._streams = MappingProxyType(streams)
        if topic is not None and not self._streams:
            msg = f"no MCAP channel found for topic {topic!r}"
            raise ValueError(msg)

    def _discover_definitions(
        self, *, channel_id: int | None = None, topic: str | None = None
    ) -> tuple[dict[int, Channel], dict[int, Schema], Statistics | None]:
        """Read channel and schema definitions from the summary or data section."""
        with cast("BinaryIO", _Cursor(self)) as cursor:
            summary = _summary_at_end(cursor, self._size)
            statistics = summary.statistics if summary else None
            if (
                summary is not None
                and summary.channels
                and (channel_id is None or channel_id in summary.channels)
                and all(
                    channel.schema_id == 0 or channel.schema_id in summary.schemas
                    for channel in summary.channels.values()
                )
            ):
                channels, schemas = summary.channels, summary.schemas
            else:
                cursor.seek(0)
                channels, schemas = {}, {}
                for record in _data_records(cursor):
                    if isinstance(record, Channel):
                        _remember(channels, record)
                        if record.id == channel_id or (topic is not None and record.topic == topic):
                            break
                    elif isinstance(record, Schema):
                        _remember(schemas, record)
        return channels, schemas, statistics

    @property
    def streams(self) -> Mapping[int, StreamMetadata]:
        """Discovered or selected channel metadata keyed by MCAP channel ID."""
        return self._streams

    def packets(self, *, channel_id: int) -> "McapPacketProducer":
        """Bind one channel without decoding or filtering by log time."""
        self._require_open()
        if channel_id not in self._streams:
            msg = f"unknown MCAP channel ID: {channel_id}"
            raise ValueError(msg)
        if self._index is not None and channel_id in self._index.stream_indexes:
            return IndexedMcapPacketProducer(self, self._streams[channel_id], self._index.stream_indexes[channel_id])
        return McapPacketProducer(self, self._streams[channel_id])

    @property
    def profile(self) -> str:
        """Return the file's declared profile without interpreting vendor conventions."""
        self._require_open()
        with cast("BinaryIO", _Cursor(self)) as cursor:
            return make_reader(cursor).get_header().profile

    def channel_metadata(self, channel_id: int) -> Mapping[str, str]:
        """Expose original channel metadata, limited to the selected topic when set."""
        return MappingProxyType(dict(self._channel_definition(channel_id).metadata))

    def channel_schema_id(self, channel_id: int) -> int:
        """Return the channel's MCAP schema ID. Zero denotes a schemaless channel."""
        return self._channel_definition(channel_id).schema_id

    def _channel_definition(self, channel_id: int) -> Channel:
        self._require_open()
        if self._selected_topic is not None and channel_id not in self._streams:
            msg = f"unknown MCAP channel ID: {channel_id}"
            raise ValueError(msg)
        with self._lock:
            if channel_id not in self._channels and channel_id in self._streams:
                channels, schemas, _ = self._discover_definitions(channel_id=channel_id)
                channel = channels[channel_id]
                if _metadata(channel, schemas) != self._streams[channel_id]:
                    msg = f"channel metadata changed for channel {channel_id}"
                    raise ValueError(msg)
                self._channels[channel_id] = channel
            return self._channels[channel_id]

    def attachment(self, name: str, *, max_bytes: int) -> Attachment:
        """Read one uniquely named attachment with a payload byte limit and checksum validation."""
        self._require_open()
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
            msg = "MCAP attachment byte limit must be a nonnegative integer"
            raise ValueError(msg)
        with cast("BinaryIO", _Cursor(self)) as cursor:
            summary = _summary_at_end(cursor, self._size)
            candidates: Iterator[tuple[int, int]]
            if summary is not None and summary.attachment_indexes:
                candidates = (
                    (entry.offset, entry.length) for entry in summary.attachment_indexes if entry.name == name
                )
            else:
                candidates = _unindexed_attachment_locations(cursor, self._size, name)
            locations = list(islice(candidates, 2))
            if len(locations) != 1:
                msg = f"Expected exactly one attachment named {name!r}"
                raise ValueError(msg)
            ((offset, size),) = locations
            if offset < MAGIC_SIZE or offset + size > self._size:
                msg = f"MCAP attachment {name!r} is outside source bounds"
                raise ValueError(msg)
            cursor.seek(offset)
            return _read_attachment(cursor, name, size, max_bytes)

    def scan(self, *, topic: str) -> Generator[Packet]:
        """Stream a topic in physical recording order, one chunk at a time, across all its channels."""
        self._require_open()
        if not any(stream.name == topic for stream in self._streams.values()):
            msg = f"no MCAP channel found for topic {topic!r}"
            raise ValueError(msg)
        with cast("BinaryIO", _Cursor(self)) as cursor:
            for schema, channel, message in self._scan_topic(cursor, topic):
                yield self._checked_packet(schema, channel, message)

    def _scan_topic(self, cursor: BinaryIO, topic: str) -> Iterator[tuple[Schema | None, Channel, Message]]:
        cursor.seek(0)
        schemas: dict[int, Schema] = {}
        channels: dict[int, Channel] = {}
        for record in _data_records(cursor):
            if isinstance(record, Schema):
                _remember(schemas, record, self._schemas)
            elif isinstance(record, Channel):
                if record.schema_id and record.schema_id not in schemas:
                    msg = f"no schema record found with id {record.schema_id}"
                    raise McapError(msg)
                if self._selected_topic is not None and record.topic == topic and record.id not in self._streams:
                    msg = f"additional MCAP channel {record.id} on selected topic {topic!r}"
                    raise ValueError(msg)
                _remember(channels, record, self._channels)
            elif isinstance(record, Message):
                channel = channels.get(record.channel_id)
                if channel is None:
                    msg = f"no channel record found with id {record.channel_id}"
                    raise McapError(msg)
                if channel.topic == topic:
                    yield schemas[channel.schema_id] if channel.schema_id else None, channel, record

    def _checked_packet(self, schema: Schema | None, channel: Channel, message: Message) -> Packet:
        self._require_open()
        metadata = _metadata(channel, {schema.id: schema} if schema else {})
        if metadata != self._streams[channel.id]:
            msg = f"channel metadata changed for channel {channel.id}"
            raise ValueError(msg)
        return _packet(metadata, message)

    def _located_packets(self) -> Iterator[tuple[McapMessageLocation, Packet]]:
        schemas, channels = self._schemas, self._channels
        with cast("BinaryIO", _Cursor(self)) as cursor:
            read_magic(ReadDataStream(cursor))
            while cursor.tell() < self._size:
                offset = cursor.tell()
                record = _record_at(cursor, self._size)
                if isinstance(record, DataEnd):
                    return
                length = cursor.tell() - offset
                records: Iterator[tuple[int | None, int, McapRecord | None]]
                if isinstance(record, Chunk):
                    self._chunks[offset] = McapChunk(offset, length, record.uncompressed_size, record.compression)
                    records = _chunk_records(record)
                else:
                    records = iter([(None, length, record)])
                for message_offset, record_length, nested in records:
                    if isinstance(nested, Schema):
                        _remember(schemas, nested)
                    elif isinstance(nested, Channel):
                        _remember(channels, nested)
                    elif isinstance(nested, Message):
                        metadata = _metadata(channels[nested.channel_id], schemas)
                        if metadata != self._streams[nested.channel_id]:
                            msg = f"channel metadata changed for channel {nested.channel_id}"
                            raise ValueError(msg)
                        yield McapMessageLocation(offset, message_offset, record_length), _packet(metadata, nested)
        msg = "MCAP data section has no DataEnd record"
        raise ValueError(msg)

    def _read_indexed_chunk(self, cursor: BinaryIO, offset: int) -> Chunk:
        cursor.seek(offset)
        chunk = _record_at(cursor, self._size)
        if not isinstance(chunk, Chunk):
            msg = "indexed MCAP location does not reference a chunk"
            raise ValueError(msg)  # noqa: TRY004 -- invalid file contents, not an invalid caller argument type.
        assert self._index is not None
        expected = self._index.chunks.get(offset)
        if expected is not None and expected != McapChunk(
            offset,
            cursor.tell() - offset,
            chunk.uncompressed_size,
            chunk.compression,
        ):
            msg = "indexed MCAP chunk metadata does not match the source"
            raise ValueError(msg)
        return chunk

    def _require_open(self) -> None:
        if self._closed:
            msg = "MCAP container is closed"
            raise ValueError(msg)

    def close(self) -> None:
        """Close container access while leaving the borrowed source open."""
        self._closed = True

    def __enter__(self) -> Self:
        """Enter while the container is open."""
        self._require_open()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close container access without closing the borrowed source."""
        self.close()


@dataclass(frozen=True)
class McapPacketProducer:
    """A channel's serialized messages in recording order."""

    _container: McapContainer
    metadata: StreamMetadata

    def scan(self) -> Generator[Packet]:
        """Yield this channel's packets in physical order, one chunk at a time."""
        with cast("BinaryIO", _Cursor(self._container)) as cursor:
            for schema, channel, message in self._container._scan_topic(cursor, self.metadata.name):
                if channel.id == self.metadata.stream_id:
                    yield self._container._checked_packet(schema, channel, message)


@dataclass(frozen=True)
class IndexedMcapPacketProducer(McapPacketProducer):
    """Read selected messages in recording order, retaining at most one decompressed chunk."""

    index: McapStreamIndex

    def read(self, positions: npt.NDArray[np.int64]) -> Generator[Packet]:
        """Fetch strictly increasing message positions from indexed file or chunk locations."""
        require_1d("positions", positions, np.int64)
        if np.any(positions < 0) or np.any(positions >= len(self.index.locations)):
            msg = "requested MCAP message position is outside the index"
            raise ValueError(msg)
        if np.any(positions[1:] <= positions[:-1]):
            msg = "MCAP message positions must be strictly increasing"
            raise ValueError(msg)
        chunk_offset = None
        chunk_source = None
        chunk_size = 0
        with cast("BinaryIO", _Cursor(self._container)) as cursor:
            try:
                for position in positions:
                    self._container._require_open()
                    location = self.index.locations[int(position)]
                    if location.message_offset is None:
                        cursor.seek(location.record_offset)
                        message = _record_at(cursor, self._container._size)
                        length = cursor.tell() - location.record_offset
                    else:
                        if chunk_offset != location.record_offset:
                            if chunk_source is not None:
                                chunk_source.close()
                            chunk = self._container._read_indexed_chunk(cursor, location.record_offset)
                            chunk_source = _chunk_source(chunk)
                            chunk_size = chunk.uncompressed_size
                            chunk_offset = location.record_offset
                        assert chunk_source is not None
                        chunk_source.seek(location.message_offset)
                        message = _record_at(chunk_source, chunk_size)
                        length = chunk_source.tell() - location.message_offset
                    if not isinstance(message, Message) or message.channel_id != self.metadata.stream_id:
                        msg = "indexed MCAP location does not reference the selected channel's message"
                        raise ValueError(msg)
                    if location.record_length_bytes and length != location.record_length_bytes:
                        msg = "indexed MCAP message length does not match the source"
                        raise ValueError(msg)
                    yield _packet(self.metadata, message, int(position))
            finally:
                if chunk_source is not None:
                    chunk_source.close()
