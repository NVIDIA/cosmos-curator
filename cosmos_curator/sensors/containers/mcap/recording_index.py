# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collect conversion-time timelines and resolve locations from native MCAP indexes."""

import io
import struct
from collections.abc import Buffer, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO, Self, cast

import numpy as np
import pyarrow as pa
from mcap.data_stream import ReadDataStream
from mcap.opcode import Opcode
from mcap.reader import make_reader
from mcap.records import MessageIndex

from cosmos_curator.sensors.containers.mcap.container import _metadata
from cosmos_curator.sensors.containers.mcap.index import McapChunk, McapIndex, McapStreamIndex, _MessageLocations
from cosmos_curator.sensors.containers.mcap.writer import _BorrowedStream, _message_index
from cosmos_curator.sensors.contracts import TimeAxis, _timestamp_ns

_RECORD_HEADER_SIZE = struct.calcsize("<BQ")


class _IndexSink(io.BufferedIOBase):
    """Observe native message-index records while forwarding the writer's bytes unchanged."""

    def __init__(self, sink: BinaryIO, collector: "RecordingIndex") -> None:
        self._sink, self._collector = sink, collector
        self._position, self._remaining = 0, 8
        self._chunk: int | None = None
        self._header = bytearray()
        self._payload: bytearray | None = None
        self._record_offset = 8
        self._stopped = False
        self._closing = False

    def tell(self) -> int:
        return self._sink.tell()

    def writable(self) -> bool:
        return True

    def flush(self) -> None:
        super().flush()
        if not self._closing and callable(flush := getattr(self._sink, "flush", None)):
            flush()

    def close(self) -> None:
        # BufferedIOBase.close() invokes flush, but the caller owns the sink.
        self._closing = True
        super().close()

    def write(self, data: Buffer) -> int:  # noqa: C901 -- incremental record framing with bounded retained payloads.
        view = memoryview(data).cast("B")
        if self._sink.write(data) != len(view):
            msg = "MCAP sink returned a short write"
            raise OSError(msg)
        length = len(view)
        while view and not self._stopped:
            if self._remaining:
                size = min(len(view), self._remaining)
                if self._payload is not None:
                    self._payload.extend(view[:size])
                self._position += size
                self._remaining -= size
                view = view[size:]
                if self._remaining == 0 and self._payload is not None:
                    record = MessageIndex.read(ReadDataStream(io.BytesIO(self._payload)))
                    if self._chunk is None:
                        msg = "MCAP message index precedes its chunk"
                        raise ValueError(msg)
                    self._collector._native(record, self._chunk)  # noqa: SLF001 -- owned collector callback.
                    self._payload = None
            else:
                if not self._header:
                    self._record_offset = self._position
                size = min(len(view), _RECORD_HEADER_SIZE - len(self._header))
                self._header.extend(view[:size])
                self._position += size
                view = view[size:]
                if len(self._header) == _RECORD_HEADER_SIZE:
                    opcode, self._remaining = struct.unpack("<BQ", self._header)
                    self._header.clear()
                    if opcode == Opcode.CHUNK:
                        self._chunk = self._record_offset
                    elif opcode == Opcode.MESSAGE_INDEX:
                        self._payload = bytearray()
                    elif opcode == Opcode.FOOTER:
                        self._stopped = True
        return length


class RecordingIndex:
    """Spool message metadata to disk while a caller writes a chunked MCAP.

    No payloads are retained. Finalization reads native summaries/message indexes,
    never compressed chunks. Returned arrays borrow temporary files until close;
    serialize the artifact before leaving this scope. Arrow artifact assembly can
    allocate memory proportional to index size, independently of media size.
    """

    def __init__(self) -> None:
        """Create private temporary column files owned by this collector."""
        self._directory = TemporaryDirectory(prefix="mcap-index-")
        self._columns: dict[int, dict[str, BinaryIO]] = {}
        self._axes: dict[int, dict[str, str]] = {}
        self.counts: dict[int, int] = {}
        self._native_counts: dict[int, int] | None = None

    def sink(self, sink: BinaryIO) -> BinaryIO:
        """Observe a fresh writer's native indexes, avoiding later remote message-index reads.

        The caller retains sink ownership. Use before starting the MCAP writer.
        This observer buffers only the current message-index record; chunk data
        are forwarded without a copy. Finalization still verifies the summary.
        """
        if self._native_counts is not None:
            msg = "A collector can observe only one MCAP writer"
            raise ValueError(msg)
        self._native_counts = dict.fromkeys(self.counts, 0)
        return cast("BinaryIO", _IndexSink(sink, self))

    def _native(self, record: MessageIndex, chunk_offset: int) -> None:
        channel = record.channel_id
        assert self._native_counts is not None
        for _, position in sorted(record.records, key=lambda pair: pair[1]):
            self._columns[channel]["chunk"].write(struct.pack("<q", chunk_offset))
            self._columns[channel]["offset"].write(struct.pack("<q", position))
        self._native_counts[channel] += len(record.records)

    def register(self, channel_id: int, time_axes: Mapping[str, str]) -> None:
        """Declare complete channel-local timelines, including empty channels."""
        if channel_id in self._axes or not time_axes or set(time_axes) & {"length", "chunk", "offset"}:
            msg = "Index channels must be unique and declare at least one timeline"
            raise ValueError(msg)
        for field, clock in time_axes.items():
            TimeAxis(field, clock)
        self._axes[channel_id] = dict(time_axes)
        self.counts[channel_id] = 0
        if self._native_counts is not None:
            self._native_counts[channel_id] = 0
        self._columns[channel_id] = {
            field: (Path(self._directory.name) / f"{channel_id}-{position}").open("w+b")
            for position, field in enumerate(("length", "chunk", "offset", *time_axes))
        }

    def append(self, channel_id: int, payload_length: int, timestamps_ns: Mapping[str, int]) -> None:
        """Record exactly the message just written, preserving duplicates and order.

        If this method raises, discard the collector and abort the conversion.
        Do not retry ``append()`` or call ``finish()`` on that instance.
        """
        if payload_length < 0 or set(timestamps_ns) != set(self._axes[channel_id]):
            msg = "Message requires a payload length and every declared timeline"
            raise ValueError(msg)
        values = {"length": payload_length + 31, **timestamps_ns}
        for field, value in values.items():
            self._columns[channel_id][field].write(struct.pack("<q", _timestamp_ns(field, value)))
        self.counts[channel_id] += 1

    def finish(self, source: BinaryIO, *, content_contract: Mapping[str, Any]) -> McapIndex:  # noqa: C901 -- validate native chunk coverage before exposing physical locations.
        """Pair spooled columns with physical locations in a completed native-indexed MCAP."""
        source.seek(0)
        summary = make_reader(cast("BinaryIO", _BorrowedStream(source))).get_summary()
        if summary is None or summary.statistics is None or set(summary.channels) != set(self._axes):
            msg = "Completed MCAP must contain native indexes and the declared channels"
            raise ValueError(msg)
        size = source.seek(0, io.SEEK_END)
        positions = {}
        for channel_id, count in self.counts.items():
            if summary.statistics.channel_message_counts.get(channel_id, 0) != count:
                msg = "Native message count differs from the conversion-time index"
                raise ValueError(msg)
            if count and self._native_counts is None:
                path = Path(self._directory.name) / f"locations-{channel_id}"
                positions[channel_id] = np.memmap(path, mode="w+", dtype="<i8", shape=(2, count))
        cursors = dict.fromkeys(self.counts, 0) if self._native_counts is None else self._native_counts
        chunks = {}
        for chunk in sorted(summary.chunk_indexes, key=lambda item: item.chunk_start_offset):
            offset = chunk.chunk_start_offset
            chunks[offset] = McapChunk(offset, chunk.chunk_length, chunk.uncompressed_size, chunk.compression)
            for channel_id, index_offset in chunk.message_index_offsets.items() if self._native_counts is None else ():
                record = _message_index(source, index_offset, size, self.counts.get(channel_id, 0))
                if record.channel_id != channel_id or channel_id not in positions:
                    msg = "Unexpected native message-index channel"
                    raise ValueError(msg)
                start = cursors[channel_id]
                stop = start + len(record.records)
                if stop > self.counts[channel_id]:
                    msg = "Native message-index count exceeds collected messages"
                    raise ValueError(msg)
                # Native records can be ordered by timestamp. Physical offsets recover recording order.
                offsets = sorted(position for _, position in record.records)
                positions[channel_id][0, start:stop] = offset
                positions[channel_id][1, start:stop] = offsets
                cursors[channel_id] = stop
        if cursors != self.counts:
            msg = "Native message indexes do not cover every collected message"
            raise ValueError(msg)
        streams = {key: _metadata(channel, summary.schemas) for key, channel in summary.channels.items()}
        indexes = {}
        for channel_id, count in self.counts.items():
            columns = {}
            for field, stream in self._columns[channel_id].items():
                if field in {"chunk", "offset"} and self._native_counts is None:
                    continue
                stream.flush()
                columns[field] = np.memmap(stream.name, mode="r", dtype="<i8") if count else np.empty(0, dtype=np.int64)
                columns[field].flags.writeable = False
            native = (
                (columns["chunk"], columns["offset"])
                if self._native_counts is not None
                else positions.get(channel_id, np.empty((2, 0), dtype=np.int64))
            )
            indexes[channel_id] = McapStreamIndex(
                streams[channel_id],
                _MessageLocations(pa.array(native[0]), pa.array(native[1]), pa.array(columns["length"])),
                self._axes[channel_id],
                {field: columns[field] for field in self._axes[channel_id]},
            )
        return McapIndex(size, streams, indexes, summary.schemas, summary.channels, chunks, content_contract)

    def close(self) -> None:
        """Release spooled metadata after the caller has serialized its index."""
        for columns in self._columns.values():
            for stream in columns.values():
                stream.close()
        self._directory.cleanup()

    def __enter__(self) -> Self:
        """Enter the lifetime of the spooled columns."""
        return self

    def __exit__(self, *_args: object) -> None:
        """Release temporary files, including on failed conversion."""
        self.close()
