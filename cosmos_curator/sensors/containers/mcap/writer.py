# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write MCAP recordings and copy indexed observation intervals."""

import heapq
import io
from collections.abc import Generator, Iterator, Mapping
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, BinaryIO, cast

import numpy as np
import numpy.typing as npt
from mcap.data_stream import ReadDataStream
from mcap.opcode import Opcode
from mcap.reader import make_reader
from mcap.records import MessageIndex
from mcap.writer import CompressionType, Writer

from cosmos_curator.sensors.containers.mcap.container import IndexedMcapPacketProducer, McapContainer
from cosmos_curator.sensors.containers.mcap.index import McapChunk, McapIndex, McapMessageLocation, McapStreamIndex
from cosmos_curator.sensors.contracts import Packet, TimeAxis
from cosmos_curator.sensors.sampling.window import window_positions

if TYPE_CHECKING:
    from cosmos_curator.sensors.containers.mcap.recording_index import RecordingIndex

_RECORD_HEADER_BYTES = 9


_MESSAGE_INDEX_HEADER_BYTES = 6


_MESSAGE_INDEX_ENTRY_BYTES = 16


@dataclass
class _BorrowedStream:
    # MCAP wraps RawIOBase in owning buffers; retain the caller's stream ownership.
    stream: BinaryIO

    def write(self, data: bytes) -> int:
        view = memoryview(data)
        position = 0
        while position < len(data):
            written = self.stream.write(view[position:])
            if written is None or written <= 0:
                msg = "MCAP sink stopped accepting bytes"
                raise OSError(msg)
            position += written
        return position

    def tell(self) -> int:
        return self.stream.tell()

    def flush(self) -> None:
        if callable(flush := getattr(self.stream, "flush", None)):
            flush()

    def read(self, size: int = -1) -> bytes:
        return self.stream.read(size)

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        return self.stream.seek(offset, whence)

    def seekable(self) -> bool:
        return self.stream.seekable()


def _located_packets(
    producer: IndexedMcapPacketProducer, positions: npt.NDArray[np.int64]
) -> Generator[tuple[int, int, Packet]]:
    with closing(producer.read(positions)) as packets:
        for position, packet in zip(positions, packets, strict=True):
            location = producer.index.locations[int(position)]
            yield location.record_offset, location.message_offset or 0, packet


def _require_empty_sink(sink: BinaryIO) -> None:
    if not getattr(sink, "writable", lambda: True)() or sink.tell() != 0:
        msg = "MCAP sink must be writable and empty at offset zero"
        raise ValueError(msg)
    if getattr(sink, "seekable", lambda: False)():
        size = sink.seek(0, io.SEEK_END)
        sink.seek(0)
        if size:
            msg = "MCAP sink must be empty"
            raise ValueError(msg)


@contextmanager
def open_mcap_writer(
    sink: BinaryIO,
    *,
    recording_index: "RecordingIndex | None" = None,
    chunk_size: int = 1024 * 1024,
    compression: CompressionType = CompressionType.ZSTD,
    library: str = "cosmos_curator",
) -> Iterator[Writer]:
    """Start a chunked MCAP on an empty sink providing ``write`` and ``tell``.

    Use the returned MCAP writer to register channels and schemas and write serialized
    messages, attachments, and metadata. ``chunk_size`` is the target uncompressed chunk
    size in bytes. The caller provides the message times and sequences.

    With a ``RecordingIndex``, register each channel with the collector and append its
    timelines after each message write. After the context succeeds, finalize the collector
    with a readable, seekable view of the completed MCAP.

    Explicit writer flushes reach sinks that support flushing. The writer finishes on
    successful exit; do not call ``start()`` or ``finish()`` on the returned writer.
    The context owns those lifecycle calls. The caller owns the sink, final flushing,
    publication, and cleanup after any exception.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        msg = "MCAP chunk size must be a positive integer"
        raise ValueError(msg)
    _require_empty_sink(sink)
    destination = cast("BinaryIO", _BorrowedStream(sink))
    if recording_index is not None:
        destination = recording_index.sink(destination)
    writer = Writer(destination, chunk_size=chunk_size, compression=compression)
    writer.start(library=library)
    yield writer
    writer.finish()


def _window_selections(
    index: McapIndex, time_axes: Mapping[int, TimeAxis], start_ns: int, exclusive_end_ns: int
) -> dict[int, npt.NDArray[np.int64]]:
    if not time_axes or len({axis.clock for axis in time_axes.values()}) != 1:
        msg = "MCAP window requires channels on one declared clock"
        raise ValueError(msg)
    selections = {}
    for channel_id, axis in time_axes.items():
        if channel_id not in index.stream_indexes or channel_id not in index.channels:
            msg = f"MCAP channel {channel_id} needs a measurement index and native channel definition"
            raise ValueError(msg)
        schema_id = index.channels[channel_id].schema_id
        if schema_id and schema_id not in index.schemas:
            msg = f"MCAP channel {channel_id} has no schema definition"
            raise ValueError(msg)
        selections[channel_id] = window_positions(
            index.stream_indexes[channel_id].timestamps_ns(axis),
            start_ns,
            exclusive_end_ns,
        )

    return selections


def write_mcap_window(  # noqa: PLR0913 -- explicit source, output, index, and temporal selection.
    source: BinaryIO,
    sink: BinaryIO,
    *,
    index: McapIndex,
    time_axes: Mapping[int, TimeAxis],
    start_ns: int,
    exclusive_end_ns: int,
) -> dict[int, int]:
    """Copy a source window into an empty MCAP sink; return source-to-output channel IDs.

    Selected channels must be indexed on one declared clock. Preserve payloads, schema/channel
    definitions, message timestamps, sequences, and recording order. IDs are reassigned.
    Borrow both streams; the caller owns flushing, publication, and partial-output cleanup.
    """
    if source is sink:
        msg = "MCAP source and sink must be distinct streams"
        raise ValueError(msg)
    _require_empty_sink(sink)
    selections = _window_selections(index, time_axes, start_ns, exclusive_end_ns)

    with McapContainer(source, index=index) as container, ExitStack() as resources:
        writer = Writer(cast("BinaryIO", _BorrowedStream(sink)))
        writer.start()
        schemas = {0: 0}
        channels = {}
        streams = []
        for channel_id, positions in selections.items():
            channel = index.channels[channel_id]
            if channel.schema_id not in schemas:
                schema = index.schemas[channel.schema_id]
                schemas[schema.id] = writer.register_schema(schema.name, schema.encoding, schema.data)
            channels[channel_id] = writer.register_channel(
                channel.topic, channel.message_encoding, schemas[channel.schema_id], dict(channel.metadata)
            )
            producer = container.packets(channel_id=channel_id)
            assert isinstance(producer, IndexedMcapPacketProducer)
            streams.append(resources.enter_context(closing(_located_packets(producer, positions))))
        for _, _, packet in heapq.merge(*streams, key=lambda item: item[:2]):
            writer.add_message(
                channel_id=channels[packet.metadata.stream_id],
                log_time=packet.timestamps_ns["log_time_ns"],
                publish_time=packet.timestamps_ns["publish_time_ns"],
                sequence=packet.sequence,
                data=packet.data,
            )
        writer.finish()
    return channels


def _message_index(source: BinaryIO, offset: int, source_size: int, max_messages: int) -> MessageIndex:
    if not 0 <= offset <= source_size - _RECORD_HEADER_BYTES:
        msg = "MCAP message index offset is outside its source"
        raise ValueError(msg)
    source.seek(offset)
    header = ReadDataStream(source)
    opcode, length = header.read1(), header.read8()
    if opcode != Opcode.MESSAGE_INDEX or not _MESSAGE_INDEX_HEADER_BYTES <= length <= min(
        source_size - source.tell(), _MESSAGE_INDEX_HEADER_BYTES + max_messages * _MESSAGE_INDEX_ENTRY_BYTES
    ):
        msg = "MCAP message index has an invalid record type or length"
        raise ValueError(msg)
    payload = source.read(length)
    stream = ReadDataStream(io.BytesIO(payload))
    record = cast("MessageIndex", MessageIndex.read(stream))
    if stream.count != length:
        msg = "MCAP message index has an inconsistent length"
        raise ValueError(msg)
    return record


def slice_mcap_index(  # noqa: PLR0913 -- mirror the window write and its channel remapping.
    output: BinaryIO,
    *,
    index: McapIndex,
    channel_ids: Mapping[int, int],
    time_axes: Mapping[int, TimeAxis],
    start_ns: int,
    exclusive_end_ns: int,
) -> McapIndex:
    """Retarget source timelines to a matching write_mcap_window output's native message locations.

    Borrow a readable, seekable output. Preserve every selected channel's declared time axes and extraction
    contract without reading payloads. The write and index slice must use the same source and window.
    """
    selections = _window_selections(index, time_axes, start_ns, exclusive_end_ns)
    if set(channel_ids) != set(selections) or len(set(channel_ids.values())) != len(channel_ids):
        msg = "MCAP window channel mapping must cover the selected channels exactly once"
        raise ValueError(msg)
    output.seek(0)
    summary = make_reader(cast("BinaryIO", _BorrowedStream(output))).get_summary()
    if summary is None or summary.statistics is None or set(summary.channels) != set(channel_ids.values()):
        msg = "MCAP window requires native indexes and matching channel definitions"
        raise ValueError(msg)
    size = output.seek(0, io.SEEK_END)
    expected_counts = {channel_ids[source_id]: len(positions) for source_id, positions in selections.items()}
    locations: dict[int, list[tuple[int, int]]] = {channel_id: [] for channel_id in channel_ids.values()}
    chunks = {}
    for chunk in sorted(summary.chunk_indexes, key=lambda chunk: chunk.chunk_start_offset):
        offset = chunk.chunk_start_offset
        chunks[offset] = McapChunk(offset, chunk.chunk_length, chunk.uncompressed_size, chunk.compression)
        for channel_id, index_offset in chunk.message_index_offsets.items():
            record = _message_index(output, index_offset, size, expected_counts.get(channel_id, 0))
            if record.channel_id != channel_id or channel_id not in locations:
                msg = "MCAP native message index identifies an unexpected channel"
                raise ValueError(msg)
            locations[channel_id].extend((offset, position) for _, position in record.records)
    streams, indexes = {}, {}
    for source_id, positions in selections.items():
        channel_id = channel_ids[source_id]
        source = index.stream_indexes[source_id]
        native = sorted(locations[channel_id])
        if len(native) != len(positions) or summary.statistics.channel_message_counts.get(channel_id, 0) != len(native):
            msg = "MCAP window message count differs from its source index selection"
            raise ValueError(msg)
        streams[channel_id] = replace(source.metadata, stream_id=channel_id)
        indexes[channel_id] = McapStreamIndex(
            streams[channel_id],
            tuple(
                McapMessageLocation(offset, position, source.locations[int(selected)].record_length_bytes)
                for (offset, position), selected in zip(native, positions, strict=True)
            ),
            source.time_axes,
            {field: values[positions] for field, values in source.timelines.items()},
        )
    contract = index.content_contract
    if contract is not None:
        contract = {
            **contract,
            "streams": sorted(
                (
                    {**description, "channel_id": channel_ids[description["channel_id"]]}
                    for description in contract["streams"]
                    if description["channel_id"] in selections
                ),
                key=lambda description: description["channel_id"],
            ),
        }
    return McapIndex(size, streams, indexes, summary.schemas, summary.channels, chunks, contract)
