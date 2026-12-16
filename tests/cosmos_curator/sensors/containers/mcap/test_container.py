# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selective MCAP channel discovery and packet scans."""

import io
from contextlib import closing
from dataclasses import replace

import pytest
from mcap.data_stream import RecordBuilder
from mcap.exceptions import EndOfFile, InvalidMagic, McapError
from mcap.opcode import Opcode
from mcap.records import Attachment, Channel, Chunk, Footer, Header, Message
from mcap.stream_reader import CRCValidationError
from mcap.writer import MCAP0_MAGIC, CompressionType, IndexType, Writer

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.index import _RECORD_HEADER
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index


class _CountingSource(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size: int = -1, /) -> bytes:
        data = super().read(size)
        self.bytes_read += len(data)
        return data


def _summaryless_writer(sink: io.BytesIO) -> Writer:
    writer = Writer(
        sink,
        use_chunking=False,
        repeat_channels=False,
        repeat_schemas=False,
        use_statistics=False,
        use_summary_offsets=False,
    )
    writer.start()
    return writer


@pytest.fixture
def footer_terminated_mcap() -> bytes:
    """Build a file terminating messages with Footer directly, omitting DataEnd."""
    builder = RecordBuilder()
    Header("", "test").write(builder)
    Channel(id=1, topic="/selected", message_encoding="custom", metadata={}, schema_id=0).write(builder)
    for sequence, payload in enumerate((b"first", b"second")):
        Message(
            channel_id=1, sequence=sequence, log_time=10 + sequence, publish_time=20 + sequence, data=payload
        ).write(builder)
    Footer(0, 0, 0).write(builder)
    return MCAP0_MAGIC + builder.end() + MCAP0_MAGIC


@pytest.mark.parametrize("channel_bound", [False, True])
@pytest.mark.parametrize("selected_topic", [None, "/selected"])
def test_reads_without_data_end(
    footer_terminated_mcap: bytes, *, channel_bound: bool, selected_topic: str | None
) -> None:
    """Discovery and both scan APIs preserve messages when DataEnd is omitted."""
    with io.BytesIO(footer_terminated_mcap) as source, McapContainer(source, topic=selected_topic) as container:
        packets = list(container.packets(channel_id=1).scan() if channel_bound else container.scan(topic="/selected"))
    assert [
        (p.sequence, p.data, p.timestamps_ns["log_time_ns"], p.timestamps_ns["publish_time_ns"]) for p in packets
    ] == [
        (0, b"first", 10, 20),
        (1, b"second", 11, 21),
    ]


def test_without_data_end_rejects_missing_footer(footer_terminated_mcap: bytes) -> None:
    """EOF after messages does not establish that the file is complete."""
    footer = RecordBuilder()
    Footer(0, 0, 0).write(footer)
    data = footer_terminated_mcap[: -(len(footer.end()) + len(MCAP0_MAGIC))]
    with (
        io.BytesIO(data) as source,
        McapContainer(source, topic="/selected") as container,
        pytest.raises(EndOfFile),
    ):
        list(container.scan(topic="/selected"))


def test_unindexed_attachment_lookup_skips_unrelated_names() -> None:
    """A large, valid attachment name must not affect lookup of another attachment."""
    sink = io.BytesIO()
    writer = Writer(sink, index_types=IndexType.NONE)
    writer.start()
    channel = writer.register_channel("/example", "custom", 0)
    writer.add_message(channel, 0, b"message", 0)
    writer.add_attachment(0, 0, "é" * (32 * 1024 + 1), "application/octet-stream", b"unrelated")
    writer.add_attachment(0, 0, "cafè.pb", "application/octet-stream", b"other")
    writer.add_attachment(0, 0, "café.pb", "application/octet-stream", b"wanted")
    writer.finish()

    source = _CountingSource(sink.getvalue())
    with McapContainer(source) as container:
        source.bytes_read = 0
        assert container.attachment("café.pb", max_bytes=6).data == b"wanted"
        assert source.bytes_read < 64 * 1024


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "unindexed"])
def test_reads_attachment_with_trailing_fields(*, indexed: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """An attachment CRC precedes any extension fields in the record."""
    write_attachment = Attachment.write
    extension = b"future field"

    def write_extended_attachment(attachment: Attachment, stream: RecordBuilder) -> None:
        record = RecordBuilder()
        write_attachment(attachment, record)
        encoded = record.end()
        opcode, length = _RECORD_HEADER.unpack_from(encoded)
        stream.write(_RECORD_HEADER.pack(opcode, length + len(extension)))
        stream.write(encoded[_RECORD_HEADER.size :])
        stream.write(extension)

    monkeypatch.setattr(Attachment, "write", write_extended_attachment)
    with io.BytesIO() as sink:
        writer = Writer(sink, index_types=IndexType.ALL if indexed else IndexType.NONE)
        writer.start()
        channel = writer.register_channel("/example", "custom", 0)
        writer.add_message(channel, 0, b"message", 0)
        payload = b"attachment"
        writer.add_attachment(0, 0, "calibration.pb", "application/octet-stream", payload)
        writer.finish()

        with McapContainer(sink) as container:
            assert container.attachment("calibration.pb", max_bytes=len(payload)).data == payload


def test_select_topic_stops_discovery_before_reading_unrelated_messages() -> None:
    """Stop after the selected channel definition when the file has no summary."""
    sink = io.BytesIO()
    writer = _summaryless_writer(sink)
    unrelated = writer.register_channel("/unrelated", "custom", 0)
    selected = writer.register_channel("/selected", "custom", 0)
    writer.add_message(unrelated, 1, bytes(2**20), 2)
    writer.add_message(selected, 3, b"wanted", 4, sequence=5)
    writer.finish()

    with _CountingSource(sink.getvalue()) as source:
        with McapContainer(source, topic="/selected") as container:
            assert list(container.streams) == [selected]
            assert source.bytes_read < 16_384
            (packet,) = container.packets(channel_id=selected).scan()
            assert packet.data == b"wanted"
            assert packet.metadata.stream_id == selected
            assert packet.sequence == 5
            assert packet.timestamps_ns == {"log_time_ns": 3, "publish_time_ns": 4}
        assert not source.closed


@pytest.mark.parametrize(
    ("has_summary", "unrelated_first"),
    [
        pytest.param(True, False, id="summary"),
        pytest.param(False, True, id="unrelated-before-selected"),
        pytest.param(False, False, id="unrelated-after-selected"),
    ],
)
def test_select_topic_rejects_unrelated_channel_metadata(*, has_summary: bool, unrelated_first: bool) -> None:
    """Reject out-of-selection IDs regardless of when the reader encounters their definitions."""
    with io.BytesIO() as sink:
        writer = Writer(
            sink,
            use_chunking=False,
            repeat_channels=has_summary,
            repeat_schemas=has_summary,
            use_statistics=has_summary,
            use_summary_offsets=has_summary,
        )
        writer.start()
        topics = ("/unrelated", "/selected") if unrelated_first else ("/selected", "/unrelated")
        channels = {topic: writer.register_channel(topic, "custom", 0, metadata={"sensor": topic}) for topic in topics}
        selected, unrelated = channels["/selected"], channels["/unrelated"]
        writer.add_message(selected, 1, b"wanted", 1)
        writer.finish()

        with McapContainer(sink, topic="/selected") as container:
            assert list(container.streams) == [selected]
            assert container.channel_metadata(selected) == {"sensor": "/selected"}
            with pytest.raises(ValueError, match=f"unknown MCAP channel ID: {unrelated}"):
                container.channel_metadata(unrelated)


@pytest.mark.parametrize("channel_bound", [False, True])
def test_select_topic_rejects_later_channel_definition(*, channel_bound: bool) -> None:
    """Reject ambiguity even if the second channel has no recorded messages."""
    sink = io.BytesIO()
    writer = _summaryless_writer(sink)
    selected = writer.register_channel("/selected", "custom", 0)
    writer.add_message(selected, 1, b"wanted", 1)
    duplicate = writer.register_channel("/selected", "custom", 0)
    writer.finish()

    with io.BytesIO(sink.getvalue()) as source, McapContainer(source, topic="/selected") as container:
        assert list(container.streams) == [selected]
        packets = container.packets(channel_id=selected).scan() if channel_bound else container.scan(topic="/selected")
        with closing(packets):
            assert next(packets).data == b"wanted"
            with pytest.raises(ValueError, match=f"additional MCAP channel {duplicate} on selected topic"):
                next(packets)


@pytest.mark.parametrize("channel_bound", [False, True])
def test_select_topic_reports_missing_channel_definition(*, channel_bound: bool) -> None:
    """Report a malformed channel reference after early topic discovery."""
    sink = io.BytesIO()
    writer = _summaryless_writer(sink)
    selected = writer.register_channel("/selected", "custom", 0)
    writer.add_message(selected, 1, b"wanted", 1)
    missing_channel_id = 200
    writer.add_message(missing_channel_id, 2, b"missing", 2)
    writer.finish()

    with io.BytesIO(sink.getvalue()) as source, McapContainer(source, topic="/selected") as container:
        packets = container.packets(channel_id=selected).scan() if channel_bound else container.scan(topic="/selected")
        with closing(packets):
            assert next(packets).data == b"wanted"
            with pytest.raises(McapError, match=f"no channel record found with id {missing_channel_id}"):
                next(packets)


@pytest.mark.parametrize("use_index", [False, True])
def test_select_topic_preserves_known_matching_channels(*, use_index: bool) -> None:
    """Full channel definitions can distinguish streams that share a topic."""
    with io.BytesIO() as sink:
        writer = Writer(sink, use_chunking=False)
        writer.start()
        first = writer.register_channel("/selected", "custom", 0)
        writer.register_channel("/unrelated", "custom", 0)
        second = writer.register_channel("/selected", "custom", 0)
        writer.add_message(first, 1, b"first", 1)
        writer.add_message(second, 2, b"second", 2)
        writer.finish()
        index = build_mcap_index(sink, decoders={}) if use_index else None

        with McapContainer(sink, index=index, topic="/selected") as container:
            assert list(container.streams) == [first, second]
            assert [packet.data for packet in container.scan(topic="/selected")] == [b"first", b"second"]
        with pytest.raises(ValueError, match="no MCAP channel found for topic"):
            McapContainer(sink, index=index, topic="/absent")


@pytest.mark.parametrize("channel_bound", [False, True])
def test_select_topic_reports_missing_schema_definition(*, channel_bound: bool) -> None:
    """Report a missing schema on an unrelated channel even when it has no messages."""
    with io.BytesIO() as source:
        writer = _summaryless_writer(source)
        selected = writer.register_channel("/selected", "custom", 0)
        writer.add_message(selected, 1, b"wanted", 1)
        writer.register_channel("/unrelated", "custom", 77)
        writer.finish()

        with McapContainer(source, topic="/selected") as container:
            packets = (
                container.packets(channel_id=selected).scan() if channel_bound else container.scan(topic="/selected")
            )
            with closing(packets):
                assert next(packets).data == b"wanted"
                with pytest.raises(McapError, match="no schema record found with id 77"):
                    next(packets)


@pytest.mark.parametrize("index_types", [IndexType.ALL, IndexType.CHUNK, IndexType.NONE])
def test_channel_scan_preserves_physical_order(index_types: IndexType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read standalone and chunked messages on the selected channel in file order."""
    sink = io.BytesIO()
    writer = Writer(
        sink, chunk_size=1, compression=CompressionType.NONE, index_types=index_types, enable_data_crcs=True
    )
    writer.start()
    selected = writer.register_channel("/shared", "custom", 0)
    unrelated = writer.register_channel("/shared", "custom", 0)
    writer.add_message(selected, 10, b"first", 11, sequence=3)
    # The first message sealed its chunk. Write a standalone message before starting another chunk.
    with monkeypatch.context() as patch:
        patch.setattr(writer, "_Writer__chunk_builder", None)
        writer.add_message(selected, 5, b"standalone", 6, sequence=4)
    writer.add_message(unrelated, 3, b"unrelated channel", 4)
    writer.add_message(selected, 1, b"last", 2, sequence=5)
    writer.finish()

    with McapContainer(sink) as container:
        packets = list(container.packets(channel_id=selected).scan())
        assert [packet.data for packet in packets] == [b"first", b"standalone", b"last"]
        assert [packet.metadata.stream_id for packet in packets] == [selected] * 3
        assert [packet.sequence for packet in packets] == [3, 4, 5]
        assert [packet.timestamps_ns for packet in packets] == [
            {"log_time_ns": 10, "publish_time_ns": 11},
            {"log_time_ns": 5, "publish_time_ns": 6},
            {"log_time_ns": 1, "publish_time_ns": 2},
        ]
        assert [packet.data for packet in container.scan(topic="/shared")] == [
            b"first",
            b"standalone",
            b"unrelated channel",
            b"last",
        ]


@pytest.mark.parametrize("channel_bound", [False, True])
def test_scan_rejects_conflicting_channel_definition(*, channel_bound: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a chunk channel definition that disagrees with its summary copy."""
    write_channel = Channel.write

    def write_conflicting_channel(channel: Channel, stream: RecordBuilder) -> None:
        write_channel(replace(channel, message_encoding="conflicting"), stream)

    with io.BytesIO() as source:
        writer = Writer(source)
        writer.start()
        selected = writer.register_channel("/selected", "custom", 0)
        writer.add_message(selected, 1, b"wanted", 1)
        with monkeypatch.context() as patch:
            patch.setattr(Channel, "write", write_conflicting_channel)
            writer.finish()

        with McapContainer(source) as container:
            packets = (
                container.packets(channel_id=selected).scan() if channel_bound else container.scan(topic="/selected")
            )
            with closing(packets), pytest.raises(ValueError, match=f"Channel definition changed for ID {selected}"):
                next(packets)


def test_channel_scan_accepts_chunk_and_channel_extension_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept trailing fields on a Chunk and on a Channel within it."""
    write_chunk = Chunk.write
    write_channel = Channel.write

    def write_extended_chunk(chunk: Chunk, stream: RecordBuilder) -> None:
        original = RecordBuilder()
        write_chunk(chunk, original)
        stream.start_record(Opcode.CHUNK)
        stream.write(original.end()[_RECORD_HEADER.size :])
        stream.write(b"extension")
        stream.finish_record()

    def write_extended_channel(channel: Channel, stream: RecordBuilder) -> None:
        original = RecordBuilder()
        write_channel(channel, original)
        stream.start_record(Opcode.CHANNEL)
        stream.write(original.end()[_RECORD_HEADER.size :])
        stream.write(b"extension")
        stream.finish_record()

    monkeypatch.setattr(Chunk, "write", write_extended_chunk)
    monkeypatch.setattr(Channel, "write", write_extended_channel)
    with io.BytesIO() as source:
        writer = Writer(source, compression=CompressionType.NONE)
        writer.start()
        selected = writer.register_channel("/selected", "custom", 0)
        writer.add_message(selected, 1, b"wanted", 2, sequence=3)
        writer.finish()

        with McapContainer(source, topic="/selected") as container:
            (packet,) = container.packets(channel_id=selected).scan()
            assert packet.data == b"wanted"
            assert packet.sequence == 3
            assert packet.timestamps_ns == {"log_time_ns": 1, "publish_time_ns": 2}


@pytest.mark.parametrize("index_types", [IndexType.ALL, IndexType.NONE])
def test_channel_scan_validates_selected_chunk_crc(index_types: IndexType) -> None:
    """Check decompressed chunk data with or without a native chunk index."""
    sink = io.BytesIO()
    writer = Writer(sink, compression=CompressionType.NONE, index_types=index_types)
    writer.start()
    selected = writer.register_channel("/selected", "custom", 0)
    writer.add_message(selected, 1, b"valid payload", 1)
    writer.finish()
    corrupted = sink.getvalue().replace(b"valid payload", b"wrong payload")

    with (
        io.BytesIO(corrupted) as source,
        McapContainer(source) as container,
        closing(container.packets(channel_id=selected).scan()) as packets,
        pytest.raises(CRCValidationError),
    ):
        next(packets)


@pytest.mark.parametrize("channel_bound", [False, True])
@pytest.mark.parametrize("layout", ["summary", "summaryless", "without-data-end"])
@pytest.mark.parametrize(
    ("trailer", "error", "match"),
    [
        pytest.param(b"", EOFError, "expected 8 closing bytes after the footer, got 0", id="missing"),
        pytest.param(MCAP0_MAGIC[:3], EOFError, "expected 8 closing bytes after the footer, got 3", id="short"),
        pytest.param(bytes(len(MCAP0_MAGIC)), InvalidMagic, "invalid magic", id="invalid"),
    ],
)
def test_scan_checks_trailer_after_packets(
    footer_terminated_mcap: bytes,
    *,
    channel_bound: bool,
    layout: str,
    trailer: bytes,
    error: type[Exception],
    match: str,
) -> None:
    """Distinguish truncated and invalid closing bytes when a scan reaches the footer."""
    channel = 1
    data = footer_terminated_mcap
    if layout != "without-data-end":
        with io.BytesIO() as sink:
            if layout == "summary":
                writer = Writer(sink)
                writer.start()
            else:
                writer = _summaryless_writer(sink)
            channel = writer.register_channel("/selected", "custom", 0)
            for sequence, payload in enumerate((b"first", b"second")):
                writer.add_message(channel, 10 + sequence, payload, 20 + sequence, sequence)
            writer.finish()
            data = sink.getvalue()
    data = data[: -len(MCAP0_MAGIC)] + trailer

    with io.BytesIO(data) as source, McapContainer(source, topic="/selected") as container:
        packets = container.packets(channel_id=channel).scan() if channel_bound else container.scan(topic="/selected")
        with closing(packets):
            assert next(packets).data == b"first"
            assert next(packets).data == b"second"
            with pytest.raises(error, match=match):
                next(packets)
