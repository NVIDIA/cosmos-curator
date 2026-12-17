# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Round-trip serialized MCAP streams and verify sink ownership."""

import gc
import io
from collections.abc import Buffer
from contextlib import nullcontext
from typing import BinaryIO, cast
from unittest.mock import patch

import numpy as np
import pytest
from mcap.reader import make_reader
from mcap.writer import Writer

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.recording_index import RecordingIndex
from cosmos_curator.sensors.containers.mcap.writer import open_mcap_writer
from cosmos_curator.sensors.contracts import TimeAxis


class _ShortWriteSink:
    def __init__(self) -> None:
        self.output = io.BytesIO()
        self.stalled = False

    def tell(self) -> int:
        return self.output.tell()

    def write(self, data: Buffer) -> int:
        if self.stalled:
            return 0
        return self.output.write(memoryview(data).cast("B")[:17])


@pytest.mark.parametrize("with_index", [False, True])
def test_write_serialized_channels_and_attachment(*, with_index: bool) -> None:
    """A write/tell-only sink can stream mixed channels with or without index collection."""
    sink = _ShortWriteSink()
    schema = ("example.Measurement", "jsonschema", b'{"type":"object"}')
    attachment = (7, 12, "calibration.bin", "application/octet-stream", b"\x00\x01\xff")
    channel_metadata = {"calibration_attachment": attachment[2]}

    with RecordingIndex() if with_index else nullcontext() as collector:
        with open_mcap_writer(cast("BinaryIO", sink), recording_index=collector, chunk_size=100) as writer:
            schema_id = writer.register_schema(*schema)
            measurements = writer.register_channel("/measurements", "json", schema_id)
            packets = writer.register_channel("/packets", "example.packets", 0, channel_metadata)
            writer.add_attachment(*attachment)
            writer.add_metadata("session", {"name": "example"})
            if collector is not None:
                collector.register(measurements, {"log_time_ns": "recorder"})
                collector.register(packets, {"log_time_ns": "recorder", "packet_timestamp_ns": "device"})
            messages = [
                (packets, 30, 60, 9, b"\x00\xff" * 70),
                (measurements, 10, 23, 1, b'{"value":42}'),
                (packets, 10, 51, 2, b"\x00\x07" * 70),
            ]
            for channel, log_time, publish_time, sequence, data in messages:
                writer.add_message(channel, log_time, data, publish_time, sequence)
                if collector is not None:
                    timestamps = {"log_time_ns": log_time}
                    if channel == packets:
                        timestamps["packet_timestamp_ns"] = log_time + 1_000
                    collector.append(channel, len(data), timestamps)
            writer.flush()

        assert not sink.output.closed
        source = io.BytesIO(sink.output.getvalue())
        reader = make_reader(source, validate_crcs=True)
        records = list(reader.iter_messages(log_time_order=False))
        assert [(c.id, m.log_time, m.publish_time, m.sequence, m.data) for _, c, m in records] == messages
        assert records[0][0] is None
        assert records[0][1].metadata == channel_metadata
        read_schema, _, _ = records[1]
        assert read_schema is not None
        assert (read_schema.name, read_schema.encoding, read_schema.data) == schema
        (read_attachment,) = reader.iter_attachments()
        assert (
            read_attachment.create_time,
            read_attachment.log_time,
            read_attachment.name,
            read_attachment.media_type,
            read_attachment.data,
        ) == attachment
        assert [record.metadata for record in reader.iter_metadata()] == [{"name": "example"}]
        if collector is not None:
            with patch(
                "cosmos_curator.sensors.containers.mcap.recording_index._message_index",
                side_effect=AssertionError("reread native message index"),
            ):
                index = collector.finish(source, content_contract={})
            assert index.stream_indexes.keys() == {measurements, packets}
            np.testing.assert_array_equal(
                index.stream_indexes[packets].timestamps_ns(TimeAxis("packet_timestamp_ns", "device")), [1_030, 1_010]
            )
            with McapContainer(source) as container:
                located_packets = list(container._located_packets())
            for channel, stream in index.stream_indexes.items():
                assert list(stream.locations) == [
                    location for location, packet in located_packets if packet.metadata.stream_id == channel
                ]
                np.testing.assert_array_equal(
                    stream.timestamps_ns(TimeAxis("log_time_ns", "recorder")),
                    [log_time for channel_id, log_time, *_ in messages if channel_id == channel],
                )


@pytest.mark.parametrize("with_index", [False, True])
@pytest.mark.parametrize("abort", [False, True])
def test_only_explicit_flush_reaches_sink(*, with_index: bool, abort: bool) -> None:
    """Forward explicit flushes and leave sink teardown to the caller."""
    output = io.BytesIO()
    outcome = pytest.raises(RuntimeError, match="abort recording") if abort else nullcontext()
    with io.BufferedWriter(output) as sink, patch.object(sink, "flush", wraps=sink.flush) as flush:
        with (
            outcome,
            RecordingIndex() if with_index else nullcontext() as collector,
            open_mcap_writer(sink, recording_index=collector) as writer,
        ):
            channel = writer.register_channel("/packets", "example", 0)
            if collector is not None:
                collector.register(channel, {"log_time_ns": "recorder"})
            writer.add_message(channel, 30, b"packet", 57)
            if collector is not None:
                collector.append(channel, 6, {"log_time_ns": 30})
            assert output.tell() == 0
            writer.flush()
            assert output.tell() == sink.tell() > 0
            if abort:
                msg = "abort recording"
                raise RuntimeError(msg)

        del writer
        gc.collect()
        flush.assert_called_once_with()
        assert not sink.closed


def test_write_error_aborts_before_finish() -> None:
    """A sink that stops accepting bytes fails the append and stays caller-owned."""
    sink = _ShortWriteSink()
    with (  # noqa: PT012 -- the append failure must escape the writer context.
        patch.object(Writer, "finish") as finish,
        pytest.raises(OSError, match="MCAP sink stopped accepting bytes"),
        open_mcap_writer(cast("BinaryIO", sink), chunk_size=100) as writer,
    ):
        channel = writer.register_channel("/packets", "example", 0)
        sink.stalled = True
        writer.add_message(channel, 30, b"packet" * 100, 57)
    finish.assert_not_called()
    assert not sink.output.closed
