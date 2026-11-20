# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCAP window writes preserve selected source messages and their definitions."""

import io
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import ClassVar
from unittest.mock import Mock, patch

import numpy as np
import pytest
from mcap.data_stream import RecordBuilder
from mcap.reader import make_reader
from mcap.records import Channel, DataEnd, Footer, Header, Message, Schema
from mcap.writer import MCAP0_MAGIC, CompressionType, Writer

from cosmos_curator.sensors.containers.mcap import writer as mcap_writer
from cosmos_curator.sensors.containers.mcap.container import IndexedMcapPacketProducer, McapContainer
from cosmos_curator.sensors.containers.mcap.index_artifact import (
    McapIndexArtifact,
    read_index_artifact,
    write_index_artifact,
)
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index
from cosmos_curator.sensors.containers.mcap.writer import write_mcap_window
from cosmos_curator.sensors.contracts import Observation, Packet, TimeAxis
from cosmos_curator.sensors.sampling.window import window_positions
from tests.cosmos_curator.sensors.containers.mcap.test_index import _build
from tests.cosmos_curator.sensors.containers.mcap.test_index_artifact import _artifact
from tests.cosmos_curator.sensors.test_sensor import _AXIS, _EPOCH, _recording


@pytest.mark.parametrize("compression", [CompressionType.ZSTD, CompressionType.LZ4, CompressionType.NONE, None])
def test_window_round_trip(compression: CompressionType | None) -> None:
    """Copy measurement-time selections while preserving definitions and message order."""
    source, channels = _recording(indexed=compression is not None, compression=compression or CompressionType.NONE)
    with source, io.BytesIO() as sink:
        index = _build(source, channels)
        # Reverse the channel requests: output order must still follow the recording.
        axes = dict.fromkeys(reversed(channels.values()), _AXIS)
        with patch.object(IndexedMcapPacketProducer, "scan", side_effect=AssertionError("unexpected scan")):
            output_ids = write_mcap_window(
                source,
                sink,
                index=index,
                time_axes=axes,
                start_ns=_EPOCH + 25,
                exclusive_end_ns=_EPOCH + 35,
            )
        assert not source.closed
        assert not sink.closed
        source.seek(0)
        expected = [
            (schema, channel, message)
            for schema, channel, message in make_reader(source).iter_messages(log_time_order=False)
            if message.log_time - _EPOCH - 1000 == 2
        ]
        sink.seek(0)
        actual = list(make_reader(sink, validate_crcs=True).iter_messages(log_time_order=False))
        assert len(actual) == len(expected)
        for (input_schema, input_channel, input_message), (schema, channel, message) in zip(
            expected, actual, strict=True
        ):
            assert channel == replace(input_channel, id=output_ids[input_channel.id], schema_id=channel.schema_id)
            assert schema is not None
            assert input_schema is not None
            assert schema == replace(input_schema, id=schema.id)
            assert message == replace(input_message, channel_id=output_ids[input_channel.id])
        # A new source needs a new index; typed measurements still decode identically.
        output_index = _build(sink, {name: output_ids[channel] for name, channel in channels.items()})
        for channel_id in channels.values():
            np.testing.assert_array_equal(
                output_index.stream_indexes[output_ids[channel_id]].timestamps_ns(_AXIS),
                _EPOCH + np.array([30]),
            )


class _EnvelopeDecoder:
    time_axes: ClassVar = {"log_time_ns": "recorder"}

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[bytes]]:
        for packet in packets:
            yield Observation(packet.data, {"log_time_ns": packet.timestamps_ns["log_time_ns"]})


@pytest.mark.parametrize("schema_id", [0, 7])
def test_opaque_messages_zero_ids_and_empty_channel(tmp_path: Path, schema_id: int) -> None:
    """Preserve arbitrary payloads, duplicates, clock resets, and native definitions."""
    records = [
        Header("", "test"),
        *([Schema(id=schema_id, data=b"opaque schema", encoding="custom", name="custom")] if schema_id else []),
        *(Channel(channel, "/same", "custom", {"sensor": str(channel)}, schema_id) for channel in (0, 5, 9)),
        Message(channel_id=5, sequence=8, log_time=30, publish_time=111, data=b"\x00\xfffirst"),
        Message(channel_id=0, sequence=9, log_time=20, publish_time=222, data=b"\x00\xffsecond"),
        Message(channel_id=5, sequence=2, log_time=20, publish_time=333, data=b"duplicate time"),
        Message(channel_id=0, sequence=1, log_time=10, publish_time=444, data=b"clock reset"),
        DataEnd(0),
        Footer(0, 0, 0),
    ]
    builder = RecordBuilder()
    for record in records:
        record.write(builder)
    with io.BytesIO(MCAP0_MAGIC + builder.end() + MCAP0_MAGIC) as source:
        index = build_mcap_index(source, decoders=dict.fromkeys((0, 5, 9), _EnvelopeDecoder()))
        path = tmp_path / "window.mcap"
        # Raw file objects must also remain caller-owned, including after the writer is destroyed.
        with path.open("wb", buffering=0) as sink:
            output_ids = write_mcap_window(
                source,
                sink,
                index=index,
                time_axes=dict.fromkeys((0, 5, 9), TimeAxis("log_time_ns", "recorder")),
                start_ns=10,
                exclusive_end_ns=31,
            )
            assert not sink.closed
            assert not source.closed
        with path.open("rb") as output:
            reader = make_reader(output, validate_crcs=True)
            summary = reader.get_summary()
            assert summary is not None
            assert set(summary.channels) == set(output_ids.values())
            assert len(summary.schemas) == bool(schema_id)
            assert summary.channels[output_ids[9]].metadata == {"sensor": "9"}
            assert [
                (channel.metadata["sensor"], message.log_time, message.sequence, message.data)
                for _, channel, message in reader.iter_messages(log_time_order=False)
            ] == [
                (str(record.channel_id), record.log_time, record.sequence, record.data)
                for record in records
                if isinstance(record, Message)
            ]


@pytest.mark.parametrize(
    ("times", "start", "end", "include_brackets", "expected"),
    [
        ((40, 20, 20, 10, 30), 20, 30, False, [1, 2]),
        ((40, 20, 20, 10, 30), 21, 30, True, [1, 4]),
        ((40, 20, 20, 10, 30), 10, 41, True, [0, 1, 2, 3, 4]),
        ((10, 20), 15, 15, False, []),
        ((10, 20), 15, 15, True, [0, 1]),
        ((10, 20), 30, 40, True, [1]),
        ((), 0, 10, True, []),
    ],
)
def test_window_selection(
    times: tuple[int, ...], start: int, end: int, *, include_brackets: bool, expected: list[int]
) -> None:
    """Keep source order and duplicates with deterministic optional neighbors."""
    np.testing.assert_array_equal(
        window_positions(np.array(times, dtype=np.int64), start, end, include_brackets=include_brackets), expected
    )


def test_empty_window_is_a_valid_recording() -> None:
    """An empty interval retains the requested channel's definition."""
    source, channels = _recording(indexed=True)
    with source, io.BytesIO() as sink:
        index = _build(source, channels)
        output_ids = write_mcap_window(
            source, sink, index=index, time_axes={channels["gps"]: _AXIS}, start_ns=0, exclusive_end_ns=0
        )
        sink.seek(0)
        reader = make_reader(sink, validate_crcs=True)
        summary = reader.get_summary()
        assert summary is not None
        assert set(summary.channels) == set(output_ids.values())
        assert list(reader.iter_messages()) == []


@pytest.mark.parametrize(
    "invalid", ["clock", "field", "mixed_clocks", "channel", "schema", "source_size", "bounds", "float"]
)
def test_invalid_request_leaves_sink_empty(invalid: str) -> None:
    """Reject incompatible axes, incomplete indexes, and invalid bounds before writing."""
    source, channels = _recording(indexed=True)
    with source, io.BytesIO() as sink:
        index = _build(source, channels)
        axes = dict.fromkeys(channels.values(), _AXIS)
        start, end = _EPOCH + 20, _EPOCH + 30
        if invalid in {"clock", "mixed_clocks", "field"}:
            axes[channels["gps"]] = TimeAxis("wrong" if invalid == "field" else _AXIS.field, "wrong")
            if invalid != "mixed_clocks":
                axes = {channels["gps"]: axes[channels["gps"]]}
        elif invalid == "channel":
            axes = {42: _AXIS}
        elif invalid == "schema":
            index = replace(index, schemas={})
        elif invalid == "source_size":
            index = replace(index, source_size=index.source_size + 1)
        elif invalid == "bounds":
            end = start - 1
        elif invalid == "float":
            start = float(start)
        with pytest.raises((ValueError, TypeError)):
            write_mcap_window(source, sink, index=index, time_axes=axes, start_ns=start, exclusive_end_ns=end)
        assert sink.getvalue() == b""
        assert not source.closed
        assert not sink.closed


def test_rejects_existing_output_and_in_place_write() -> None:
    """Do not overwrite source data or append to an existing output."""
    source, channels = _recording(indexed=True)
    with source, io.BytesIO(b"existing data") as sink:
        original = source.getvalue()
        index = _build(source, channels)
        for output in (source, sink):
            with pytest.raises(ValueError, match=r"distinct|empty"):
                write_mcap_window(
                    source, output, index=index, time_axes={channels["gps"]: _AXIS}, start_ns=0, exclusive_end_ns=1
                )
        assert source.getvalue() == original
        assert sink.getvalue() == b"existing data"


def test_partial_writes_share_the_original_buffer() -> None:
    """Retry short writes without copying each remaining payload suffix."""
    data = b"message payload" * 10
    sink = Mock()
    sink.write.side_effect = lambda remaining: min(17, len(remaining))

    assert mcap_writer._BorrowedStream(sink).write(data) == len(data)

    assert sink.write.call_count > 1
    for call in sink.write.call_args_list:
        view = call.args[0]
        assert isinstance(view, memoryview)
        assert view.obj is data


@pytest.mark.parametrize("stalled", [False, True])
def test_partial_sink_writes(*, stalled: bool) -> None:
    """Handle short writes to a nonseekable sink and propagate a stalled write."""

    class ShortSink(io.BytesIO):
        def seekable(self) -> bool:
            return False

        def write(self, data: bytes) -> int:
            return 0 if stalled and self.tell() > 50 else super().write(data[:17])

    source, channels = _recording(indexed=True)
    with source, ShortSink() as sink:
        index = _build(source, channels)

        def write() -> None:
            write_mcap_window(
                source,
                sink,
                index=index,
                time_axes={channels["gps"]: _AXIS},
                start_ns=_EPOCH + 20,
                exclusive_end_ns=_EPOCH + 30,
            )

        if stalled:
            with pytest.raises(OSError, match="stopped accepting"):
                write()
        else:
            write()
            with io.BytesIO(sink.getvalue()) as output:
                assert len(list(make_reader(output, validate_crcs=True).iter_messages())) == 1
        assert not sink.closed
        assert not source.closed


def test_failure_closes_read_iterators_and_keeps_streams_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Release all active chunk readers when serialization fails."""
    source, channels = _recording(indexed=True)
    with source, io.BytesIO() as sink:
        index = _build(source, channels)
        closed = []
        read = IndexedMcapPacketProducer.read

        def tracked(producer: IndexedMcapPacketProducer, positions: np.ndarray) -> Iterator[Packet]:
            try:
                yield from read(producer, positions)
            finally:
                closed.append(producer.metadata.stream_id)

        monkeypatch.setattr(IndexedMcapPacketProducer, "read", tracked)
        with (
            patch.object(Writer, "add_message", side_effect=OSError("upload failed")),
            pytest.raises(OSError, match="upload failed"),
        ):
            write_mcap_window(
                source,
                sink,
                index=index,
                time_axes=dict.fromkeys(channels.values(), _AXIS),
                start_ns=_EPOCH,
                exclusive_end_ns=_EPOCH + 50,
            )
        assert set(closed) == set(channels.values())
        assert not source.closed
        assert not sink.closed


@pytest.mark.parametrize("chunk_size", [1, 1024**2])
@pytest.mark.parametrize("empty", [False, True])
def test_slice_index_preserves_all_axes_without_reading_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chunk_size: int, *, empty: bool
) -> None:
    """Persist sliced clocks and extractor configuration with output chunk offsets and channel IDs."""
    data, source_artifact = _artifact()
    index = source_artifact.mcap_index()
    axes = dict.fromkeys(reversed(index.stream_indexes), _AXIS)
    start, end = (0, 0) if empty else (_EPOCH + 25, _EPOCH + 35)
    monkeypatch.setattr(mcap_writer, "Writer", partial(Writer, chunk_size=chunk_size))
    with io.BytesIO(data) as source, (tmp_path / "clip.mcap").open("w+b", buffering=0) as sink:
        channels = write_mcap_window(source, sink, index=index, time_axes=axes, start_ns=start, exclusive_end_ns=end)
        with patch(
            "cosmos_curator.sensors.containers.mcap.container._chunk_source",
            side_effect=AssertionError("read compressed payloads"),
        ):
            sliced = mcap_writer.slice_mcap_index(
                sink,
                index=index,
                channel_ids=channels,
                time_axes=axes,
                start_ns=start,
                exclusive_end_ns=end,
            )
        assert not sink.closed
        assert not source.closed
        artifact = McapIndexArtifact.from_index(sliced, source_id="clip.mcap")
        with io.BytesIO() as index_sink:
            write_index_artifact(artifact, index_sink)
            restored = read_index_artifact(index_sink.getvalue()).mcap_index()
        assert restored.source_size == sink.seek(0, io.SEEK_END)
        assert len(restored.chunks) == (0 if empty else (3 if chunk_size == 1 else 1))
        for source_id, output_id in channels.items():
            positions = window_positions(index.stream_indexes[source_id].timestamps_ns(_AXIS), start, end)
            stream = restored.stream_indexes[output_id]
            assert stream.time_axes == index.stream_indexes[source_id].time_axes
            for field, values in stream.timelines.items():
                np.testing.assert_array_equal(values, index.stream_indexes[source_id].timelines[field][positions])
            with McapContainer(sink, index=restored) as output:
                packets = list(output.packets(channel_id=output_id).scan())
                assert len(packets) == len(positions)
        assert restored.content_contract == {
            **source_artifact.content_contract,
            "streams": sorted(
                (
                    {**entry, "channel_id": channels[entry["channel_id"]]}
                    for entry in source_artifact.content_contract["streams"]
                ),
                key=lambda entry: entry["channel_id"],
            ),
        }


@pytest.mark.parametrize("defect", ["mapping", "window", "native_record", "native_length"])
def test_slice_rejects_mismatched_windows_and_corrupt_native_indexes(defect: str) -> None:
    """Do not publish a measurement index whose selection or native addresses are inconsistent."""
    source, channels = _recording(indexed=True)
    with source, io.BytesIO() as sink:
        index = _build(source, channels)
        axes = {channels["gps"]: _AXIS}
        ids = write_mcap_window(
            source, sink, index=index, time_axes=axes, start_ns=_EPOCH + 20, exclusive_end_ns=_EPOCH + 30
        )
        end = _EPOCH + 30
        if defect == "mapping":
            ids = {}
        elif defect == "window":
            end = _EPOCH + 40
        else:
            sink.seek(0)
            summary = make_reader(sink).get_summary()
            assert summary is not None
            offset = next(iter(summary.chunk_indexes[0].message_index_offsets.values()))
            sink.seek(offset + (1 if defect == "native_length" else 0))
            sink.write((sink.getbuffer().nbytes + 1).to_bytes(8, "little") if defect == "native_length" else b"\x05")
        with pytest.raises(ValueError, match=r"mapping|message count|record type or length"):
            mcap_writer.slice_mcap_index(
                sink, index=index, channel_ids=ids, time_axes=axes, start_ns=_EPOCH + 20, exclusive_end_ns=end
            )
