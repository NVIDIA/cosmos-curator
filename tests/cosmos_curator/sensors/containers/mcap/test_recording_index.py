# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conversion-time indexes agree with independent payload scans without rereading chunks."""

import io
from contextlib import nullcontext
from unittest.mock import Mock, patch

import numpy as np
import pytest
from mcap.writer import CompressionType, Writer

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.index_artifact import (
    McapIndexArtifact,
    read_index_artifact,
    write_index_artifact,
)
from cosmos_curator.sensors.containers.mcap.recording_index import RecordingIndex
from cosmos_curator.sensors.contracts import TimeAxis


@pytest.mark.parametrize("compression", [CompressionType.NONE, CompressionType.ZSTD])
@pytest.mark.parametrize("observe", [False, True])
def test_recording_order_locations_empty_channels_and_roundtrip(compression: CompressionType, *, observe: bool) -> None:
    """Physical locations and timelines survive serialization without sorting readings."""
    sink = io.BytesIO()
    times = [30, 10, 10, 40]
    with RecordingIndex() as collected:
        writer = Writer(collected.sink(sink) if observe else sink, compression=compression, chunk_size=100)
        writer.start()
        channel = writer.register_channel("/packets", "example", 0)
        empty = writer.register_channel("/empty", "example", 0)
        collected.register(channel, {"log_time_ns": "recorder", "packet_timestamp_ns": "device"})
        collected.register(empty, {"log_time_ns": "recorder"})
        for i, time in enumerate(times):
            payload = bytes([i]) * (70 + i)
            writer.add_message(channel, time, payload, time)
            collected.append(channel, len(payload), {"log_time_ns": time, "packet_timestamp_ns": time + 100})
        writer.finish()
        contract = {
            "indexing_version": 1,
            "streams": [
                {
                    "channel_id": key,
                    "extractor_id": "test",
                    "extractor_version": "1",
                    "configuration": {},
                    "time_axes": [{"field": field, "clock": clock} for field, clock in sorted(axes.items())],
                }
                for key, axes in [
                    (channel, {"log_time_ns": "recorder", "packet_timestamp_ns": "device"}),
                    (empty, {"log_time_ns": "recorder"}),
                ]
            ],
        }
        no_native_reread = patch(
            "cosmos_curator.sensors.containers.mcap.recording_index._message_index",
            side_effect=AssertionError("reread native message index"),
        )
        with no_native_reread if observe else nullcontext():
            index = collected.finish(sink, content_contract=contract)
        assert len(index.stream_indexes[empty].locations) == 0
        np.testing.assert_array_equal(index.stream_indexes[channel].timelines["log_time_ns"], times)
        with McapContainer(sink) as container:
            actual = [location for location, _ in container._located_packets()]
        assert list(index.stream_indexes[channel].locations) == actual
        artifact_sink = io.BytesIO()
        write_index_artifact(McapIndexArtifact.from_index(index, source_id="test"), artifact_sink)
        restored = read_index_artifact(artifact_sink.getvalue()).mcap_index()
        assert list(restored.stream_indexes[channel].locations) == actual
        np.testing.assert_array_equal(
            restored.stream_indexes[channel].timestamps_ns(TimeAxis("packet_timestamp_ns", "device")),
            np.array(times) + 100,
        )


def test_native_counts_must_match() -> None:
    """Reject metadata from a different or incomplete write."""
    stream = io.BytesIO()
    writer = Writer(stream)
    writer.start()
    channel = writer.register_channel("/packets", "example", 0)
    writer.add_message(channel, 1, b"packet", 1)
    writer.finish()
    with RecordingIndex() as collected:
        collected.register(channel, {"log_time_ns": "host"})
        with pytest.raises(ValueError, match="count differs"):
            collected.finish(stream, content_contract={})


@pytest.mark.parametrize("write_size", [1, 13, 4096])
def test_observer_accepts_fragmented_records_and_borrows_sink(write_size: int) -> None:
    """Record headers and message indexes may span arbitrary writer calls."""
    original = io.BytesIO()
    writer = Writer(original, chunk_size=100)
    writer.start()
    channel = writer.register_channel("/packets", "example", 0)
    for time in range(5):
        writer.add_message(channel, time, b"packet" * 10, time)
    writer.finish()
    data = original.getvalue()
    sink = io.BytesIO()
    with RecordingIndex() as collected:
        collected.register(channel, {"log_time_ns": "recorder"})
        for time in range(5):
            collected.append(channel, 60, {"log_time_ns": time})
        observer = collected.sink(sink)
        for start in range(0, len(data), write_size):
            fragment = data[start : start + write_size]
            assert observer.write(fragment) == len(fragment)
        observer.close()
        assert not sink.closed
        assert sink.getvalue() == data
        index = collected.finish(sink, content_contract={})
        assert len(index.stream_indexes[channel].locations) == 5
        with pytest.raises(ValueError, match="only one MCAP writer"):
            collected.sink(io.BytesIO())


def test_observer_rejects_short_writes() -> None:
    """The collector must not index bytes the transport failed to write."""
    with RecordingIndex() as collected:
        observer = collected.sink(Mock(write=Mock(return_value=1)))
        with pytest.raises(OSError, match="short write"):
            observer.write(b"MCAP")
