# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persisted MCAP indexes preserve source measurements and reject incompatible artifacts."""

import io
import json
from copy import deepcopy
from dataclasses import replace
from functools import partial
from unittest.mock import Mock, patch

import attrs
import numpy as np
import pyarrow as pa
import pytest
import yaml
from mcap.data_stream import RecordBuilder
from mcap.records import Channel, DataEnd, Footer, Header, Message, Schema
from mcap.writer import MCAP0_MAGIC, CompressionType
from pyarrow import ipc

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.index_artifact import (
    InvalidIndexArtifactError,
    McapIndexArtifact,
    _lists,
    read_index_artifact,
    write_index_artifact,
)
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index
from cosmos_curator.sensors.contracts import Observation, TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from tests.cosmos_curator.sensors.containers.mcap.test_index import _CountingSource
from tests.cosmos_curator.sensors.test_sensor import _AXIS, _CLOCKS, _EPOCH, _SENSORS, _TIME_AXES, _recording, _sensor


def _artifact(
    *, compression: CompressionType | None = CompressionType.ZSTD, times: tuple[int, ...] = (10, 20, 30, 40)
) -> tuple[bytes, McapIndexArtifact]:
    source, channels = _recording(
        indexed=compression is not None, compression=compression or CompressionType.NONE, times=times
    )
    decoders = {}
    contracts = []
    for name, decoder_class in (
        ("gps", partial(ProtobufDecoder, data_type=GpsData)),
        ("imu", partial(ProtobufDecoder, data_type=ImuData)),
        ("egotrajectory", partial(ProtobufDecoder, data_type=EgoTrajectory)),
    ):
        mapping = yaml.safe_load((_SENSORS / f"examples/{name}_protobuf_mapping.yaml").read_text())
        decoders[channels[name]] = decoder_class(mapping, time_axes=_TIME_AXES)
        contracts.append(
            {
                "channel_id": channels[name],
                "extractor_id": f"{name}-protobuf",
                "extractor_version": "1",
                "configuration": {"mapping": mapping},
                "time_axes": [{"field": field, "clock": clock} for field, clock in sorted(_CLOCKS.items())],
            }
        )
    with source:
        index = build_mcap_index(
            source, decoders=decoders, content_contract={"indexing_version": 1, "streams": contracts}
        )
        artifact = McapIndexArtifact.from_index(index, source_id="example.mcap", source_revision="revision-1")
        return source.getvalue(), artifact


def _ipc_bytes(table: pa.Table) -> bytes:
    sink = io.BytesIO()
    with ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue()


@pytest.fixture
def artifact() -> McapIndexArtifact:
    """Return a three-channel index with explicit extraction configuration."""
    return _artifact()[1]


@pytest.mark.parametrize("compression", [CompressionType.ZSTD, CompressionType.LZ4, CompressionType.NONE, None])
def test_round_trip_reads_original_measurements(compression: CompressionType | None) -> None:
    """Restored indexes preserve fields and avoid discovery or scans on selected reads."""
    data, artifact = _artifact(compression=compression)
    with io.BytesIO() as sink:
        write_index_artifact(artifact, sink)
        assert not sink.closed
        with io.BytesIO(sink.getvalue()) as source:
            restored = read_index_artifact(source)
            assert not source.closed
    restored.validate_compatibility(
        source_id="example.mcap",
        source_size_bytes=len(data),
        source_revision="revision-1",
        content_contract=artifact.content_contract,
    )
    with patch(
        "cosmos_curator.sensors.containers.mcap.index._MessageLocations.__getitem__",
        side_effect=AssertionError("materialized message locations"),
    ):
        index = restored.mcap_index()
    channels = {
        entry["extractor_id"].removesuffix("-protobuf"): entry["channel_id"]
        for entry in artifact.content_contract["streams"]
    }
    with io.BytesIO(data) as baseline, McapContainer(baseline) as scanned:
        expected = {
            modality: next(_sensor(scanned, channels, modality).read(_EPOCH + 15, _EPOCH + 35)) for modality in channels
        }
    with _CountingSource(data) as source, McapContainer(source, index=index) as container:
        for modality in channels:
            sensor = _sensor(container, channels, modality)
            assert (sensor.start_ns, sensor.end_ns) == (_EPOCH + 10, _EPOCH + 40)
            np.testing.assert_array_equal(
                np.concatenate(list(sensor.stream_timestamps())), _EPOCH + np.array([10, 20, 30, 40])
            )
        assert not source.reads
        with patch(
            "cosmos_curator.sensors.containers.mcap.container.McapPacketProducer.scan",
            side_effect=AssertionError("scan"),
        ):
            for modality in channels:
                (actual,) = _sensor(container, channels, modality).read(_EPOCH + 15, _EPOCH + 35)
                np.testing.assert_array_equal(actual.sensor_timestamps_ns, _EPOCH + np.array([20, 30]))
                assert actual.clock == "session"
                assert not hasattr(actual, "host_timestamps_ns")
                for field in attrs.fields(type(actual)):
                    name = field.name
                    np.testing.assert_equal(getattr(actual, name), getattr(expected[modality], name))
    timeline = index.stream_indexes[channels["gps"]].timelines[_AXIS.field]
    assert not timeline.flags.writeable
    values = restored.table["streams"][0].values[0]["time_axes"].values
    axis_position = sorted(_CLOCKS).index(_AXIS.field)
    arrow_timeline = values[axis_position]["values"].values.to_numpy(zero_copy_only=True)
    assert np.shares_memory(timeline, arrow_timeline)


@pytest.mark.parametrize(
    ("attribute", "replacement"),
    [
        ("source_id", "other.mcap"),
        ("source_size_bytes", 1),
        ("source_revision", None),
        ("content_contract", {"indexing_version": 2, "streams": []}),
    ],
)
def test_reuse_requires_matching_source_and_contract(
    artifact: McapIndexArtifact, attribute: str, replacement: object
) -> None:
    """Reuse rejects source changes or a changed timestamp interpretation."""
    expected = {
        "source_id": artifact.source_id,
        "source_size_bytes": artifact.source_size_bytes,
        "source_revision": artifact.source_revision,
        "content_contract": artifact.content_contract,
    }
    expected[attribute] = replacement
    with pytest.raises(InvalidIndexArtifactError, match="match"):
        artifact.validate_compatibility(**expected)


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        (("streams", 0, "messages", 0, "record_length_bytes"), 2**63 - 1),
        (("streams", 0, "messages", 0, "chunk_id"), 2**63 - 1),
        (("streams", 0, "messages", 0, "file_offset"), 8),
        (("streams", 0, "message_count"), 5),
        (("streams", 0, "time_axes", 0, "values"), [1, 2, 3]),
        (("streams", 0, "time_axes", 0, "values", 0), None),
        (("streams", 0, "time_axes", 1, "field"), "host_timestamp_ns"),
        (("streams", 0, "time_axes", 0, "clock"), ""),
        (("channels", 0, "schema_id"), 65535),
        (("channels", 1, "channel_id"), 1),
        (("channels", 0, "metadata"), [("key", None)]),
        (("channels", 0, "metadata"), [("key", "one"), ("key", "two")]),
        (("source_id",), ""),
    ],
)
def test_rejects_malformed_artifacts(
    artifact: McapIndexArtifact, path: tuple[str | int, ...], replacement: object
) -> None:
    """Malformed locations, references, timelines, and actual null values fail at load."""
    row = artifact.table.to_pylist()[0]
    target = row
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = replacement
    table = pa.Table.from_pylist([row], schema=artifact.table.schema)
    with pytest.raises(InvalidIndexArtifactError):
        read_index_artifact(_ipc_bytes(table))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        (b"mcap_index.format", b"other"),
        (b"mcap_index.format_version", b"2"),
        (b"mcap_index.content_contract", b'{"indexing_version":1,"indexing_version":2,"streams":[]}'),
        (b"mcap_index.content_contract", b'{"indexing_version":NaN,"streams":[]}'),
        (b"mcap_index.content_contract", b"[]"),
    ],
)
def test_rejects_invalid_format_metadata(artifact: McapIndexArtifact, key: bytes, value: bytes) -> None:
    """The format and extraction contract must be interpretable before reuse."""
    metadata = {**artifact.table.schema.metadata, key: value}
    with pytest.raises(InvalidIndexArtifactError):
        read_index_artifact(_ipc_bytes(artifact.table.replace_schema_metadata(metadata)))


@pytest.mark.parametrize("row_count", [0, 2])
def test_requires_one_row(artifact: McapIndexArtifact, row_count: int) -> None:
    """The source artifact contains exactly one row."""
    table = pa.concat_tables([artifact.table] * row_count) if row_count else artifact.table.slice(0, 0)
    with pytest.raises(InvalidIndexArtifactError, match="one row"):
        read_index_artifact(_ipc_bytes(table))


def test_requires_exact_schema(artifact: McapIndexArtifact) -> None:
    """Nullable declarations cannot weaken the persisted contract."""
    schema = artifact.table.schema.set(0, pa.field("source_id", pa.string(), nullable=True))
    with pytest.raises(InvalidIndexArtifactError, match="SCHEMA"):
        read_index_artifact(_ipc_bytes(artifact.table.cast(schema)))


@pytest.mark.parametrize(
    ("field", "value"), [("record_length_bytes", -1), ("uncompressed_size_bytes", 1), ("compression", "other")]
)
def test_selected_read_checks_original_record_metadata(artifact: McapIndexArtifact, field: str, value: object) -> None:
    """Selected records must match the stored lengths and chunk descriptions."""
    data, _ = _artifact()
    row = artifact.table.to_pylist()[0]
    if field == "record_length_bytes":
        row["streams"][0]["messages"][0][field] += value
    else:
        row["chunks"][0][field] = value if field == "compression" else row["chunks"][0][field] + value
    restored = read_index_artifact(_ipc_bytes(pa.Table.from_pylist([row], schema=artifact.table.schema)))
    with (
        io.BytesIO(data) as source,
        McapContainer(source, index=restored.mcap_index()) as container,
        pytest.raises(ValueError, match=r"length|chunk"),
    ):
        list(container.packets(channel_id=row["streams"][0]["channel_id"]).read(np.array([0], dtype=np.int64)))


def test_rejects_unreadable_file() -> None:
    """An arbitrary byte string raises the artifact's public error."""
    with pytest.raises(InvalidIndexArtifactError, match="Arrow"):
        read_index_artifact(b"not an artifact")


@pytest.mark.parametrize("schema_id", [0, 7])
def test_zero_ids_empty_channels_and_unindexed_streams(schema_id: int) -> None:
    """Native ID zero and schema-free channels retain metadata and independent scan access."""
    records = [
        Header("", "test"),
        *([Schema(id=schema_id, data=b"descriptor", encoding="test", name="test")] if schema_id else []),
        *(
            Channel(channel_id, "/same-topic", "test", {"units": "arbitrary"}, schema_id if channel_id < 2 else 0)
            for channel_id in range(3)
        ),
        Message(channel_id=0, sequence=0, log_time=10, publish_time=10, data=b"one"),
        Message(channel_id=2, sequence=0, log_time=20, publish_time=20, data=b"unindexed"),
        DataEnd(0),
        Footer(0, 0, 0),
    ]
    builder = RecordBuilder()
    for record in records:
        record.write(builder)
    data = MCAP0_MAGIC + builder.end() + MCAP0_MAGIC
    axes = [{"field": "log_time_ns", "clock": "recorder"}]
    contract = {
        "indexing_version": 1,
        "streams": [
            {
                "channel_id": key,
                "extractor_id": "envelope",
                "extractor_version": "1",
                "configuration": {},
                "time_axes": axes,
            }
            for key in (0, 1)
        ],
    }
    decoder = Mock(time_axes={"log_time_ns": "recorder"})
    decoder.decode.side_effect = lambda packets: (Observation(packet.data, packet.timestamps_ns) for packet in packets)
    with io.BytesIO(data) as source:
        index = build_mcap_index(source, decoders={0: decoder, 1: decoder}, content_contract=contract)
        artifact = McapIndexArtifact.from_index(index, source_id="example")
    restored = read_index_artifact(_ipc_bytes(artifact.table))
    loaded = restored.mcap_index()
    assert loaded.channels[0].metadata == {"units": "arbitrary"}
    assert set(loaded.schemas) == ({schema_id} if schema_id else set())
    assert not loaded.stream_indexes[1].locations
    assert loaded.stream_indexes[1].timestamps_ns(TimeAxis("log_time_ns", "recorder")).size == 0
    with io.BytesIO(data) as source, McapContainer(source, index=loaded) as container:
        assert [packet.data for packet in container.packets(channel_id=0).read(np.array([0], dtype=np.int64))] == [
            b"one"
        ]
        assert [packet.data for packet in container.packets(channel_id=2).scan()] == [b"unindexed"]


def test_persistence_preserves_time_defects_and_can_be_written_again() -> None:
    """Reloading and saving never sorts timestamps or changes message identities."""
    _, artifact = _artifact(times=(10, 10, 5, 40))
    first = read_index_artifact(_ipc_bytes(artifact.table))
    second = McapIndexArtifact.from_index(
        first.mcap_index(), source_id=first.source_id, source_revision=first.source_revision
    )
    assert first.table.equals(second.table, check_metadata=True)
    for stream in second.mcap_index().stream_indexes.values():
        np.testing.assert_array_equal(stream.timestamps_ns(_AXIS), _EPOCH + np.array([10, 10, 5, 40]))
        np.testing.assert_array_equal(stream.observation_ids, [0, 1, 2, 3])


def test_requires_contract_from_index_construction(artifact: McapIndexArtifact) -> None:
    """An in-memory index remains usable without a contract but cannot be persisted."""
    index = replace(artifact.mcap_index(), content_contract=None)
    with pytest.raises(InvalidIndexArtifactError, match="content_contract"):
        McapIndexArtifact.from_index(index, source_id="example")


def test_nonseekable_input_and_contract_comparison(artifact: McapIndexArtifact) -> None:
    """Artifact transport needs only read(), and JSON booleans do not compare equal to integers."""
    contract = artifact.content_contract
    contract["streams"][0]["configuration"]["flag"] = True
    metadata = {
        **artifact.table.schema.metadata,
        b"mcap_index.content_contract": json.dumps(
            contract, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode(),
    }
    source = Mock(spec=["read"])
    source.read.return_value = _ipc_bytes(artifact.table.replace_schema_metadata(metadata))
    restored = read_index_artifact(source)
    contract["streams"][0]["configuration"]["flag"] = 1
    with pytest.raises(InvalidIndexArtifactError, match="match"):
        restored.validate_compatibility(
            source_id=restored.source_id,
            source_size_bytes=restored.source_size_bytes,
            source_revision=restored.source_revision,
            content_contract=contract,
        )


@pytest.mark.parametrize("compression", [CompressionType.ZSTD, None])
def test_rejects_shared_physical_addresses(compression: CompressionType | None) -> None:
    """Two channels cannot claim the same source Message record."""
    _, artifact = _artifact(compression=compression)
    row = artifact.table.to_pylist()[0]
    row["streams"][1]["messages"][0] = deepcopy(row["streams"][0]["messages"][0])
    with pytest.raises(InvalidIndexArtifactError, match="overlap"):
        read_index_artifact(_ipc_bytes(pa.Table.from_pylist([row], schema=artifact.table.schema)))


def test_contract_matches_time_axes(artifact: McapIndexArtifact) -> None:
    """A contract cannot declare a different clock than its stored timeline."""
    contract = artifact.content_contract
    contract["streams"][0]["time_axes"][0]["clock"] = "other"
    metadata = {
        **artifact.table.schema.metadata,
        b"mcap_index.content_contract": json.dumps(
            contract, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode(),
    }
    with pytest.raises(InvalidIndexArtifactError, match="contract"):
        read_index_artifact(_ipc_bytes(artifact.table.replace_schema_metadata(metadata)))


@pytest.mark.parametrize("max_write", [None, 7])
def test_write_borrows_a_minimal_non_owning_stream(max_write: int | None) -> None:
    """Arrow serialization accepts write/tell-only streams such as queued multipart writers."""
    _, artifact = _artifact()
    underlying = io.BytesIO()

    class Sink:
        """Expose only the operations promised by the streaming transport."""

        def write(self, data: bytes) -> int:
            """Accept the next serialized bytes."""
            return underlying.write(data if max_write is None else data[:max_write])

        def tell(self) -> int:
            """Return the byte count without seeking."""
            return underlying.tell()

    write_index_artifact(artifact, Sink())  # type: ignore[arg-type] -- structural file-like transport.
    assert not underlying.closed
    assert read_index_artifact(underlying.getvalue()).source_id == artifact.source_id


@pytest.mark.parametrize("result", [None, 0, -1])
def test_write_rejects_a_stalled_sink(artifact: McapIndexArtifact, result: int | None) -> None:
    """A transport that stops accepting bytes fails instead of producing a truncated artifact."""
    sink = Mock(write=Mock(return_value=result), tell=Mock(return_value=0))
    with pytest.raises(OSError, match="stopped accepting bytes"):
        write_index_artifact(artifact, sink)
    sink.close.assert_not_called()


def test_single_channel_locations_retain_arrow_buffers() -> None:
    """Artifact assembly does not duplicate a single channel's location columns."""
    values = pa.array([1, 2, 3], type=pa.int64())
    nested = _lists([values], pa.int64())
    assert nested.values.buffers()[1].address == values.buffers()[1].address
