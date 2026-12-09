# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public clock readings retain precision, availability, and explicit identities."""

import io
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest
from mcap.reader import make_reader

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.pps import write_pps_mcap
from cosmos_curator.sensors.contracts import Observation, Packet, StreamMetadata, TimeAxis
from cosmos_curator.sensors.data.pps import ClockReadings, PpsData
from cosmos_curator.sensors.decoders.pps import PPS_SCHEMA, PpsDecoder, validate_pps_sample
from cosmos_curator.sensors.schemas.pps_pb2 import PpsSample


def test_mixed_units_validity_and_absent_clocks_are_explicit() -> None:
    """Availability is per clock; invalid unselected values need not fit nanoseconds."""
    data = PpsData(
        "source",
        {
            "host": ClockReadings(np.array([1, 2, 3]), np.ones(3, dtype=bool), 1000),
            "ptp": ClockReadings(np.array([100, 200, 300]), np.ones(3, dtype=bool), 1),
            "optional": ClockReadings(np.array([100, (1 << 63) - 1, 300]), np.array([True, False, True]), 1000),
        },
    )
    np.testing.assert_array_equal(data.clock_map("host", "ptp").map(np.array([1500])), [150])
    np.testing.assert_array_equal(data.clock_map("host", "optional").map(np.array([2000])), [200000])
    assert "utc" not in data.clocks
    with pytest.raises(ValueError, match="signed int64"):
        data.clocks["optional"].timestamps_ns()
    with pytest.raises(ValueError, match="one reading per row"):
        replace(data, clocks={**data.clocks, "ptp": ClockReadings(np.array([2]), np.ones(1, dtype=bool), 1)})


@pytest.mark.parametrize("values", [np.array([1.0]), np.array([[1]])])
def test_invalid_column_layouts_fail(values: np.ndarray) -> None:
    """Floating clocks and ambiguous array ranks are rejected at construction."""
    with pytest.raises(ValueError, match="1D int64"):
        ClockReadings(values, np.array([True]), 1)


def test_public_schema_rejects_ambiguous_parallel_columns() -> None:
    """A matching message name alone cannot make mismatched clock arrays valid."""
    sample = PpsSample(
        schema_version=1,
        source_id="source",
        log_clock_id="host",
        clock_ids=["host"],
        clock_values=[1],
        nanoseconds_per_unit=[1000],
        clock_valid=[True],
    )
    validate_pps_sample(sample)
    sample.clock_ids.append("host")
    with pytest.raises(ValueError, match="Invalid public PPS"):
        validate_pps_sample(sample)


def test_writer_borrows_output_and_rejects_existing_bytes() -> None:
    """Writing public PPS cannot replace an existing caller-owned object."""
    sink = io.BytesIO(b"existing")
    with pytest.raises(ValueError, match="empty"):
        write_pps_mcap([], sink, log_clock_id="recorder")
    assert sink.getvalue() == b"existing"
    assert not sink.closed


def test_mixed_units_round_trip_through_mcap() -> None:
    """Preserve named clock readings and borrow the stream on successful writes."""
    axis = TimeAxis("log_time_ns", "mcap-recorder")
    original = PpsData(
        "source",
        {
            "host": ClockReadings(np.array([4, 5, 6]), np.array([True, False, True]), 1000),
            "ptp": ClockReadings(np.array([-80, 999, 200]), np.ones(3, dtype=bool), 1),
        },
    )
    log_time_ns = np.array([4001, 5001, 6001], dtype=np.int64)

    source = io.BytesIO()
    assert write_pps_mcap([(original, log_time_ns)], source, log_clock_id=axis.clock) == 3
    assert not source.closed
    source.seek(0)
    summary = make_reader(source).get_summary()
    assert summary is not None
    (channel,) = summary.channels.values()
    assert channel.metadata == {"source_id": original.source_id, "log_clock_id": axis.clock}

    source.seek(0)
    decoder = PpsDecoder(time_axes=[axis])
    with McapContainer(source) as container, closing(container.packets(channel_id=channel.id).scan()) as packets:
        observations = list(decoder.decode(packets))
    assert not source.closed

    decoded = decoder.batch(observations, time_axis=axis)
    assert decoded.source_id == original.source_id
    np.testing.assert_array_equal([row.timestamps_ns["log_time_ns"] for row in observations], log_time_ns)
    np.testing.assert_array_equal(decoded.clock_map("host", "ptp").map(np.array([5000])), [60])
    assert decoded.clocks.keys() == original.clocks.keys()
    for name, readings in original.clocks.items():
        actual = decoded.clocks[name]
        np.testing.assert_array_equal(actual.values, readings.values)
        np.testing.assert_array_equal(actual.valid, readings.valid)
        assert actual.nanoseconds_per_unit == readings.nanoseconds_per_unit


def test_writer_requires_one_recorded_time_per_row() -> None:
    """Reject output batches whose PPS rows and MCAP times have different lengths."""
    batch = PpsData("source", {"host": ClockReadings(np.array([4, 5]), np.ones(2, dtype=bool), 1000)})
    with io.BytesIO() as sink, pytest.raises(ValueError, match="one int64 timestamp per"):
        write_pps_mcap([(batch, np.array([4001], dtype=np.int64))], sink, log_clock_id="mcap-recorder")


@pytest.fixture
def batch_sample() -> PpsSample:
    """Return a valid row on the recorder timeline with one auxiliary clock."""
    return PpsSample(
        schema_version=1,
        source_id="source",
        log_clock_id="recorder",
        clock_ids=["recorder", "ptp"],
        clock_values=[4, 8],
        nanoseconds_per_unit=[1000, 1],
        clock_valid=[True, False],
    )


def _decode_sample(decoder: PpsDecoder, sample: PpsSample) -> Observation[PpsSample]:
    """Create an observation with an independent decode call."""
    packet = Packet(
        data=sample.SerializeToString(),
        metadata=StreamMetadata(1, "pps", "protobuf", schema_name=PPS_SCHEMA, schema_encoding="protobuf"),
        timestamps_ns={"log_time_ns": 100},
        sequence=0,
    )
    return next(decoder.decode(iter([packet])))


@pytest.mark.parametrize(
    ("source_id", "log_clock_id", "aux_clock_id", "aux_unit"),
    [
        ("other", "recorder", "ptp", 1),
        ("source", "ptp", "ptp", 1),
        ("source", "recorder", "other", 1),
        ("source", "recorder", "ptp", 1000),
    ],
    ids=["source", "log-clock", "clock-ids", "units"],
)
def test_batch_rejects_incompatible_decoded_observations(
    batch_sample: PpsSample, source_id: str, log_clock_id: str, aux_clock_id: str, aux_unit: int
) -> None:
    """A batch must preserve source, clock identity, and units across decode calls."""
    axis = TimeAxis("log_time_ns", "recorder")
    decoder = PpsDecoder(time_axes=[axis])
    first = _decode_sample(decoder, batch_sample)
    batch_sample.source_id = source_id
    batch_sample.log_clock_id = log_clock_id
    batch_sample.clock_ids[1] = aux_clock_id
    batch_sample.nanoseconds_per_unit[1] = aux_unit
    second_decoder = (
        decoder if log_clock_id == axis.clock else PpsDecoder(time_axes=[TimeAxis(axis.field, log_clock_id)])
    )
    second = _decode_sample(second_decoder, batch_sample)
    for observations in ([first, second], [second, first]):
        with pytest.raises(ValueError, match="PPS batch observations must share"):
            decoder.batch(observations, time_axis=axis)


def test_batch_matches_reordered_columns_by_clock_id(batch_sample: PpsSample) -> None:
    """Clock order can vary while readings and validity stay attached to each clock ID."""
    axis = TimeAxis("log_time_ns", "recorder")
    decoder = PpsDecoder(time_axes=[axis])
    first = _decode_sample(decoder, batch_sample)
    batch_sample.clock_values[:] = [5, 9]
    batch_sample.clock_valid[:] = [True, True]
    for column in (
        batch_sample.clock_ids,
        batch_sample.clock_values,
        batch_sample.nanoseconds_per_unit,
        batch_sample.clock_valid,
    ):
        column.reverse()
    second = _decode_sample(decoder, batch_sample)

    batch = decoder.batch([first, second], time_axis=axis)

    assert len(batch) == 2
    np.testing.assert_array_equal(batch.clocks["ptp"].values, [8, 9])
    np.testing.assert_array_equal(batch.clocks["ptp"].valid, [False, True])
