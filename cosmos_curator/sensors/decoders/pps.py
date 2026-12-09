# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decode public PPS messages without assuming a vendor or a universal clock."""

from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType

import numpy as np
from google.protobuf.message import DecodeError

from cosmos_curator.sensors.contracts import Observation, Packet, TimeAxis, _time_axis_clocks, _timestamp_ns
from cosmos_curator.sensors.data.pps import ClockReadings, PpsData
from cosmos_curator.sensors.schemas.pps_pb2 import PpsSample

PPS_SCHEMA = PpsSample.DESCRIPTOR.full_name
MAX_PPS_MESSAGE_BYTES = 64 * 1024
_MAX_CLOCKS = 64


def validate_pps_sample(sample: PpsSample) -> None:
    """Validate the recorded clock identity and the independent payload columns."""
    count = len(sample.clock_ids)
    if (
        sample.schema_version != 1
        or not sample.source_id
        or not 0 < count <= _MAX_CLOCKS
        or len(set(sample.clock_ids)) != count
        or any(not name for name in sample.clock_ids)
        or not sample.log_clock_id
        or any(
            len(values) != count for values in (sample.clock_values, sample.nanoseconds_per_unit, sample.clock_valid)
        )
        or any(unit == 0 for unit in sample.nanoseconds_per_unit)
    ):
        msg = "Invalid public PPS schema, identities, units, or parallel clock columns"
        raise ValueError(msg)


def _source_clock_layout(sample: PpsSample) -> tuple[str, str, tuple[tuple[str, int], ...]]:
    """Identify observations that can share one source and set of clock columns."""
    return (
        sample.source_id,
        sample.log_clock_id,
        tuple(sorted(zip(sample.clock_ids, sample.nanoseconds_per_unit, strict=True))),
    )


class PpsDecoder:
    """Read public PPS records on an explicitly declared recorded log clock."""

    def __init__(self, *, time_axes: Sequence[TimeAxis]) -> None:
        """Require one log_time_ns axis; UTC and other clock columns remain optional."""
        axes = _time_axis_clocks(time_axes)
        if axes.keys() != {"log_time_ns"}:
            msg = "PPS decoding requires exactly one log_time_ns clock declaration"
            raise ValueError(msg)
        self._axes = MappingProxyType(axes)

    @property
    def time_axes(self) -> Mapping[str, str]:
        """Expose only the recorded source timeline used to select PPS rows."""
        return self._axes

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[PpsSample]]:
        """Preserve each named clock reading and the packet's recorded MCAP time."""
        signature = None
        for packet in packets:
            if (
                packet.metadata.encoding != "protobuf"
                or packet.metadata.schema_encoding != "protobuf"
                or packet.metadata.schema_name != PPS_SCHEMA
            ):
                msg = "Expected a public protobuf PPS stream"
                raise ValueError(msg)
            if len(packet.data) > MAX_PPS_MESSAGE_BYTES:
                msg = "PPS message exceeds the size limit"
                raise ValueError(msg)
            try:
                sample = PpsSample.FromString(packet.data)
            except DecodeError as error:
                msg = "Malformed PPS protobuf"
                raise ValueError(msg) from error
            validate_pps_sample(sample)
            current = _source_clock_layout(sample)
            if signature is not None and current != signature:
                msg = "PPS source identity or clock layout changed within one stream"
                raise ValueError(msg)
            signature = current
            log_time_ns = packet.timestamps_ns.get("log_time_ns")
            if log_time_ns is None or sample.log_clock_id != self._axes["log_time_ns"]:
                msg = "PPS packets require MCAP log_time_ns on the declared recorder clock"
                raise ValueError(msg)
            yield Observation(sample, MappingProxyType({"log_time_ns": _timestamp_ns("PPS log_time_ns", log_time_ns)}))

    def batch(self, observations: Sequence[Observation[PpsSample]], *, time_axis: TimeAxis) -> PpsData:
        """Assemble decoded PPS observations into clock columns."""
        if not observations or self._axes.get(time_axis.field) != time_axis.clock:
            msg = "PPS batching needs source observations on its declared log clock"
            raise ValueError(msg)
        first = observations[0].value
        layout = _source_clock_layout(first)
        if first.log_clock_id != time_axis.clock or any(
            _source_clock_layout(row.value) != layout for row in observations[1:]
        ):
            msg = "PPS batch observations must share a source, recorded log clock, and clock layout"
            raise ValueError(msg)
        clocks = {}
        for name, unit in zip(first.clock_ids, first.nanoseconds_per_unit, strict=True):
            indices = [list(row.value.clock_ids).index(name) for row in observations]
            clocks[name] = ClockReadings(
                np.array(
                    [row.value.clock_values[i] for row, i in zip(observations, indices, strict=True)], dtype=np.int64
                ),
                np.array(
                    [row.value.clock_valid[i] for row, i in zip(observations, indices, strict=True)], dtype=np.bool_
                ),
                unit,
            )
        return PpsData(first.source_id, clocks)
