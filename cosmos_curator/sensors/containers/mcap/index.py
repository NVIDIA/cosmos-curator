# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCAP stream identities, physical locations, and indexed time axes."""

import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import cached_property
from types import MappingProxyType
from typing import Any, Self, overload

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
from mcap.records import Channel, Schema
from mcap.stream_reader import MAGIC_SIZE

from cosmos_curator.sensors.contracts import StreamMetadata, TimeAxis
from cosmos_curator.sensors.data._validation import require_1d

_RECORD_HEADER = struct.Struct("<BQ")


_MIN_MESSAGE_RECORD_BYTES = _RECORD_HEADER.size + struct.calcsize("<HIQQ")


@dataclass(frozen=True)
class McapMessageLocation:
    """Top-level record offset and optional message offset within its uncompressed chunk."""

    record_offset: int
    message_offset: int | None = None
    record_length_bytes: int = 0


@dataclass(frozen=True)
class McapChunk:
    """One complete Chunk record and the layout of its uncompressed records buffer."""

    file_offset: int
    record_length_bytes: int
    uncompressed_size_bytes: int
    compression: str


@dataclass(frozen=True)
class _MessageLocations(Sequence[McapMessageLocation]):
    record_offsets: pa.Int64Array
    message_offsets: pa.Int64Array
    record_lengths: pa.Int64Array

    def __len__(self) -> int:
        return len(self.record_offsets)

    @overload
    def __getitem__(self, position: int) -> McapMessageLocation: ...

    @overload
    def __getitem__(self, position: slice) -> Self: ...

    def __getitem__(self, position: int | slice) -> McapMessageLocation | Self:
        if isinstance(position, slice):
            start, stop, step = position.indices(len(self))
            positions = pa.array(np.arange(start, stop, step, dtype=np.int64))
            return type(self)(
                *(column.take(positions) for column in (self.record_offsets, self.message_offsets, self.record_lengths))
            )
        return McapMessageLocation(
            self.record_offsets[position].as_py(),
            self.message_offsets[position].as_py(),
            self.record_lengths[position].as_py(),
        )

    def validate(self, source_size: int) -> None:
        """Check file bounds without materializing per-message objects."""
        offsets = self.record_offsets.to_numpy()
        lengths = self.record_lengths.to_numpy()
        unchunked = self.message_offsets.is_null().to_numpy(zero_copy_only=False)
        if (
            np.any(offsets < MAGIC_SIZE)
            or np.any(lengths < _MIN_MESSAGE_RECORD_BYTES)
            or np.any(offsets > source_size - _RECORD_HEADER.size)
            or np.any(unchunked & (offsets > source_size - lengths))
            or pc.any(pc.less(self.message_offsets, 0)).as_py()
        ):
            msg = "message location is outside the source or chunk"
            raise ValueError(msg)


@dataclass(frozen=True)
class McapStreamIndex:
    """One channel's message locations and complete declared timelines, in recording order."""

    metadata: StreamMetadata
    locations: Sequence[McapMessageLocation]
    time_axes: Mapping[str, str]
    timelines: Mapping[str, npt.NDArray[np.int64]]

    def __post_init__(self) -> None:
        """Retain readonly timelines with one value per message on each declared clock."""
        if not isinstance(self.locations, _MessageLocations):
            object.__setattr__(self, "locations", tuple(self.locations))
        timelines = {}
        for field, clock in self.time_axes.items():
            TimeAxis(field, clock)
            values = self.timelines[field]
            require_1d(field, values, np.int64)
            if len(values) != len(self.locations):
                msg = f"{field} timeline must match message locations"
                raise ValueError(msg)
            timelines[field] = np.array(values, copy=True) if values.flags.writeable else values
            timelines[field].flags.writeable = False
        object.__setattr__(self, "time_axes", MappingProxyType(dict(self.time_axes)))
        object.__setattr__(self, "timelines", MappingProxyType(timelines))

    @property
    def decoder_config(self) -> StreamMetadata:
        """Encoding and schema needed to interpret this channel's packets."""
        return self.metadata

    @cached_property
    def observation_ids(self) -> npt.NDArray[np.int64]:
        """Channel-local message identities in recording order."""
        identities = np.arange(len(self.locations), dtype=np.int64)
        identities.flags.writeable = False
        return identities

    def timestamps_ns(self, time_axis: TimeAxis) -> npt.NDArray[np.int64]:
        """Return a declared measurement or envelope timeline without reading payloads."""
        if self.time_axes.get(time_axis.field) != time_axis.clock:
            msg = f"index does not declare time axis {time_axis}"
            raise ValueError(msg)
        return self.timelines[time_axis.field]


@dataclass(frozen=True)
class McapIndex:
    """Source size, all channel schemas, and measurement indexes for selected channels."""

    source_size: int
    streams: Mapping[int, StreamMetadata]
    stream_indexes: Mapping[int, McapStreamIndex]
    schemas: Mapping[int, Schema] = dataclass_field(default_factory=dict)
    channels: Mapping[int, Channel] = dataclass_field(default_factory=dict)
    chunks: Mapping[int, McapChunk] = dataclass_field(default_factory=dict)
    content_contract: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        """Require consistent channel metadata and possible file and chunk locations."""
        if self.source_size < MAGIC_SIZE or any(key != value.stream_id for key, value in self.streams.items()):
            msg = "MCAP index has invalid source size or channel metadata"
            raise ValueError(msg)
        for channel_id, index in self.stream_indexes.items():
            if self.streams.get(channel_id) != index.metadata:
                msg = f"index metadata disagrees with channel {channel_id}"
                raise ValueError(msg)
            if isinstance(index.locations, _MessageLocations):
                index.locations.validate(self.source_size)
                continue
            for location in index.locations:
                if not MAGIC_SIZE <= location.record_offset <= self.source_size - _RECORD_HEADER.size:
                    msg = f"message location is outside the source: {location}"
                    raise ValueError(msg)
                if location.message_offset is not None and location.message_offset < 0:
                    msg = f"message location has a negative chunk offset: {location}"
                    raise ValueError(msg)
        object.__setattr__(self, "streams", MappingProxyType(dict(self.streams)))
        object.__setattr__(self, "stream_indexes", MappingProxyType(dict(self.stream_indexes)))
        for name in ("schemas", "channels", "chunks"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        if self.content_contract is not None:
            contract = json.loads(json.dumps(dict(self.content_contract), allow_nan=False))
            object.__setattr__(self, "content_contract", contract)
