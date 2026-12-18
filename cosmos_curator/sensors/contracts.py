# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared contracts for composable sensor readers."""

import enum
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt


class VideoIndexCreationMethod(enum.Enum):
    """How packet-level metadata is collected when building a video index.

    ``FROM_HEADER`` reads the stream's index entries parsed from the container
    header (fast), but the entry timestamps are decode timestamps (DTS). For
    B-frame video DTS != PTS, so a header-built index is sorted by DTS and does
    not match the true presentation order — producing wrong decode plans and
    spurious header-vs-demux mismatches. The header index is also trusted only
    when its final indexed packet reaches the stream's declared duration, which
    a classic MP4 or MOV sample table normally does. A fragmented MP4 without a
    ``sidx`` normally passes because libav indexes every fragment at open; one
    with a ``sidx`` normally fails because its open-time index ends early.

    ``FULL_DEMUX`` walks every packet via demux (slow, I/O heavy) and reads each
    packet's PTS, so it is always correct.

    ``AUTO`` (default) reads ``FROM_HEADER`` when it can show the fast path is
    exact (no B-frames, complete duration coverage, and no composition offset in
    a bounded packet prefix). It uses ``FULL_DEMUX`` for reordered or non-MOV/MP4
    streams and refuses a MOV/MP4 header index that ends before the stream.
    """

    FROM_HEADER = "from_header"
    FULL_DEMUX = "full_demux"
    AUTO = "auto"


def _timestamp_ns(name: str, value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer nanosecond timestamp"
        raise TypeError(msg)
    if not np.iinfo(np.int64).min <= value <= np.iinfo(np.int64).max:
        msg = f"{name} must fit signed int64"
        raise ValueError(msg)
    return int(value)


@dataclass(frozen=True)
class TimeAxis:
    """A timestamp field and its declared source clock; no conversion is implied."""

    field: str
    clock: str

    def __post_init__(self) -> None:
        """Require a named field and clock."""
        if not self.field or not self.clock:
            msg = "time axis requires a nonempty field and clock"
            raise ValueError(msg)


def _time_axis_clocks(time_axes: Sequence[TimeAxis]) -> dict[str, str]:
    """Validate declarations and map each timestamp field to its clock."""
    if not all(isinstance(axis, TimeAxis) for axis in time_axes):
        msg = "time_axes must contain TimeAxis objects"
        raise TypeError(msg)
    clocks = {}
    for axis in time_axes:
        if axis.field in clocks:
            msg = f"duplicate time axis field: {axis.field!r}"
            raise ValueError(msg)
        clocks[axis.field] = axis.clock
    return clocks


@dataclass(frozen=True)
class StreamMetadata:
    """Encoding and schema of one logical packet stream."""

    stream_id: int
    name: str
    encoding: str
    schema_name: str = ""
    schema_encoding: str = ""
    schema_data: bytes = b""


@dataclass(frozen=True)
class VideoCodecSetup:
    """Codec configuration supplied by an indexed video stream."""

    codec_name: str
    extradata: bytes
    width: int
    height: int


@dataclass(frozen=True)
class VideoPacketTiming:
    """Codec timing and dependency flags, independent of measurement timestamps."""

    dts_ticks: int
    pts_ticks: int
    time_base: Fraction
    is_keyframe: bool


@dataclass(frozen=True)
class Packet:
    """Encoded payload with stream metadata and envelope timestamps."""

    data: bytes
    metadata: StreamMetadata
    timestamps_ns: Mapping[str, int]
    sequence: int
    identity: int | None = None
    video_timing: VideoPacketTiming | None = None


@dataclass(frozen=True)
class Observation[SampleT]:
    """One decoded source measurement and its available timestamp fields."""

    value: SampleT
    timestamps_ns: Mapping[str, int]


class PacketProducer(Protocol):
    """An encoded stream that can be traversed in recording order."""

    def scan(self) -> Iterator[Packet]:
        """Yield every packet without time filtering or timestamp sorting."""
        ...


class StreamIndex(Protocol):
    """An indexed stream's time mappings, observation identities, and decoder setup."""

    @property
    def time_axes(self) -> Mapping[str, str]:
        """Declared clock for each available timestamp field."""
        ...

    @property
    def decoder_config(self) -> object:
        """Encoding-specific configuration needed to construct a decoder."""
        ...

    @property
    def observation_ids(self) -> npt.NDArray[np.int64]:
        """Stable source identities in logical observation order."""
        ...

    def timestamps_ns(self, time_axis: TimeAxis) -> npt.NDArray[np.int64]:
        """Return the selected timeline in logical observation order."""
        ...


@runtime_checkable
class IndexedPacketProducer(PacketProducer, Protocol):
    """A packet stream with metadata-only selection and indexed reads."""

    @property
    def index(self) -> StreamIndex:
        """The complete index bound to this stream."""
        ...

    def read(self, positions: npt.NDArray[np.int64]) -> Iterator[Packet]:
        """Read packets needed to decode the requested observation positions."""
        ...


class Decoder[SampleT, BatchT](Protocol):
    """Decode source observations and assemble typed batches.

    Measurement batches implement SensorData, including its shared clock and
    timestamp-preservation rules. Packet copies and clock-correlation evidence
    use their own batch contracts; BatchT is intentionally not bound to SensorData.
    """

    @property
    def time_axes(self) -> Mapping[str, str]:
        """Declared clock for each available timestamp field."""
        ...

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[SampleT]]:
        """Yield source observations in their original order, selecting supported message families as needed."""
        ...

    def batch(self, observations: Sequence[Observation[SampleT]], *, time_axis: TimeAxis) -> BatchT:
        """Group supplied observations without sorting, quality filtering, or implicit alignment or clock mapping.

        Measurement outputs retain supplied timestamps and their declared clock;
        absent alignment defaults to sensor time. Representation conversion does
        not replace existing alignment timestamps or relabel unchanged clock values.
        """
        ...


@runtime_checkable
class IndexedDecoder[BatchT](Protocol):
    """Construct a lazy typed batch from selected indexed observations."""

    def decode_indexed(
        self,
        packets: Iterator[Packet],
        *,
        index: StreamIndex,
        positions: npt.NDArray[np.int64],
        time_axis: TimeAxis,
        reference_timestamps_ns: npt.NDArray[np.int64] | None = None,
    ) -> BatchT:
        """Use index metadata immediately and consume encoded packets on demand."""
        ...


@runtime_checkable
class BoundIndexedDecoder[BatchT](Protocol):
    """A decoder bound to its own indexed media source."""

    @property
    def index(self) -> StreamIndex:
        """The index of the stream bound to this decoder."""
        ...

    def decode_positions(
        self,
        positions: npt.NDArray[np.int64],
        *,
        time_axis: TimeAxis,
        reference_timestamps_ns: npt.NDArray[np.int64] | None = None,
    ) -> BatchT:
        """Return the selected observations in the source clock with optional alignment times."""
        ...


class Sampler[BatchT](Protocol):
    """A modality-specific alignment operation over typed source data."""

    def supports(self, policy: object) -> bool:
        """Return whether the requested policy is supported."""
        ...

    def sample(self, source: BatchT, timestamps_ns: npt.NDArray[np.int64], *, policy: object) -> BatchT:
        """Align source observations to the reference timestamps."""
        ...


@runtime_checkable
class IndexedSampler(Protocol):
    """Select supporting observations before payload decoding."""

    def supports(self, policy: object) -> bool:
        """Return whether the requested policy is supported."""
        ...

    def select(
        self,
        timestamps_ns: npt.NDArray[np.int64],
        references_ns: npt.NDArray[np.int64],
        *,
        policy: object,
    ) -> npt.NDArray[np.int64]:
        """Return the source observation position serving each reference timestamp."""
        ...


class TimestampSource(enum.Enum):
    """Which clock a sensor's reported timeline came from.

    ``SENSOR`` -- the recording's own sensor times, supplied by the caller from
    whatever the recorder wrote beside the media. These are what every timing question
    is actually about.

    ``CONTAINER_PTS`` -- the container's presentation timestamps, which reflect sensor time
    only when the file was muxed at a variable frame rate. A constant-frame-rate mux
    discards the sensor times and regenerates them on a fixed grid restarting at ``0``
    per file, so a timeline from this source can be a metronome that says nothing about
    what the hardware did.

    ``CONTAINER_DTS`` -- the container's decode timestamps, read from a stored frame
    index. These carry the same caveat as ``CONTAINER_PTS``. They are also always
    increasing, because decode order is, so the ordering metric cannot report a problem
    against them.

    Reported so a reader can tell these apart, because their timing numbers do not
    mean the same thing and nothing in the numbers themselves gives it away.
    """

    SENSOR = "sensor"
    CONTAINER_PTS = "container_pts"
    CONTAINER_DTS = "container_dts"
