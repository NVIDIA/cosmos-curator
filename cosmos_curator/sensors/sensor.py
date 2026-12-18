# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source reads and aligned sampling over composable sensor decoders."""

from collections.abc import Generator, Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass
from typing import Literal, cast, overload

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.calibration.binding import batch_extrinsics, bind_extrinsics
from cosmos_curator.sensors.calibration.pose import NCoreEdge, validate_static_edge
from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.contracts import (
    BoundIndexedDecoder,
    Decoder,
    IndexedDecoder,
    IndexedPacketProducer,
    IndexedSampler,
    Observation,
    PacketProducer,
    Sampler,
    StreamIndex,
    TimeAxis,
    _timestamp_ns,
)
from cosmos_curator.sensors.data._validation import require_strictly_increasing
from cosmos_curator.sensors.data.clock_mapping import map_batch_clock
from cosmos_curator.sensors.data.packet import PacketData
from cosmos_curator.sensors.data.sensor_data import SensorData
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sampling.window import window_positions


@dataclass(frozen=True)
class _IndexedDecoderAdapter[BatchT]:
    packets: IndexedPacketProducer
    decoder: IndexedDecoder[BatchT]

    @property
    def index(self) -> StreamIndex:
        return self.packets.index

    def decode_positions(
        self,
        positions: npt.NDArray[np.int64],
        *,
        time_axis: TimeAxis,
        reference_timestamps_ns: npt.NDArray[np.int64] | None = None,
    ) -> BatchT:
        return self.decoder.decode_indexed(
            self.packets.read(positions),
            index=self.index,
            positions=positions,
            time_axis=time_axis,
            reference_timestamps_ns=reference_timestamps_ns,
        )


class Sensor[SampleT, BatchT]:
    """Read or sample typed measurements on a declared, optionally mapped timeline.

    time_axis selects the native field. clock_mapping creates a bounded view on
    its destination clock without changing source packets or native data fields.
    Measurements outside the permitted mapping interval raise by default. Explicit
    coverage="supported_interval" omits them and reports the count. Unsupported
    requested times and per-point conversions raise. Sampling uses destination
    times and tolerances. Inputs and lazy camera buffers retain their ownership.
    """

    @overload
    def __init__(
        self,
        *,
        decoder: Decoder[SampleT, BatchT] | IndexedDecoder[BatchT],
        time_axis: TimeAxis,
        packets: PacketProducer,
        sampler: Sampler[BatchT] | IndexedSampler | None = None,
        extrinsics: NCoreEdge | None = None,
        clock_mapping: ClockMapping | None = None,
        coverage: Literal["require_full", "supported_interval"] = "require_full",
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        decoder: BoundIndexedDecoder[BatchT],
        time_axis: TimeAxis,
        packets: None = None,
        sampler: Sampler[BatchT] | IndexedSampler | None = None,
        extrinsics: NCoreEdge | None = None,
        clock_mapping: ClockMapping | None = None,
        coverage: Literal["require_full", "supported_interval"] = "require_full",
    ) -> None: ...

    def __init__(  # noqa: PLR0913 -- independent composition and clock-coverage settings.
        self,
        *,
        decoder: Decoder[SampleT, BatchT] | IndexedDecoder[BatchT] | BoundIndexedDecoder[BatchT],
        time_axis: TimeAxis,
        packets: PacketProducer | None = None,
        sampler: Sampler[BatchT] | IndexedSampler | None = None,
        extrinsics: NCoreEdge | None = None,
        clock_mapping: ClockMapping | None = None,
        coverage: Literal["require_full", "supported_interval"] = "require_full",
    ) -> None:
        """Bind a decoder to a clock and an optional sampling policy.

        Supply packets unless the decoder implements BoundIndexedDecoder and reads its own media.
        Extrinsics is caller-selected metadata carried on emitted batches.
        Reading and sampling do not numerically transform the measurements.
        """
        self._decoder: Decoder[SampleT, BatchT] | BoundIndexedDecoder[BatchT]
        self._packets: PacketProducer | None = None
        if isinstance(decoder, BoundIndexedDecoder):
            if packets is not None:
                msg = "omit packets when the decoder provides its own source"
                raise TypeError(msg)
            self._decoder = decoder
        elif packets is None:
            msg = "packets are required for packet-based reads"
            raise TypeError(msg)
        elif isinstance(decoder, IndexedDecoder):
            if not isinstance(packets, IndexedPacketProducer):
                msg = "indexed decoding requires a stream index"
                raise TypeError(msg)
            self._decoder = _IndexedDecoderAdapter(packets, decoder)
        else:
            self._packets = packets
            self._decoder = decoder
        self._validate_time_axis(time_axis)
        if coverage not in {"require_full", "supported_interval"}:
            msg = "Unknown clock coverage policy"
            raise ValueError(msg)
        if getattr(decoder, "batch_type", None) is PacketData and (
            clock_mapping is not None or sampler is not None or extrinsics is not None
        ):
            msg = "Packet batches do not support clock mapping, resampling, or extrinsics"
            raise ValueError(msg)
        self._coverage = coverage
        self.omitted_observations = 0
        if clock_mapping is not None and clock_mapping.source_clock != time_axis.clock:
            msg = "clock mapping source must match the selected source time axis"
            raise ValueError(msg)
        self._source_time_axis = time_axis
        self._clock_mapping = clock_mapping
        self._time_axis = (
            time_axis if clock_mapping is None else TimeAxis("align_timestamps_ns", clock_mapping.target_clock)
        )
        self._sampler = sampler
        self._extrinsics = validate_static_edge(extrinsics)
        self._mapped_positions: dict[TimeAxis, npt.NDArray[np.int64]] = {}

    @property
    def extrinsics(self) -> NCoreEdge | None:
        """Return the caller-selected mounting."""
        return self._extrinsics

    @property
    def time_axis(self) -> TimeAxis:
        """The effective alignment axis, in the destination clock when mapped."""
        return self._time_axis

    @property
    def source_time_axis(self) -> TimeAxis:
        """The original selected field and clock, retained after mapping."""
        return self._source_time_axis

    @property
    def index(self) -> StreamIndex | None:
        """Return the stream index when the sensor has one."""
        if isinstance(self._decoder, BoundIndexedDecoder):
            return self._decoder.index
        return self._packets.index if isinstance(self._packets, IndexedPacketProducer) else None

    def _validate_time_axis(self, time_axis: TimeAxis) -> None:
        index = self.index
        decoder = self._decoder
        if index is not None and index.time_axes.get(time_axis.field) != time_axis.clock:
            msg = f"stream does not declare time axis {time_axis.field!r} on clock {time_axis.clock!r}"
            raise ValueError(msg)
        if isinstance(decoder, BoundIndexedDecoder):
            if index is None:
                msg = "indexed decoding requires a stream index"
                raise TypeError(msg)
        elif decoder.time_axes.get(time_axis.field) != time_axis.clock:
            msg = f"decoder does not declare time axis {time_axis}"
            raise ValueError(msg)

    def _map_times(self, timestamps: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        if self._clock_mapping is None:
            return timestamps
        return self._clock_mapping.map(timestamps)

    def _map_batch(self, source: BatchT, references_ns: npt.NDArray[np.int64] | None = None) -> BatchT:
        source = bind_extrinsics(source, self._extrinsics)
        if isinstance(source, PacketData):
            if self._clock_mapping is not None or references_ns is not None:
                msg = "Packet batch mapping and resampling are unsupported"
                raise ValueError(msg)
            if source.clock != self._source_time_axis.clock:
                msg = "Packet batch clock disagrees with the recorder timeline"
                raise ValueError(msg)
            return source
        clock = getattr(source, "clock", None)
        if clock is not None:
            clocked = cast("SensorData", source)
            if clock != self._source_time_axis.clock:
                msg = "decoded batch clock disagrees with the selected measurement timeline"
                raise ValueError(msg)
            if (
                references_ns is not None
                and self._clock_mapping is None
                and not np.array_equal(clocked.align_timestamps_ns, references_ns)
            ):
                msg = "Sampled batches must retain the requested alignment timestamps"
                raise ValueError(msg)
        if self._clock_mapping is None:
            return source
        return map_batch_clock(
            source,
            self._clock_mapping,
            source_time_axis=self._source_time_axis,
            reference_timestamps_ns=references_ns,
        )

    def _supported(self, timestamps: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
        if self._clock_mapping is None:
            return np.ones(timestamps.shape, dtype=np.bool_)
        low, high = self._clock_mapping.source_support_ns
        selected = (timestamps >= low) & (timestamps <= high)
        if self._coverage == "require_full" and not selected.all():
            msg = "Measurements exceed clock mapping support; require_full forbids omissions"
            raise ValueError(msg)
        return selected

    def _source_positions(self, time_axis: TimeAxis | None = None) -> npt.NDArray[np.int64]:
        index = self.index
        assert index is not None
        axis = time_axis or self._source_time_axis
        native = index.timestamps_ns(axis)
        if axis not in self._mapped_positions:
            self._mapped_positions[axis] = np.flatnonzero(self._supported(native))
        self.omitted_observations = len(native) - len(self._mapped_positions[axis])
        return self._mapped_positions[axis]

    def _require_query_support(self, timestamps: npt.NDArray[np.int64]) -> None:
        if self._clock_mapping is not None and timestamps.size:
            low, high = self._clock_mapping.target_support_ns
            if np.any((timestamps < low) | (timestamps > high)):
                msg = f"Query exceeds clock mapping support [{low}, {high}] ns"
                raise ValueError(msg)

    def _native_positions(
        self, positions: npt.NDArray[np.int64], time_axis: TimeAxis | None = None
    ) -> npt.NDArray[np.int64]:
        return positions if self._clock_mapping is None else self._source_positions(time_axis)[positions]

    def _observations(
        self, positions: npt.NDArray[np.int64] | None = None, *, time_axis: TimeAxis | None = None
    ) -> Generator[Observation[SampleT]]:
        decoder = self._decoder
        if isinstance(decoder, BoundIndexedDecoder):
            msg = "indexed decoding selects observations before reading source packets"
            raise TypeError(msg)
        assert self._packets is not None
        expected = None
        axis = time_axis or self._source_time_axis
        count = 0
        with ExitStack() as resources:
            if positions is None:
                packets = self._packets.scan()
            else:
                assert isinstance(self._packets, IndexedPacketProducer)
                positions = self._native_positions(positions, axis)
                expected = self._packets.index.timestamps_ns(axis)[positions]
                packets = self._packets.read(positions)
            if close := getattr(packets, "close", None):
                resources.callback(close)
            decoded = decoder.decode(packets)
            if close := getattr(decoded, "close", None):
                resources.callback(close)
            for observation in decoded:
                if axis.field not in observation.timestamps_ns:
                    msg = f"observation has no {axis.field!r} timestamp"
                    raise ValueError(msg)
                timestamp = _timestamp_ns(axis.field, observation.timestamps_ns[axis.field])
                if expected is not None and (count >= len(expected) or timestamp != expected[count]):
                    msg = "decoded observation timestamps do not match the measurement index"
                    raise ValueError(msg)
                count += 1
                yield observation
            if expected is not None and count != len(expected):
                msg = "decoded observation timestamps do not match the measurement index"
                raise ValueError(msg)

    def _source(
        self, positions: npt.NDArray[np.int64] | None = None, *, time_axis: TimeAxis | None = None
    ) -> tuple[list[Observation[SampleT]], npt.NDArray[np.int64]]:
        # shortcut: interval reads materialize unindexed sources; use iter_batches for sequential processing.
        axis = time_axis or self._source_time_axis
        observations = list(self._observations(positions, time_axis=axis))
        values = np.asarray([item.timestamps_ns[axis.field] for item in observations], dtype=np.int64)
        if self._clock_mapping is not None:
            selected = np.flatnonzero(self._supported(values))
            if positions is None:
                self.omitted_observations = len(values) - len(selected)
            observations = [observations[int(i)] for i in selected]
            values = values[selected]
        values = self._map_times(values)
        values.flags.writeable = False
        return observations, values

    def _stream_observations(self) -> Generator[Observation[SampleT]]:
        """Restrict mapped views to their support without changing observation order."""
        positions = None
        if isinstance(self._packets, IndexedPacketProducer):
            positions = np.arange(len(self._timestamps()), dtype=np.int64)
        with closing(self._observations(positions)) as observations:
            if self._clock_mapping is None:
                yield from observations
                return
            low, high = self._clock_mapping.source_support_ns
            for observation in observations:
                timestamp = observation.timestamps_ns[self._source_time_axis.field]
                if not low <= timestamp <= high:
                    if self._coverage == "require_full":
                        msg = "Measurements exceed clock mapping support; require_full forbids omissions"
                        raise ValueError(msg)
                    self.omitted_observations += 1
                    continue
                yield observation

    def iter_batches(self, batch_size: int = 1) -> Generator[BatchT]:
        """Yield sequential batches of at most batch_size decoded observations.

        Observations remain complete and follow source order. Memory includes the
        current batch and decoder state; one observation may itself be large.
        Close this iterator when stopping early to release its active decoder and
        packet iterators. The caller continues to own the container/input file.
        Lazy indexed batches retain their existing frame-iterator ownership.
        Duplicate and decreasing timestamps are preserved within and across batches.
        Operations such as nearest selection and interpolation validate their own
        timestamp-order requirements.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            msg = "batch_size must be an integer"
            raise TypeError(msg)
        if batch_size <= 0:
            msg = "batch_size must be positive"
            raise ValueError(msg)
        self.omitted_observations = 0
        if isinstance(self._decoder, BoundIndexedDecoder):
            timestamps = self._timestamps()
            for start in range(0, len(timestamps), batch_size):
                positions = np.arange(start, min(start + batch_size, len(timestamps)), dtype=np.int64)
                yield self._indexed_batch(positions)
            return
        with ExitStack() as resources:
            observations = self._stream_observations()
            resources.callback(observations.close)
            batch: list[Observation[SampleT]] = []
            for observation in observations:
                batch.append(observation)
                if len(batch) == batch_size:
                    yield self._map_batch(self._decoder.batch(batch, time_axis=self._source_time_axis))
                    batch = []
            if batch:
                yield self._map_batch(self._decoder.batch(batch, time_axis=self._source_time_axis))

    def _timestamps(self, time_axis: TimeAxis | None = None) -> npt.NDArray[np.int64]:
        axis = time_axis or self._source_time_axis
        index = self.index
        if index is not None:
            native = index.timestamps_ns(axis)
            return native if self._clock_mapping is None else self._map_times(native[self._source_positions(axis)])
        return self._source(time_axis=axis)[1]

    def _indexed_batch(
        self,
        positions: npt.NDArray[np.int64],
        references_ns: npt.NDArray[np.int64] | None = None,
        *,
        time_axis: TimeAxis | None = None,
    ) -> BatchT:
        if self.index is None:
            msg = "indexed reads require a stream index"
            raise TypeError(msg)
        decoder = self._decoder
        if not isinstance(decoder, BoundIndexedDecoder):
            axis = time_axis or self._source_time_axis
            observations, _ = self._source(positions, time_axis=axis)
            return self._map_batch(decoder.batch(observations, time_axis=axis), references_ns)
        source = decoder.decode_positions(
            self._native_positions(positions),
            time_axis=self._source_time_axis,
            reference_timestamps_ns=references_ns if self._clock_mapping is None else None,
        )
        return self._map_batch(source, references_ns)

    @property
    def start_ns(self) -> int:
        """Earliest source observation on the selected axis."""
        timestamps = self._timestamps()
        if not len(timestamps):
            msg = "sensor has no observations"
            raise ValueError(msg)
        return int(timestamps.min())

    @property
    def end_ns(self) -> int:
        """Latest source observation on the selected axis, inclusive."""
        timestamps = self._timestamps()
        if not len(timestamps):
            msg = "sensor has no observations"
            raise ValueError(msg)
        return int(timestamps.max())

    def stream_timestamps(self, batch_size: int = 0) -> Iterator[npt.NDArray[np.int64]]:
        """Yield source timestamps in logical observation order."""
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            msg = "batch_size must be an integer"
            raise TypeError(msg)
        if batch_size < 0:
            msg = "batch_size must be nonnegative"
            raise ValueError(msg)
        timestamps = self._timestamps()
        for start in range(0, len(timestamps), batch_size or max(1, len(timestamps))):
            yield timestamps[start : start + batch_size] if batch_size else timestamps

    def read(self, start_ns: int, exclusive_end_ns: int) -> Generator[BatchT]:
        """Yield source observations in the half-open interval."""
        self.omitted_observations = 0
        start_ns = _timestamp_ns("start_ns", start_ns)
        exclusive_end_ns = _timestamp_ns("exclusive_end_ns", exclusive_end_ns)
        if exclusive_end_ns < start_ns:
            msg = "exclusive_end_ns must be at least start_ns"
            raise ValueError(msg)
        if exclusive_end_ns > start_ns:
            self._require_query_support(np.array([start_ns, exclusive_end_ns - 1], dtype=np.int64))
        if self.index is not None:
            timestamps = self._timestamps()
            observations = None
        else:
            observations, timestamps = self._source()
        positions = window_positions(timestamps, start_ns, exclusive_end_ns)
        if len(positions):
            if observations is None:
                yield self._indexed_batch(positions)
            else:
                assert not isinstance(self._decoder, BoundIndexedDecoder)
                yield self._map_batch(
                    self._decoder.batch(
                        [observations[int(index)] for index in positions], time_axis=self._source_time_axis
                    )
                )

    def supports_sampling_policy(self, policy: object) -> bool:
        """Report whether an aligned operation is configured for this policy."""
        return self._sampler is not None and self._sampler.supports(policy)

    def sample(self, spec: SamplingSpec, *, policy: object) -> Generator[BatchT]:
        """Align source measurements to each requested reference window."""
        self.omitted_observations = 0
        sampler = self._sampler
        if sampler is None or not sampler.supports(policy):
            msg = f"sensor does not support sampling policy {type(policy).__name__}"
            raise TypeError(msg)
        if isinstance(self._decoder, BoundIndexedDecoder):
            if not isinstance(sampler, IndexedSampler):
                msg = "indexed sampling requires an index selection operation"
                raise TypeError(msg)
            timestamps = self._timestamps()
            for window in spec.grid:
                self._require_query_support(window.timestamps_ns)
                positions = sampler.select(timestamps, window.timestamps_ns, policy=policy)
                yield self._indexed_batch(positions, window.timestamps_ns)
            return
        if isinstance(sampler, IndexedSampler):
            msg = "index selection requires an indexed decoder"
            raise TypeError(msg)
        measurement_axis = TimeAxis("sensor_timestamp_ns", self._source_time_axis.clock)
        if isinstance(self._packets, IndexedPacketProducer):
            timestamps = self._timestamps(measurement_axis)
            require_strictly_increasing("source.sensor_timestamps_ns", timestamps)
            for window in spec.grid:
                self._require_query_support(window.timestamps_ns)
                positions = (
                    window_positions(
                        timestamps, int(window.timestamps_ns[0]), int(window.timestamps_ns[-1]), include_brackets=True
                    )
                    if len(window.timestamps_ns)
                    else np.empty(0, dtype=np.int64)
                )
                source = self._indexed_batch(
                    positions,
                    timestamps[positions] if self._clock_mapping is not None else None,
                    time_axis=measurement_axis,
                )
                mounting = batch_extrinsics(source)
                yield bind_extrinsics(sampler.sample(source, window.timestamps_ns, policy=policy), mounting)
            return
        observations, timestamps = self._source(time_axis=measurement_axis)
        source = self._map_batch(
            self._decoder.batch(observations, time_axis=measurement_axis),
            timestamps if self._clock_mapping is not None else None,
        )
        for window in spec.grid:
            self._require_query_support(window.timestamps_ns)
            yield bind_extrinsics(sampler.sample(source, window.timestamps_ns, policy=policy), batch_extrinsics(source))
