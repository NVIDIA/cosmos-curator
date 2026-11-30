# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source reads and aligned sampling over composable packet decoders."""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.calibration.binding import batch_extrinsics, bind_extrinsics
from cosmos_curator.sensors.calibration.pose import NCoreEdge, validate_static_edge
from cosmos_curator.sensors.contracts import (
    Decoder,
    IndexedDecoder,
    IndexedPacketProducer,
    IndexedSampler,
    Observation,
    PacketProducer,
    Sampler,
    TimeAxis,
    _timestamp_ns,
)
from cosmos_curator.sensors.data._validation import require_strictly_increasing
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sampling.window import window_positions


class Sensor[SampleT, BatchT]:
    """Read typed source measurements or sample them on an explicit time axis."""

    def __init__(
        self,
        *,
        packets: PacketProducer,
        decoder: Decoder[SampleT, BatchT] | IndexedDecoder[BatchT],
        time_axis: TimeAxis,
        sampler: Sampler[BatchT] | IndexedSampler | None = None,
        extrinsics: NCoreEdge | None = None,
    ) -> None:
        """Bind a producer, decoder, clock, sampling policy, and optional mounting.

        Extrinsics is caller-selected metadata carried on emitted batches.
        Reading and sampling do not numerically transform the measurements.
        """
        if isinstance(packets, IndexedPacketProducer):
            axes = packets.index.time_axes
        else:
            if isinstance(decoder, IndexedDecoder):
                msg = "indexed decoding requires an indexed packet producer"
                raise TypeError(msg)
            axes = decoder.time_axes
        if axes.get(time_axis.field) != time_axis.clock:
            msg = f"stream does not declare time axis {time_axis.field!r} on clock {time_axis.clock!r}"
            raise ValueError(msg)
        if not isinstance(decoder, IndexedDecoder) and decoder.time_axes.get(time_axis.field) != time_axis.clock:
            msg = f"decoder does not declare time axis {time_axis}"
            raise ValueError(msg)
        self._packets = packets
        self._decoder = decoder
        self._time_axis = time_axis
        self._sampler = sampler
        self._extrinsics = validate_static_edge(extrinsics)

    @property
    def extrinsics(self) -> NCoreEdge | None:
        """Return the caller-selected mounting."""
        return self._extrinsics

    def _decoded_batch(self, decoder: Decoder[SampleT, BatchT], observations: Sequence[Observation[SampleT]]) -> BatchT:
        return bind_extrinsics(decoder.batch(observations, time_axis=self._time_axis), self._extrinsics)

    @property
    def time_axis(self) -> TimeAxis:
        """The selected timestamp field and its declared clock."""
        return self._time_axis

    def _source(
        self, positions: npt.NDArray[np.int64] | None = None
    ) -> tuple[list[Observation[SampleT]], npt.NDArray[np.int64]]:
        decoder = self._decoder
        if isinstance(decoder, IndexedDecoder):
            msg = "indexed decoding selects observations before reading source packets"
            raise TypeError(msg)
        # shortcut: unindexed sources materialize the stream; supply a measurement index for bounded reads.
        observations: list[Observation[SampleT]] = []
        timestamps: list[int] = []
        with ExitStack() as resources:
            if positions is None:
                packets = self._packets.scan()
            else:
                assert isinstance(self._packets, IndexedPacketProducer)
                packets = self._packets.read(positions)
            if close := getattr(packets, "close", None):
                resources.callback(close)
            decoded = decoder.decode(packets)
            if close := getattr(decoded, "close", None):
                resources.callback(close)
            for observation in decoded:
                if self._time_axis.field not in observation.timestamps_ns:
                    msg = f"observation has no {self._time_axis.field!r} timestamp"
                    raise ValueError(msg)
                timestamps.append(
                    _timestamp_ns(self._time_axis.field, observation.timestamps_ns[self._time_axis.field])
                )
                observations.append(observation)
        values = np.asarray(timestamps, dtype=np.int64)
        if positions is not None:
            expected = self._timestamps()[positions]
            if not np.array_equal(values, expected):
                msg = "decoded observation timestamps do not match the measurement index"
                raise ValueError(msg)
        values.flags.writeable = False
        return observations, values

    def _timestamps(self) -> npt.NDArray[np.int64]:
        if isinstance(self._packets, IndexedPacketProducer):
            return self._packets.index.timestamps_ns(self._time_axis)
        return self._source()[1]

    def _indexed_batch(
        self, positions: npt.NDArray[np.int64], references_ns: npt.NDArray[np.int64] | None = None
    ) -> BatchT:
        if not isinstance(self._packets, IndexedPacketProducer):
            msg = "indexed reads require an indexed packet producer"
            raise TypeError(msg)
        if not isinstance(self._decoder, IndexedDecoder):
            observations, _ = self._source(positions)
            return self._decoded_batch(self._decoder, observations)
        batch = self._decoder.decode_indexed(
            self._packets.read(positions),
            index=self._packets.index,
            positions=positions,
            time_axis=self._time_axis,
            reference_timestamps_ns=references_ns,
        )
        return bind_extrinsics(batch, self._extrinsics)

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

    def read(self, start_ns: int, exclusive_end_ns: int) -> Iterator[BatchT]:
        """Yield source observations in the half-open interval."""
        start_ns = _timestamp_ns("start_ns", start_ns)
        exclusive_end_ns = _timestamp_ns("exclusive_end_ns", exclusive_end_ns)
        if exclusive_end_ns < start_ns:
            msg = "exclusive_end_ns must be at least start_ns"
            raise ValueError(msg)
        if isinstance(self._packets, IndexedPacketProducer):
            timestamps = self._timestamps()
            observations = None
        else:
            observations, timestamps = self._source()
        positions = window_positions(timestamps, start_ns, exclusive_end_ns)
        if len(positions):
            if isinstance(self._packets, IndexedPacketProducer):
                yield self._indexed_batch(positions)
            else:
                assert observations is not None
                assert not isinstance(self._decoder, IndexedDecoder)
                yield self._decoded_batch(self._decoder, [observations[int(index)] for index in positions])

    def supports_sampling_policy(self, policy: object) -> bool:
        """Report whether an aligned operation is configured for this policy."""
        return self._sampler is not None and self._sampler.supports(policy)

    def sample(self, spec: SamplingSpec, *, policy: object) -> Iterator[BatchT]:
        """Align source measurements to each requested reference window."""
        sampler = self._sampler
        if sampler is None or not sampler.supports(policy):
            msg = f"sensor does not support sampling policy {type(policy).__name__}"
            raise TypeError(msg)
        if isinstance(self._decoder, IndexedDecoder):
            if not isinstance(sampler, IndexedSampler):
                msg = "indexed sampling requires an index selection operation"
                raise TypeError(msg)
            timestamps = self._timestamps()
            for window in spec.grid:
                positions = sampler.select(timestamps, window.timestamps_ns, policy=policy)
                yield self._indexed_batch(positions, window.timestamps_ns)
            return
        if isinstance(sampler, IndexedSampler):
            msg = "index selection requires an indexed decoder"
            raise TypeError(msg)
        if isinstance(self._packets, IndexedPacketProducer):
            timestamps = self._timestamps()
            require_strictly_increasing("source.align_timestamps_ns", timestamps)
            for window in spec.grid:
                positions = (
                    window_positions(
                        timestamps, int(window.timestamps_ns[0]), int(window.timestamps_ns[-1]), include_brackets=True
                    )
                    if len(window.timestamps_ns)
                    else np.empty(0, dtype=np.int64)
                )
                source = self._indexed_batch(positions)
                mounting = batch_extrinsics(source)
                yield bind_extrinsics(sampler.sample(source, window.timestamps_ns, policy=policy), mounting)
            return
        observations, _ = self._source()
        source = self._decoded_batch(self._decoder, observations)
        mounting = batch_extrinsics(source)
        for window in spec.grid:
            yield bind_extrinsics(sampler.sample(source, window.timestamps_ns, policy=policy), mounting)
