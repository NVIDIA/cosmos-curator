# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose a decoder with an explicit conversion of its decoded batches."""

from collections.abc import Callable, Iterator, Mapping, Sequence

import numpy as np

from cosmos_curator.sensors.contracts import Decoder, Observation, Packet, TimeAxis


class BatchConversionDecoder[SampleT, SourceT, ResultT]:
    """Convert decoded batches while preserving observation selection.

    The callable must preserve row order, timestamp fields and their clocks.
    It changes the measurement representation; clock mapping is separate.
    """

    def __init__(self, source: Decoder[SampleT, SourceT], conversion: Callable[[SourceT], ResultT]) -> None:
        """Compose existing decoder behavior and a caller-configured batch conversion."""
        self._source = source
        self._conversion = conversion

    @property
    def time_axes(self) -> Mapping[str, str]:
        """Preserve the source decoder's clock declarations."""
        return self._source.time_axes

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[SampleT]]:
        """Delegate observations and iterator ownership to the source decoder."""
        return self._source.decode(packets)

    def batch(self, observations: Sequence[Observation[SampleT]], *, time_axis: TimeAxis) -> ResultT:
        """Apply one conversion to each array batch."""
        source = self._source.batch(observations, time_axis=time_axis)
        result = self._conversion(source)
        if getattr(result, "clock", time_axis.clock) != time_axis.clock:
            msg = "Batch representation transforms must preserve the declared sensor clock"
            raise ValueError(msg)
        for name in ("align_timestamps_ns", "sensor_timestamps_ns"):
            before, after = getattr(source, name, None), getattr(result, name, None)
            if before is None or after is None or not np.array_equal(before, after):
                msg = f"Batch representation transforms must preserve {name}; clock mapping is separate"
                raise ValueError(msg)
        return result
