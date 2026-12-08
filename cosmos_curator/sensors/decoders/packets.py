# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve packet payloads without decoding measurement bodies."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from types import MappingProxyType

import numpy as np

from cosmos_curator.sensors.contracts import Observation, Packet, TimeAxis, _time_axis_clocks
from cosmos_curator.sensors.data.packet import PacketData


class PacketDecoder:
    """Expose unchanged packet bytes, optionally validating public protocol integrity."""

    batch_type = PacketData

    def __init__(
        self,
        *,
        time_axes: Sequence[TimeAxis],
        validate_packet: Callable[[bytes], object] | None = None,
    ) -> None:
        """Declare recorder time; validation may inspect framing/CRC but not measurement bodies."""
        self._axes = MappingProxyType(_time_axis_clocks(time_axes))
        if set(self._axes) != {"log_time_ns"}:
            msg = "PacketDecoder requires exactly log_time_ns"
            raise ValueError(msg)
        self._validate = validate_packet

    @property
    def time_axes(self) -> Mapping[str, str]:
        """The packet envelope's recorder clock."""
        return self._axes

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[bytes]]:
        """Yield payload references and envelope times in source order."""
        for packet in packets:
            if self._validate:
                self._validate(packet.data)
            yield Observation(packet.data, packet.timestamps_ns)

    def batch(self, observations: Sequence[Observation[bytes]], *, time_axis: TimeAxis) -> PacketData:
        """Construct SoA columns without inventing measurement timestamps."""
        if self._axes.get(time_axis.field) != time_axis.clock:
            msg = "Packet batch axis disagrees with the decoder"
            raise ValueError(msg)
        return PacketData(
            np.asarray([o.timestamps_ns["log_time_ns"] for o in observations], dtype=np.int64),
            tuple(o.value for o in observations),
            time_axis.clock,
        )
