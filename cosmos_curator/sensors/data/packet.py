# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opaque packet batches, distinct from decoded measurement batches."""

from collections.abc import Iterable

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.data._arrays import as_readonly_view
from cosmos_curator.sensors.data._validation import int64_array, nonempty_str


def _packet_tuple(value: Iterable[bytes]) -> tuple[bytes, ...]:
    """Retain tuple inputs and borrow immutable packet payloads."""
    return tuple(value)


def _packet_lengths(instance: "PacketData", _attribute: object, value: tuple[bytes, ...]) -> None:
    """Require one recorder timestamp for each packet payload."""
    if len(value) != len(instance.log_time_ns):
        msg = "PacketData.data must match log_time_ns in length"
        raise ValueError(msg)


@attrs.define(hash=False, frozen=True)
class PacketData:
    """Original packet bytes and recorder log_time_ns in one declared clock.

    Immutable payload tuples retain the original bytes without copying them.
    Rows preserve source order, including duplicate and decreasing recorder readings.
    The batch has no measurement-event or alignment timestamp fields.
    """

    __hash__ = None  # type: ignore[assignment]

    log_time_ns: npt.NDArray[np.int64] = attrs.field(converter=as_readonly_view, validator=int64_array)
    data: tuple[bytes, ...] = attrs.field(
        converter=_packet_tuple,
        validator=attrs.validators.and_(
            attrs.validators.deep_iterable(
                member_validator=attrs.validators.instance_of(bytes),
                iterable_validator=attrs.validators.instance_of(tuple),
            ),
            _packet_lengths,
        ),
    )
    clock: str = attrs.field(validator=nonempty_str)

    def __len__(self) -> int:
        """Return the number of packets."""
        return len(self.data)
