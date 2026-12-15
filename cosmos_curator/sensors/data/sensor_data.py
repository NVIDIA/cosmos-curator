# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Base sensor data structures for cosmos_curator.sensors package."""

from typing import Protocol

import numpy as np
import numpy.typing as npt


class SensorData(Protocol):
    """Minimum interface for decoded measurement batches.

    The two timestamp arrays are matching 1-D int64 columns in nanoseconds.
    ``clock`` is their shared nonempty identity, not a timestamp conversion.
    Additional measurement timestamp arrays use that clock too.

    Reads preserve supplied ``align_timestamps_ns`` and use
    ``sensor_timestamps_ns`` when alignment is absent. Unit and coordinate
    conversions preserve both arrays, their clock, row count and row order.
    Sampling selects using sensor times and replaces alignment values with
    the requested reference grid; explicit clock mapping converts the
    applicable timestamp arrays and updates ``clock``.

    Measurement batches preserve duplicate and decreasing timestamps. Operations
    that require ordered timestamps validate that precondition themselves.
    Array ownership and lazy-data lifetimes are specified by each concrete type.
    PacketData and multi-clock correlation evidence have separate contracts.

    Attributes:
        clock: identity shared with ``TimeAxis.clock`` and clock-map endpoints.
        align_timestamps_ns: 1-D alignment timeline (ns) each row is aligned to;
            same length as ``sensor_timestamps_ns``
        sensor_timestamps_ns: 1-D measurement times (ns); may differ from
            ``align_timestamps_ns`` due to resampling/grid alignment

    """

    clock: str
    align_timestamps_ns: npt.NDArray[np.int64]
    sensor_timestamps_ns: npt.NDArray[np.int64]
