# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Base sensor data structures for cosmos_curator.sensors package."""

from typing import Protocol

import numpy as np
import numpy.typing as npt


class SensorData(Protocol):
    """Minimum interface for all sensor data structures.

    All timestamp arrays use ``clock``. Reads preserve supplied alignment times,
    defaulting to sensor times when alignment is absent. Sampling selects using
    sensor times and replaces alignment values with the requested reference grid.

    Measurement batches preserve duplicate and decreasing timestamps. Operations
    that require ordered timestamps validate that precondition themselves.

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
