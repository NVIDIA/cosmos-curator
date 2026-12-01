# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Base sensor data structures for cosmos_curator.sensors package."""

from typing import Protocol

import numpy as np
import numpy.typing as npt


class SensorData(Protocol):
    """Minimum interface for all sensor data structures.

    Measurement batches preserve timestamp duplicates and resets. Operations that
    require ordered timestamps validate that precondition themselves.

    Attributes:
        align_timestamps_ns: 1-D alignment timeline (ns) each row is aligned to;
            same length as ``sensor_timestamps_ns``
        sensor_timestamps_ns: 1-D sensor-reported times (ns); may differ from
            ``align_timestamps_ns`` due to resampling/grid alignment

    """

    align_timestamps_ns: npt.NDArray[np.int64]
    sensor_timestamps_ns: npt.NDArray[np.int64]
