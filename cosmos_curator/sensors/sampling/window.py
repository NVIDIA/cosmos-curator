# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Half-open interval selection and internal sampling support."""

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.contracts import _timestamp_ns
from cosmos_curator.sensors.data._validation import require_1d


def window_positions(
    timestamps: npt.NDArray[np.int64], start_ns: int, exclusive_end_ns: int, *, include_brackets: bool = False
) -> npt.NDArray[np.int64]:
    """Select a half-open interval and optional nearest outside neighbors, in source order.

    Tied neighbors use the first source position. Missing neighbors are omitted.
    """
    require_1d("timestamps", timestamps, np.int64)
    start_ns = _timestamp_ns("start_ns", start_ns)
    exclusive_end_ns = _timestamp_ns("exclusive_end_ns", exclusive_end_ns)
    if exclusive_end_ns < start_ns:
        msg = "exclusive_end_ns must be at least start_ns"
        raise ValueError(msg)
    selected = (timestamps >= start_ns) & (timestamps < exclusive_end_ns)
    if include_brackets:
        before = np.flatnonzero(timestamps < start_ns)
        after = np.flatnonzero(timestamps >= exclusive_end_ns)
        if len(before):
            selected[before[np.argmax(timestamps[before])]] = True
        if len(after):
            selected[after[np.argmin(timestamps[after])]] = True
    return np.flatnonzero(selected).astype(np.int64)
