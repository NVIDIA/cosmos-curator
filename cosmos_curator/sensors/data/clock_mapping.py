# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert supported measurement batches into a single declared clock."""

from collections.abc import Generator
from contextlib import closing
from typing import Any, cast

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.camera import CameraData, CameraFrame
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData


def map_batch_clock[BatchT](
    source: BatchT,
    mapping: ClockMapping,
    *,
    source_time_axis: TimeAxis,
    reference_timestamps_ns: npt.NDArray[np.int64] | None = None,
) -> BatchT:
    """Map measurement times, mapping alignment times unless target-clock references are supplied."""
    if source_time_axis.clock != mapping.source_clock:
        msg = "batch source clock does not match clock mapping"
        raise ValueError(msg)
    if not isinstance(source, (CameraData, EgoTrajectory, GpsData, ImuData)):
        msg = f"Clock mapping is not implemented for {type(source).__name__}"
        raise TypeError(msg)
    if source.clock != mapping.source_clock:
        msg = "batch clock does not match clock mapping source clock"
        raise ValueError(msg)
    times = mapping.map(source.sensor_timestamps_ns)
    references = mapping.map(source.align_timestamps_ns) if reference_timestamps_ns is None else reference_timestamps_ns
    if references.shape != times.shape:
        msg = "reference timestamps must match source observations"
        raise ValueError(msg)
    result: object
    if isinstance(source, (EgoTrajectory, GpsData, ImuData)):
        extra: dict[str, Any] = {}
        brackets = getattr(source, "source_bracket_timestamps_ns", None)
        if brackets is not None:
            extra["source_bracket_timestamps_ns"] = mapping.map(brackets)
        result = attrs.evolve(
            source,
            **extra,
            clock=mapping.target_clock,
            align_timestamps_ns=references,
            sensor_timestamps_ns=times,
        )
    else:

        def frames() -> Generator[CameraFrame]:
            with closing(source.frames()) as source_frames:
                for row, (_, _, pixels) in enumerate(source_frames):
                    yield int(references[row]), int(times[row]), pixels

        result = CameraData(references, times, frames(), clock=mapping.target_clock, extrinsics=source.extrinsics)
    return cast("BatchT", result)
