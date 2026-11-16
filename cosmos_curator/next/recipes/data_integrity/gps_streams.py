# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Measure a GPS recording with the data-integrity engine.

A GPS stream is one MCAP topic of ``foxglove.LocationFix`` messages, measured on the
timestamp inside each message (the receiver's clock) in recorded order. A
``multimodal_split`` clip is refused: its timestamps are the clip's resampling grid.
"""

import io
import time
from collections.abc import Iterable, Iterator
from fractions import Fraction

import numpy as np
import numpy.typing as npt

from cosmos_curator.core.sensors.data.gps_data import GpsData
from cosmos_curator.core.sensors.data_integrity.engine import run_metrics
from cosmos_curator.core.sensors.data_integrity.instruments import GPS_INSTRUMENTS, Thresholds
from cosmos_curator.core.sensors.data_integrity.results import CheckResult, ResolvedConfig, VideoInfo
from cosmos_curator.core.sensors.sensors.gps_sensor import (
    FOXGLOVE_LOCATION_FIX_MAPPING_PATH,
    FOXGLOVE_LOCATION_FIX_SCHEMA_NAME,
    RESAMPLED_FIX_SAMPLING_KEY,
    GpsSensor,
)
from cosmos_curator.core.sensors.types.types import DataSource, TimestampSource
from cosmos_curator.core.sensors.utils.mcap import McapProtobufMessageResolver, McapTopicAccessor
from cosmos_curator.next.recipes.data_integrity.config import GpsConfig

#: Fixes decoded per batch; only each batch's timestamps outlive it.
_READ_BATCH_SIZE = 4096


def _resampled_fix_sampling(source: DataSource, topic: str) -> str | None:
    """Return the resampling tag on the topic's first fix, or ``None``; a stream's position is restored."""
    start = source.tell() if isinstance(source, io.BufferedIOBase) else None
    accessor = McapTopicAccessor(source, topic)
    resolver = McapProtobufMessageResolver(FOXGLOVE_LOCATION_FIX_SCHEMA_NAME, schema_label="GPS protobuf")
    try:
        for schema, channel, message in accessor.iter_messages_in_written_order():
            fix = resolver.message_class_for_message(schema, channel, topic=topic).FromString(message.data)
            entries = getattr(fix, "metadata", ())
            return next((entry.value for entry in entries if entry.key == RESAMPLED_FIX_SAMPLING_KEY), None)
        return None
    finally:
        if start is not None and isinstance(source, io.BufferedIOBase):
            source.seek(start)


class GpsIntegritySensor:
    """A GPS recording's payload timeline, as the sensor the engine measures."""

    def __init__(self, batches: Iterable[GpsData]) -> None:
        """Keep only the batches' payload timestamps, in file order."""
        parts = [batch.sensor_timestamps_ns for batch in batches]
        timeline = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        timeline.flags.writeable = False
        self._timeline_ns: npt.NDArray[np.int64] = timeline

    @property
    def codec_name(self) -> None:
        """A GPS recording has no codec."""
        return None

    @property
    def has_bframes(self) -> None:
        """A GPS recording has no frame reordering to report."""
        return None

    @property
    def start_ns(self) -> int:
        """The earliest payload timestamp."""
        return int(self._timeline_ns.min())

    @property
    def end_ns(self) -> int:
        """The latest payload timestamp."""
        return int(self._timeline_ns.max())

    @property
    def timestamps_ns(self) -> npt.NDArray[np.int64]:
        """Every payload timestamp, in file order."""
        return self._timeline_ns

    @property
    def timestamp_source(self) -> TimestampSource:
        """The payload timestamp is the receiver's own record of each fix."""
        return TimestampSource.SENSOR

    @property
    def avg_frame_rate(self) -> Fraction:
        """MCAP declares no nominal rate; the caller supplies one."""
        return Fraction(0)

    def stream_timestamps(self, batch_size: int = 0) -> Iterator[npt.NDArray[np.int64]]:
        """Yield the timeline in consecutive batches (``0`` = one batch).

        Raises:
            ValueError: if ``batch_size`` is negative.

        """
        if batch_size < 0:
            msg = f"batch_size must be non-negative, got {batch_size}"
            raise ValueError(msg)
        if batch_size == 0:
            yield self._timeline_ns
            return
        for start in range(0, len(self._timeline_ns), batch_size):
            yield self._timeline_ns[start : start + batch_size]


def measure_gps(
    source: DataSource,
    *,
    gps: GpsConfig,
    thresholds: Thresholds,
    batch_size: int = 0,
    stats: dict[str, float] | None = None,
) -> tuple[list[CheckResult], VideoInfo, ResolvedConfig]:
    """Decode one GPS recording and run the GPS metrics over it.

    Args:
        source: the MCAP file as bytes, a path, or a seekable stream.
        gps: the topic to read and the expected fix rate.
        thresholds: pass/fail policy.
        batch_size: timestamps per metric update; ``0`` feeds all at once.
        stats: optional out-parameter for phase timings.

    Returns:
        :func:`~cosmos_curator.core.sensors.data_integrity.engine.run_metrics`' tuple.

    Raises:
        ValueError: If the topic holds no fixes or holds resampled ``multimodal_split`` fixes.

    """
    t0 = time.perf_counter()
    sampling = _resampled_fix_sampling(source, gps.topic)
    if sampling is not None:
        msg = (
            f"{gps.topic!r} holds resampled fixes ({RESAMPLED_FIX_SAMPLING_KEY}={sampling!r}). Their timestamps "
            "are a multimodal_split clip's grid, not the receiver's, so they cannot be checked as a recording."
        )
        raise ValueError(msg)
    sensor = GpsSensor(
        source,
        topic=gps.topic,
        schema_name=FOXGLOVE_LOCATION_FIX_SCHEMA_NAME,
        protobuf_mapping=FOXGLOVE_LOCATION_FIX_MAPPING_PATH,
    )
    integrity = GpsIntegritySensor(sensor.iter_recorded(batch_size=_READ_BATCH_SIZE))
    if not len(integrity.timestamps_ns):
        # Otherwise every check skips and the stream passes.
        msg = f"{gps.topic!r} holds no GPS fixes"
        raise ValueError(msg)
    if stats is not None:
        stats["sensor_init_ms"] = (time.perf_counter() - t0) * 1000
    return run_metrics(
        integrity,
        expected_hz=gps.expected_hz,
        thresholds=thresholds,
        batch_size=batch_size,
        stats=stats,
        instruments=GPS_INSTRUMENTS,
    )
