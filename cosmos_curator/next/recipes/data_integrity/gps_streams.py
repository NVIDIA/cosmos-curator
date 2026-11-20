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

import time
from collections.abc import Generator, Iterable, Iterator
from contextlib import closing
from fractions import Fraction
from itertools import batched, chain
from pathlib import Path
from typing import BinaryIO

import numpy as np
import numpy.typing as npt

from cosmos_curator.next.recipes.data_integrity.config import GpsConfig
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import Packet, TimeAxis, TimestampSource
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data_integrity.engine import run_metrics
from cosmos_curator.sensors.data_integrity.instruments import GPS_INSTRUMENTS, Thresholds
from cosmos_curator.sensors.data_integrity.results import CheckResult, ResolvedConfig, VideoInfo
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder, protobuf_message_class

FOXGLOVE_LOCATION_FIX_SCHEMA_NAME = "foxglove.LocationFix"
FOXGLOVE_LOCATION_FIX_MAPPING_PATH = (
    Path(__file__).parents[3] / "sensors" / "examples" / "foxglove_location_fix_protobuf_mapping.yaml"
)
RESAMPLED_FIX_SAMPLING_KEY = "cosmos_curator.sampling"
_GPS_TIME_AXIS = TimeAxis("sensor_timestamp_ns", "gps_receiver")

#: Fixes decoded per batch; only each batch's timestamps outlive it.
_READ_BATCH_SIZE = 4096


def _resampling_method(packet: Packet) -> str | None:
    """Validate the expected GPS schema and read the resampling method from the fix's metadata."""
    if packet.metadata.schema_name != FOXGLOVE_LOCATION_FIX_SCHEMA_NAME:
        msg = f"expected MCAP schema {FOXGLOVE_LOCATION_FIX_SCHEMA_NAME!r}, got {packet.metadata.schema_name!r}"
        raise ValueError(msg)
    fix = protobuf_message_class(packet.metadata).FromString(packet.data)
    return next(
        (entry.value for entry in getattr(fix, "metadata", ()) if entry.key == RESAMPLED_FIX_SAMPLING_KEY), None
    )


def _recorded_batches(container: McapContainer, topic: str) -> Generator[GpsData]:
    """Decode in bounded batches, checking the first fix before continuing the same scan."""
    decoder = ProtobufDecoder(FOXGLOVE_LOCATION_FIX_MAPPING_PATH, data_type=GpsData, time_axes=(_GPS_TIME_AXIS,))
    with closing(container.scan(topic=topic)) as packets:
        first = next(packets, None)
        if first is None:
            return
        sampling = _resampling_method(first)
        if sampling is not None:
            msg = (
                f"{topic!r} holds resampled fixes ({RESAMPLED_FIX_SAMPLING_KEY}={sampling!r}). Their timestamps "
                "are a multimodal_split clip's grid, not the receiver's, so they cannot be checked as a recording."
            )
            raise ValueError(msg)

        def checked_packets() -> Iterator[Packet]:
            for packet in chain((first,), packets):
                if (packet.metadata.schema_name, packet.metadata.schema_encoding, packet.metadata.schema_data) != (
                    first.metadata.schema_name,
                    first.metadata.schema_encoding,
                    first.metadata.schema_data,
                ):
                    msg = f"MCAP topic {topic!r} changed protobuf schema"
                    raise ValueError(msg)
                yield packet

        with closing(decoder.decode(checked_packets())) as observations:
            for batch in batched(observations, _READ_BATCH_SIZE, strict=False):
                yield decoder.batch(batch, time_axis=_GPS_TIME_AXIS)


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
    source: BinaryIO,
    *,
    gps: GpsConfig,
    thresholds: Thresholds,
    batch_size: int = 0,
    stats: dict[str, float] | None = None,
) -> tuple[list[CheckResult], VideoInfo, ResolvedConfig]:
    """Decode one GPS recording and run the GPS metrics over it.

    Args:
        source: a borrowed readable, seekable binary MCAP stream; the caller closes it.
        gps: the topic to read and the expected fix rate.
        thresholds: pass/fail policy.
        batch_size: timestamps per metric update; ``0`` feeds all at once.
        stats: optional out-parameter for phase timings.

    Returns:
        :func:`~cosmos_curator.sensors.data_integrity.engine.run_metrics`' tuple.

    Raises:
        ValueError: If the topic holds no fixes or holds resampled ``multimodal_split`` fixes.

    """
    t0 = time.perf_counter()
    with McapContainer(source) as container:
        integrity = GpsIntegritySensor(_recorded_batches(container, gps.topic))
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
