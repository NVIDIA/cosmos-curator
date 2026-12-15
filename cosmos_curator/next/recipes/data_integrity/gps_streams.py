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

"""Compose a GPS recording's MCAP topic as a sensor, read in recorded order.

The data-integrity checks that need the raw packets run as the packets pass through
:class:`CheckedGpsPackets`, ahead of the decoder: a topic of resampled
``multimodal_split`` fixes is refused, since its timestamps are a clip's grid rather
than the receiver's, and so is a topic whose protobuf schema changes partway.
"""

from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import attrs

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import Packet, TimeAxis
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder, protobuf_message_class
from cosmos_curator.sensors.sensor import Sensor

FOXGLOVE_LOCATION_FIX_SCHEMA_NAME = "foxglove.LocationFix"
FOXGLOVE_LOCATION_FIX_MAPPING_PATH = (
    Path(__file__).parents[3] / "sensors" / "examples" / "foxglove_location_fix_protobuf_mapping.yaml"
)
RESAMPLED_FIX_SAMPLING_KEY = "cosmos_curator.sampling"
#: The payload field GPS fixes are timed by.
GPS_TIMESTAMP_FIELD = "sensor_timestamp_ns"

#: Clock a GPS fix's timestamp is named when the caller declares none.
DEFAULT_GPS_CLOCK = "gps_receiver"


def _resampling_method(packet: Packet) -> str | None:
    """Validate the expected GPS schema and read the resampling method from the fix's metadata."""
    if packet.metadata.schema_name != FOXGLOVE_LOCATION_FIX_SCHEMA_NAME:
        msg = f"expected MCAP schema {FOXGLOVE_LOCATION_FIX_SCHEMA_NAME!r}, got {packet.metadata.schema_name!r}"
        raise ValueError(msg)
    fix = protobuf_message_class(packet.metadata).FromString(packet.data)
    return next(
        (entry.value for entry in getattr(fix, "metadata", ()) if entry.key == RESAMPLED_FIX_SAMPLING_KEY), None
    )


@attrs.define(frozen=True)
class CheckedGpsPackets:
    """A topic's packets in recorded order, refusing resampled fixes and a schema change.

    A scan-only packet producer, so a :class:`~cosmos_curator.sensors.sensor.Sensor`
    reads it in recording order rather than through an index.
    """

    container: McapContainer
    topic: str

    def scan(self) -> Iterator[Packet]:
        """Yield the topic's packets in recorded order.

        Raises:
            ValueError: if the topic holds resampled ``multimodal_split`` fixes, is not
                ``foxglove.LocationFix``, or changes schema.

        """
        with closing(self.container.scan(topic=self.topic)) as packets:
            first = next(packets, None)
            if first is None:
                return
            sampling = _resampling_method(first)
            if sampling is not None:
                msg = (
                    f"{self.topic!r} holds resampled fixes ({RESAMPLED_FIX_SAMPLING_KEY}={sampling!r}). Their "
                    "timestamps are a multimodal_split clip's grid, not the receiver's, so they cannot be checked "
                    "as a recording."
                )
                raise ValueError(msg)
            schema = (first.metadata.schema_name, first.metadata.schema_encoding, first.metadata.schema_data)
            yield first
            for packet in packets:
                if (
                    packet.metadata.schema_name,
                    packet.metadata.schema_encoding,
                    packet.metadata.schema_data,
                ) != schema:
                    msg = f"MCAP topic {self.topic!r} changed protobuf schema"
                    raise ValueError(msg)
                yield packet


def gps_sensor(container: McapContainer, topic: str, *, clock: str = DEFAULT_GPS_CLOCK) -> Sensor[Any, GpsData]:
    """Compose ``topic`` as an unmapped GPS sensor on ``clock``, read in recorded order."""
    time_axis = TimeAxis(GPS_TIMESTAMP_FIELD, clock)
    decoder = ProtobufDecoder(FOXGLOVE_LOCATION_FIX_MAPPING_PATH, data_type=GpsData, time_axes=(time_axis,))
    return Sensor(packets=CheckedGpsPackets(container, topic), decoder=decoder, time_axis=time_axis)
