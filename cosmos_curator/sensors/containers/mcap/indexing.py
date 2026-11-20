# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: SLF001 -- the index builder uses its container's physical records and metadata.
"""Build measurement-time indexes from MCAP packet streams."""

from collections.abc import Mapping
from contextlib import ExitStack
from typing import Any, BinaryIO

import numpy as np

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.index import McapIndex, McapMessageLocation, McapStreamIndex
from cosmos_curator.sensors.contracts import Decoder, _timestamp_ns


def build_mcap_index(
    source: BinaryIO, *, decoders: Mapping[int, Decoder[Any, Any]], content_contract: Mapping[str, Any] | None = None
) -> McapIndex:
    """Build measurement indexes for stateless channels with exactly one observation per message."""
    locations: dict[int, list[McapMessageLocation]] = {key: [] for key in decoders}
    timelines: dict[int, dict[str, list[int]]] = {
        channel_id: {field: [] for field in decoder.time_axes} for channel_id, decoder in decoders.items()
    }
    with McapContainer(source) as container:
        if missing := decoders.keys() - container.streams.keys():
            msg = f"cannot index unknown MCAP channels: {sorted(missing)}"
            raise ValueError(msg)
        for location, packet in container._located_packets():
            channel_id = packet.metadata.stream_id
            if channel_id not in decoders:
                continue
            # shortcut: one stateless observation per message; add observation identities for aggregated payloads.
            with ExitStack() as resources:
                observations = decoders[channel_id].decode(iter([packet]))
                if close := getattr(observations, "close", None):
                    resources.callback(close)
                observation = next(observations, None)
                if observation is None or next(observations, None) is not None:
                    msg = "MCAP indexing requires exactly one observation per message"
                    raise ValueError(msg)
            locations[channel_id].append(location)
            for field in timelines[channel_id]:
                if field not in observation.timestamps_ns:
                    msg = f"observation has no declared {field!r} timestamp"
                    raise ValueError(msg)
                timelines[channel_id][field].append(_timestamp_ns(field, observation.timestamps_ns[field]))
        indexes = {
            channel_id: McapStreamIndex(
                container.streams[channel_id],
                tuple(locations[channel_id]),
                decoder.time_axes,
                {field: np.asarray(values, dtype=np.int64) for field, values in timelines[channel_id].items()},
            )
            for channel_id, decoder in decoders.items()
        }
        if container._statistics is not None and any(
            container._statistics.channel_message_counts.get(channel_id, 0) != len(values)
            for channel_id, values in locations.items()
        ):
            msg = "MCAP indexed message counts disagree with source statistics"
            raise ValueError(msg)
        return McapIndex(
            container._size,
            container.streams,
            indexes,
            container._schemas,
            container._channels,
            container._chunks,
            content_contract,
        )
