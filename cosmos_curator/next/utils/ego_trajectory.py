# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Composable decoding of a split EgoTrajectory MCAP in log-time order."""

import io
from collections.abc import Mapping
from contextlib import closing
from importlib.resources import files
from typing import Any, cast

import yaml

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder, protobuf_message_class


def pose_in_frame_mapping() -> dict[str, Any]:
    """Map the declared PoseInFrame contract onto log-time alignment and embedded-time provenance."""
    resource = files("cosmos_curator.next.utils").joinpath("ego_context_foxglove_pose_in_frame_mapping.yaml")
    mapping = yaml.safe_load(resource.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict):
        msg = "PoseInFrame decoder mapping must contain a top-level mapping"
        raise TypeError(msg)
    return cast("dict[str, Any]", mapping)


def read_ego_trajectory(
    mcap_bytes: bytes,
    *,
    topic: str,
    schema_name: str,
    protobuf_mapping: Mapping[str, Any],
    frame: str,
) -> EgoTrajectory:
    """Decode the complete artifact in log-time order, retaining halo poses and mapped alignment times."""
    axis = TimeAxis("align_timestamp_ns", "ego_alignment")
    decoder = ProtobufDecoder(protobuf_mapping, data_type=EgoTrajectory, time_axes=(axis,), frame=frame)
    with io.BytesIO(mcap_bytes) as stream, McapContainer(stream) as container:
        channels = [metadata for metadata in container.streams.values() if metadata.name == topic]
        if len(channels) != 1:
            msg = f"expected exactly one MCAP channel for topic {topic!r}, found {len(channels)}"
            raise ValueError(msg)
        metadata = channels[0]
        if metadata.schema_name != schema_name:
            msg = f"expected MCAP schema {schema_name!r}, got {metadata.schema_name!r}"
            raise ValueError(msg)
        # Validate encodings and the embedded descriptor even when the topic has no messages.
        protobuf_message_class(metadata)
        with closing(container.scan(topic=topic)) as packets, closing(decoder.decode(packets)) as decoded:
            observations = sorted(decoded, key=lambda observation: observation.timestamps_ns["log_time_ns"])
    return decoder.batch(observations, time_axis=axis)
