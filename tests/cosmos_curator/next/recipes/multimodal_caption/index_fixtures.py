# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build real standalone indexes for synthetic episode media."""

import io
from hashlib import sha256
from pathlib import Path
from typing import Any

import av
import numpy as np

from cosmos_curator.next.recipes.multimodal_caption.config import EgoContextConfig
from cosmos_curator.next.recipes.multimodal_split.output_index import prepare_output_index
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.index_artifact import McapIndexArtifact, write_index_artifact
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder


def camera_index(path: Path) -> dict[str, Any]:
    """Retain original PTS as the indexed sensor timeline of one synthetic MP4."""
    payload = path.read_bytes()
    video = index_video(io.BytesIO(payload))
    axis = TimeAxis("pts_ns", "test_clock")
    source = Mp4Index(video, {axis.field: axis.clock})
    uri = str(path) + ".index.arrow"
    _, encoded = prepare_output_index(
        path,
        destination=str(path),
        uri=uri,
        source_frame_ids=source.observation_ids,
        source_frame_index=video.frame_index,
        time_axis=axis,
        source_timestamps_ns=source.timestamps_ns(axis),
        split_contract_digest="split-contract",
        storage_profile="default",
    )
    Path(uri).write_bytes(encoded)
    return {"timestamp_field": "pts_ns", "index_uri": uri, "index_sha256": sha256(encoded).hexdigest()}


def sensor_index(path: Path, *, mapping: str = "foxglove.PoseInFrame", clock: str = "test_clock") -> dict[str, Any]:
    """Decode timestamps once while preparing the fixture, never inside the consumer."""
    cfg = EgoContextConfig(sensor_key="ego", topic="/ego", frame="world_enu", protobuf_mapping=mapping)
    axis = TimeAxis("sensor_timestamp_ns", clock)
    decoder = ProtobufDecoder(cfg.resolved_mapping(), data_type=EgoTrajectory, time_axes=(axis,), frame=cfg.frame)
    with path.open("rb") as source, McapContainer(source) as container:
        decoders = dict.fromkeys(container.streams, decoder)
        contract = {
            "indexing_version": 1,
            "streams": [
                {
                    "channel_id": channel,
                    "extractor_id": "fixture",
                    "extractor_version": "1",
                    "configuration": {},
                    "time_axes": [{"field": axis.field, "clock": axis.clock}],
                }
                for channel in decoders
            ],
        }
        index = build_mcap_index(source, decoders=decoders, content_contract=contract)
    artifact = McapIndexArtifact.from_index(index, source_id=str(path))
    sink = io.BytesIO()
    write_index_artifact(artifact, sink)
    payload = sink.getvalue()
    uri = str(path) + ".index.arrow"
    Path(uri).write_bytes(payload)
    return {"index_uri": uri, "index_sha256": sha256(payload).hexdigest(), "channel_id": next(iter(decoders))}


def write_camera(path: Path, *, value: int = 0) -> bytes:
    """Write two actual frames over a one-second episode for CPU recovery fixtures."""
    with av.open(str(path), mode="w") as output:
        stream = output.add_stream("libopenh264", rate=2)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for _ in range(2):
            pixels = np.full((48, 64, 3), value, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return path.read_bytes()
