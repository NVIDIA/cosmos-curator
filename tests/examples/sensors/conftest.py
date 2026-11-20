# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared indexed MP4 and MCAP fixtures."""

import io
from pathlib import Path

import attrs
import lance
import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.mcap_index.config import ResolvedMcapIndexConfig
from cosmos_curator.next.recipes.mcap_index.discovery import discover_items
from cosmos_curator.next.recipes.mcap_index.pipeline_kind import PIPELINE_KIND
from cosmos_curator.next.recipes.mcap_index.processing import IndexMcapFiles
from cosmos_curator.next.recipes.mp4_index.contracts import RECORD_SCHEMA_VERSION
from cosmos_curator.sensors.containers.mp4.index_artifact import (
    FRAME_INDEX_SCHEMA,
    Mp4IndexArtifact,
    write_index_artifact,
)
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from tests.cosmos_curator.sensors.test_sensor import _EPOCH, _recording


@pytest.fixture(params=["test_clip_10s.mp4", "test_clip_10s_bframes.mp4"])
def inputs(tmp_path: Path, request: pytest.FixtureRequest) -> dict[str, object]:
    """Persist real video/protobuf indexes and minimal lookup catalogs."""
    session = tmp_path / "session"
    session.mkdir()
    fixture = Path(__file__).parents[2] / "cosmos_curator/pipelines/video/data" / request.param
    camera = session / "camera.mp4"
    camera.write_bytes(fixture.read_bytes())
    video = index_video(io.BytesIO(camera.read_bytes()))
    frames = video.frame_index
    eof_ns = np.empty(len(frames), dtype=np.int64)
    eof_ns[frames.pts_sort_order] = _EPOCH + np.arange(len(frames), dtype=np.int64) * 1_000_000_000 // 30
    frames = attrs.evolve(
        frames,
        eof_ns=eof_ns,
        sof_ns=np.ma.array(eof_ns - 1_000_000, mask=np.arange(len(frames)) % 3 == 0),
        moe_ns=eof_ns - 500_000,
    )
    columns = [
        pa.array(getattr(frames, field.name), type=field.type)
        if getattr(frames, field.name) is not None
        else pa.nulls(len(frames), type=field.type)
        for field in FRAME_INDEX_SCHEMA
    ]
    camera_index = tmp_path / "camera.index.arrow"
    artifact = Mp4IndexArtifact(
        metadata=video.metadata,
        moov_bytes=video.moov_bytes,
        moofs=(),
        frames=pa.Table.from_arrays(columns, schema=FRAME_INDEX_SCHEMA),
        media_location=str(camera),
        media_size_bytes=camera.stat().st_size,
        content_contract={"indexer": "fixture"},
    )
    with camera_index.open("wb") as output:
        write_index_artifact(artifact, output)
    mp4_catalog = tmp_path / "mp4.lance"
    lance.write_dataset(
        pa.Table.from_pylist(
            [
                {
                    "media_location": str(camera),
                    "media_size_bytes": camera.stat().st_size,
                    "index_location": str(camera_index),
                    "record_schema_version": RECORD_SCHEMA_VERSION,
                }
            ]
        ),
        str(mp4_catalog),
    )
    with _recording(indexed=True, times=tuple(10_000_000 + value * 1_000_000_000 for value in range(4)))[0] as source:
        (session / "sensors.mcap").write_bytes(source.getvalue())
    config_data = PIPELINE_KIND.template_config()
    config_data["input"] = {"path_prefix": str(session), "globs": ["*.mcap"]}
    config_data["output"] = {"path": str(tmp_path / "mcap")}
    config = ResolvedMcapIndexConfig.resolve_data(config_data)
    rows = IndexMcapFiles(config)(discover_items(config))
    assert rows["error_stage"].null_count == 1
    lance.write_dataset(rows, config.output.manifest_lance_uri)
    return {
        "mp4_catalog": str(mp4_catalog),
        "mcap_catalog": config.output.manifest_lance_uri,
        "session_uri": str(session),
        "camera_uri": str(camera),
        "camera_clock": "sensor_clock",
        "output": tmp_path / "window",
        "offset_ns": 750_000_000,
        "duration_ns": 500_000_000,
    }
