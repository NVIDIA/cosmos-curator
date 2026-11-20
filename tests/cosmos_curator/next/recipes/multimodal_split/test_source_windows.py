# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The recipe preserves indexed source observations without schema-specific processing."""

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import attrs
import lance
import numpy as np
import pyarrow as pa
import pytest
from mcap.reader import make_reader

from cosmos_curator.next.recipes.multimodal_split import processing
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.output_index import open_episode_camera, require_episode_index
from cosmos_curator.next.recipes.multimodal_split.plan import PLANNING_RESULT_SCHEMA, group_episode_plans, span_planner
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.sensors.containers.mcap.index import McapIndex
from cosmos_curator.sensors.containers.mcap.index_artifact import read_index_artifact
from cosmos_curator.sensors.containers.mp4.index_artifact import read_index_artifact as read_mp4_index
from cosmos_curator.sensors.containers.mp4.index_artifact import write_index_artifact as write_mp4_index
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sampling.window import window_positions
from tests.cosmos_curator.next.recipes.multimodal_split.conftest import LocalPipeline
from tests.examples.sensors.conftest import (
    inputs as inputs,  # noqa: PLC0414 -- shared real-media fixture
)


def _place_session_indexes(inputs: dict[str, object], session: Path) -> None:
    for catalog_key, field, relative in (
        ("mp4_catalog", "index_location", "index/video/camera.index.arrow"),
        ("mcap_catalog", "index_uri", "index/sensors.mcap.index.arrow"),
    ):
        catalog = lance.dataset(inputs[catalog_key]).to_table().to_pylist()
        path = session / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Path(catalog[0][field]).read_bytes())
        catalog[0][field] = str(path)
        lance.write_dataset(pa.Table.from_pylist(catalog), inputs[catalog_key], mode="overwrite")


def _check_mcap_index(episode: dict[str, Any], source_index: McapIndex, clip_dir: Path) -> None:
    sensors = episode["sensor_media"]
    assert {sensor["index_uri"] for sensor in sensors} == {str(clip_dir / "index/sensors.mcap.index.arrow")}
    payload = Path(sensors[0]["index_uri"]).read_bytes()
    artifact = read_index_artifact(payload)
    assert artifact.source_id == sensors[0]["media_location"]
    assert artifact.source_size_bytes == sensors[0]["media_size_bytes"]
    output = artifact.mcap_index()
    assert set(output.stream_indexes) == {sensor["channel_id"] for sensor in sensors}
    for sensor in sensors:
        assert sensor["index_sha256"] == hashlib.sha256(payload).hexdigest()
        original = source_index.stream_indexes[sensor["source_channel_id"]]
        positions = window_positions(
            original.timestamps_ns(TimeAxis(sensor["timestamp_field"], episode["timestamp_clock"])),
            episode["start_ns"],
            episode["exclusive_end_ns"],
        )
        copied = output.stream_indexes[sensor["channel_id"]]
        assert copied.time_axes == original.time_axes
        for field, values in original.timelines.items():
            np.testing.assert_array_equal(copied.timelines[field], values[positions])


@pytest.mark.parametrize("duplicate_times", [False, True])
def test_recipe_preserves_all_modalities(  # noqa: PLR0915 -- verify complete mixed-modality round trips and failures.
    inputs: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    *,
    duplicate_times: bool,
) -> None:
    """Use real B-frame video and indexed protobufs while keeping payloads opaque to the recipe."""
    monkeypatch.setattr(ProtobufDecoder, "decode", Mock(side_effect=AssertionError("recipe decoded an MCAP payload")))
    source_catalog = lance.dataset(inputs["mcap_catalog"]).to_table().to_pylist()
    artifact = read_index_artifact(Path(source_catalog[0]["index_uri"]).read_bytes())
    channels = {
        entry["extractor_id"].removesuffix("-protobuf"): entry["channel_id"]
        for entry in artifact.content_contract["streams"]
    }
    video_index = Path(lance.dataset(inputs["mp4_catalog"]).to_table()["index_location"][0].as_py())
    video = read_mp4_index(video_index.read_bytes())
    source_ids = video.indexed_video().frame_index.pts_sort_order
    timestamps = video.frames["eof_ns"].combine_chunks().to_numpy().copy()
    if duplicate_times:
        first = artifact.mcap_index().stream_indexes[channels["gps"]].timelines["sensor_timestamp_ns"][0]
        timestamps[source_ids[30:32]] = int(first) + 1_000_000_000
        field = video.frames.schema.field("eof_ns")
        frames = video.frames.set_column(video.frames.schema.get_field_index("eof_ns"), field, pa.array(timestamps))
        with video_index.open("wb") as sink:
            write_mp4_index(attrs.evolve(video, frames=frames), sink)
    session = Path(inputs["session_uri"])
    _place_session_indexes(inputs, session)
    config = ResolvedMultimodalSplitConfig.model_validate(
        {
            "schema_version": 2,
            "kind": "multimodal-split",
            "input": {
                "input_path_prefix": str(session.parent),
                "mp4_index_uri": inputs["mp4_catalog"],
                "mcap_index_uri": inputs["mcap_catalog"],
            },
            "sensors": {
                "front": {
                    "sensor_type": "camera",
                    "uri_pattern": "camera.mp4",
                    "time_axis": {"field": "eof_ns", "clock": "sensor_clock"},
                },
                **{
                    role: {
                        "sensor_type": role,
                        "uri_pattern": "sensors.mcap",
                        "channel_id": channel_id,
                        "time_axis": {"field": "sensor_timestamp_ns", "clock": "sensor_clock"},
                    }
                    for role, channel_id in channels.items()
                },
            },
            "clip": {"duration_s": 1.0},
            "output": {"path": str(tmp_path / "clips")},
            "video": {"encoder": {"video_bitrate": "400K", "faststart": False}},
        }
    )
    plans = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)
    assert len(plans) == 3
    grouped = group_episode_plans(pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA))
    results = LocalPipeline(config=config)(grouped).to_pylist()
    assert [row["assembly_status"] for row in results] == ["complete"] * 3
    with (session / "sensors.mcap").open("rb") as source:
        messages = list(make_reader(source).iter_messages(log_time_order=False))
    selected_ids = []
    for row in results:
        episode = {name: row[name] for name in EPISODE_SCHEMA.names}
        assert {"sampling_fps", "row_count"}.isdisjoint(episode)
        assert episode["timestamp_clock"] == "sensor_clock"
        camera = episode["camera_media"][0]
        clip_dir = Path(config.output.path) / "sessions" / session.name / episode["split_clip_id"]
        assert Path(camera["media_location"]) == clip_dir / "camera.mp4"
        assert Path(camera["index_uri"]) == clip_dir / "index/video/camera.index.arrow"
        assert not list(clip_dir.rglob("*.lance"))
        receipt = require_episode_index(episode, "front").provenance.to_pylist()[0]
        expected_ids = source_ids[
            (timestamps[source_ids] >= row["start_ns"]) & (timestamps[source_ids] < row["exclusive_end_ns"])
        ]
        assert receipt["source_frame_ids"] == expected_ids.tolist()
        selected_ids.extend(receipt["source_frame_ids"])
        assert receipt["timestamp_field"] == "eof_ns"
        times = np.asarray(receipt["source_timestamps_ns"], dtype=np.int64)
        np.testing.assert_array_equal(times, timestamps[expected_ids])
        assert np.all((times >= row["start_ns"]) & (times < row["exclusive_end_ns"]))
        with open_episode_camera(episode, "front") as batch:
            np.testing.assert_array_equal(batch.sensor_timestamps_ns, times)
            assert sum(1 for _ in batch.frames()) == len(expected_ids)
        assert {sensor["media_location"] for sensor in episode["sensor_media"]} == {str(clip_dir / "sensors.mcap")}
        assert row["sensor_clips_written"] == 3
        assert row["sensor_clip_bytes"] == (clip_dir / "sensors.mcap").stat().st_size
        _check_mcap_index(episode, artifact.mcap_index(), clip_dir)
        for sensor in episode["sensor_media"]:
            assert sensor["timestamp_field"] == "sensor_timestamp_ns"
            with Path(sensor["media_location"]).open("rb") as source:
                copied = [
                    message
                    for _, channel, message in make_reader(source).iter_messages(log_time_order=False)
                    if channel.id == sensor["channel_id"]
                ]
            originals = [message for _, channel, message in messages if channel.id == sensor["source_channel_id"]]
            assert all(any(message.data == original.data for original in originals) for message in copied)
            assert len(copied) == 1

    assert len(selected_ids) == len(set(selected_ids))
    expected_ids = source_ids[
        (timestamps[source_ids] >= results[0]["start_ns"]) & (timestamps[source_ids] < results[-1]["exclusive_end_ns"])
    ]
    assert selected_ids == expected_ids.tolist()

    monkeypatch.setattr(processing, "write_mcap_window", Mock(side_effect=ValueError("damaged shared MCAP")))
    failed = LocalPipeline(config=config)(grouped).to_pylist()
    assert [row["assembly_status"] for row in failed] == ["dropped"] * 3
    for row in failed:
        assert {error["sensor_key"] for error in json.loads(row["failures_json"])} == set(channels)
    assert "damaged shared MCAP" in capfd.readouterr().err
