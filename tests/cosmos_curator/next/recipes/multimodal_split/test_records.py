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

"""Tests for the canonical camera-only episode record contract."""

from dataclasses import replace

import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_split.records import (
    CAMERA_MEDIA_STRUCT,
    EPISODE_SCHEMA,
    SENSOR_MEDIA_STRUCT,
    EpisodeFacts,
    build_episode_record,
    resolve_camera_media,
    resolve_cameras,
)


def _camera(key: str, marker: str) -> dict[str, object]:
    return {
        "camera_key": key,
        "source_media_location": f"/source/{key}.mp4",
        "source_index_uri": "/source/index.lance",
        "timestamp_field": "eof_ns",
        "media_location": f"/output/{key}.mp4",
        "media_size_bytes": 100,
        "media_sha256": marker * 64,
        "index_uri": f"/output/{key}.mp4.index.arrow",
        "index_sha256": "a" * 64,
    }


def _facts() -> EpisodeFacts:
    return EpisodeFacts(
        episode_id="episode",
        split_clip_id="split",
        source_id="source",
        source_session_id="session",
        source_session_location="/input/session",
        start_ns=0,
        exclusive_end_ns=1_000_000_000,
        timestamp_clock="sensor_clock",
        timestamp_source="sensor",
        split_contract_digest="contract",
    )


def test_episode_schema_is_exact_and_nested_items_are_non_nullable() -> None:
    """Base field order and nested nullability are publication compatibility gates."""
    expected_names = [
        "record_schema_version",
        "media_contract_version",
        "episode_id",
        "split_clip_id",
        "source_id",
        "source_session_id",
        "source_session_location",
        "start_ns",
        "exclusive_end_ns",
        "timestamp_clock",
        "timestamp_source",
        "split_contract_digest",
        "materialization_digest",
        "camera_media",
        "sensor_media",
    ]

    assert EPISODE_SCHEMA.names == expected_names
    assert all(not field.nullable for field in EPISODE_SCHEMA)
    camera_list = EPISODE_SCHEMA.field("camera_media").type
    assert pa.types.is_large_list(camera_list)
    assert not camera_list.value_field.nullable
    assert camera_list.value_type == CAMERA_MEDIA_STRUCT
    assert all(not field.nullable for field in CAMERA_MEDIA_STRUCT)
    sensor_list = EPISODE_SCHEMA.field("sensor_media").type
    assert pa.types.is_large_list(sensor_list)
    assert not sensor_list.value_field.nullable
    assert sensor_list.value_type == SENSOR_MEDIA_STRUCT
    assert all(not field.nullable for field in SENSOR_MEDIA_STRUCT)


def test_record_builder_sorts_cameras_and_camera_resolution_is_exact() -> None:
    """Storage order is canonical while consumers must still name their camera."""
    record = build_episode_record(_facts(), [_camera("left", "2"), _camera("front", "1")])
    table = pa.Table.from_pylist([record], schema=EPISODE_SCHEMA)

    assert table.schema == EPISODE_SCHEMA
    assert [camera["camera_key"] for camera in record["camera_media"]] == ["front", "left"]
    assert resolve_camera_media(record, "front")["media_location"] == "/output/front.mp4"
    with pytest.raises(ValueError, match="0 camera descriptors"):
        resolve_camera_media(record, "rear")
    assert [camera["camera_key"] for camera in resolve_cameras(record, ["left", "front"])] == ["left", "front"]


@pytest.mark.parametrize("keys", [[], ["front", "front"], ["missing"]])
def test_invalid_camera_selection(keys: list[str]) -> None:
    """Empty, repeated and absent selections cannot silently substitute views."""
    record = build_episode_record(_facts(), [_camera("front", "1")])
    with pytest.raises(ValueError, match=r"nonempty and unique|0 camera descriptors"):
        resolve_cameras(record, keys)


def test_record_builder_accepts_sensor_or_container_pts_clock() -> None:
    """Both clocks a camera can legally report reach canonical output.

    ``CONTAINER_PTS`` identifies a selected container clock, and is accepted on
    the same terms as ``SENSOR``: canonical output just needs a well-formed
    grid, not a specific source for the timeline.
    """
    facts = _facts()
    for source in ("sensor", "container_pts"):
        record = build_episode_record(replace(facts, timestamp_source=source), [_camera("front", "1")])
        assert record["timestamp_source"] == source


def _sensor_media(key: str, marker: str) -> dict[str, object]:
    return {
        "sensor_key": key,
        "sensor_type": "egotrajectory",
        "source_media_location": f"/input/session/{key}.mcap",
        "media_location": f"/output/{key}.mcap",
        "media_size_bytes": 10,
        "media_sha256": marker * 64,
        "index_uri": f"/output/{key}.index.arrow",
        "index_sha256": marker * 64,
    }


def test_sensor_media_is_stored_in_a_canonical_order() -> None:
    """Two runs that assembled the same clip must produce the same row.

    Outcome order is whatever the grouping handed over, and a row whose list
    order follows that is a row whose bytes depend on scheduling -- so the same
    clip could be published twice under two different serializations.
    """
    facts = _facts()

    record = build_episode_record(
        facts,
        [_camera("front", "1")],
        [_sensor_media("imu", "4"), _sensor_media("ego", "5")],
    )

    assert [sensor["sensor_key"] for sensor in record["sensor_media"]] == ["ego", "imu"]
    assert pa.Table.from_pylist([record], schema=EPISODE_SCHEMA).schema == EPISODE_SCHEMA


def test_a_duplicate_sensor_key_is_refused() -> None:
    """One clip cannot hold the same sensor twice, whatever produced the outcomes."""
    facts = _facts()

    with pytest.raises(ValueError, match="sensor keys must be unique"):
        build_episode_record(facts, [_camera("front", "1")], [_sensor_media("ego", "4"), _sensor_media("ego", "5")])
