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

"""Canonical multimodal episode records for ``multimodal-split``."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import pyarrow as pa

from cosmos_curator.next.recipes.multimodal_split.identities import (
    MEDIA_CONTRACT_VERSION,
    make_materialization_digest,
)

RECORD_SCHEMA_VERSION = 6

CAMERA_MEDIA_STRUCT = pa.struct(
    [
        pa.field("camera_key", pa.string(), nullable=False),
        pa.field("source_media_location", pa.large_string(), nullable=False),
        pa.field("source_index_uri", pa.large_string(), nullable=False),
        pa.field("timestamp_field", pa.string(), nullable=False),
        pa.field("media_location", pa.large_string(), nullable=False),
        pa.field("media_size_bytes", pa.int64(), nullable=False),
        pa.field("media_sha256", pa.string(), nullable=False),
        pa.field("index_uri", pa.large_string(), nullable=False),
        pa.field("index_sha256", pa.string(), nullable=False),
    ]
)

# Every media descriptor references its standalone index.
SENSOR_MEDIA_STRUCT = pa.struct(
    [
        pa.field("sensor_key", pa.string(), nullable=False),
        pa.field("sensor_type", pa.string(), nullable=False),
        pa.field("source_channel_id", pa.int64(), nullable=False),
        pa.field("channel_id", pa.int64(), nullable=False),
        pa.field("source_media_location", pa.large_string(), nullable=False),
        pa.field("source_index_uri", pa.large_string(), nullable=False),
        pa.field("timestamp_field", pa.string(), nullable=False),
        pa.field("media_location", pa.large_string(), nullable=False),
        pa.field("media_size_bytes", pa.int64(), nullable=False),
        pa.field("media_sha256", pa.string(), nullable=False),
        pa.field("index_uri", pa.large_string(), nullable=False),
        pa.field("index_sha256", pa.string(), nullable=False),
    ]
)

EPISODE_SCHEMA = pa.schema(
    [
        pa.field("record_schema_version", pa.int32(), nullable=False),
        pa.field("media_contract_version", pa.int32(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("split_clip_id", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("source_session_id", pa.large_string(), nullable=False),
        pa.field("source_session_location", pa.large_string(), nullable=False),
        pa.field("start_ns", pa.int64(), nullable=False),
        pa.field("exclusive_end_ns", pa.int64(), nullable=False),
        pa.field("timestamp_clock", pa.string(), nullable=False),
        pa.field("timestamp_source", pa.string(), nullable=False),
        pa.field("split_contract_digest", pa.string(), nullable=False),
        pa.field("materialization_digest", pa.string(), nullable=False),
        pa.field(
            "camera_media",
            pa.large_list(pa.field("item", CAMERA_MEDIA_STRUCT, nullable=False)),
            nullable=False,
        ),
        # Empty when the config asked for no such sensor, which is a different
        # statement from a camera list being empty -- an episode with no views is
        # not an episode, while an episode with no trajectory is an ordinary one.
        pa.field(
            "sensor_media",
            pa.large_list(pa.field("item", SENSOR_MEDIA_STRUCT, nullable=False)),
            nullable=False,
        ),
    ]
)


@dataclass(frozen=True)
class EpisodeFacts:
    """Shared facts carried by every sensor outcome for one episode."""

    episode_id: str
    split_clip_id: str
    source_id: str
    source_session_id: str
    source_session_location: str
    start_ns: int
    exclusive_end_ns: int
    timestamp_clock: str
    timestamp_source: Literal["sensor", "container_pts"]
    split_contract_digest: str
    record_schema_version: int = RECORD_SCHEMA_VERSION
    media_contract_version: int = MEDIA_CONTRACT_VERSION


def build_episode_record(
    facts: EpisodeFacts,
    camera_media: list[dict[str, Any]],
    sensor_media: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build one canonical row, enforcing source interval and artifact contracts."""
    if facts.timestamp_source not in ("sensor", "container_pts"):
        msg = (
            f"Canonical multimodal episodes require sensor or container-PTS timestamps, got {facts.timestamp_source!r}"
        )
        raise ValueError(msg)
    if facts.exclusive_end_ns <= facts.start_ns or not facts.timestamp_clock:
        msg = "Episodes require a nonempty source interval and a declared clock"
        raise ValueError(msg)
    ordered = sorted(camera_media, key=lambda camera: str(camera["camera_key"]))
    camera_keys = [str(camera["camera_key"]) for camera in ordered]
    if not camera_keys or len(set(camera_keys)) != len(camera_keys):
        msg = "Canonical episode camera keys must be nonempty and unique"
        raise ValueError(msg)
    ordered_sensors = sorted(sensor_media or [], key=lambda sensor: str(sensor["sensor_key"]))
    sensor_keys = [str(sensor["sensor_key"]) for sensor in ordered_sensors]
    if len(set(sensor_keys)) != len(sensor_keys):
        msg = "Canonical episode sensor keys must be unique"
        raise ValueError(msg)
    materialization_digest = make_materialization_digest(
        episode_id=facts.episode_id,
        split_clip_id=facts.split_clip_id,
        split_contract_digest=facts.split_contract_digest,
        camera_media=ordered,
        sensor_media=ordered_sensors,
    )
    return {
        "record_schema_version": facts.record_schema_version,
        "media_contract_version": facts.media_contract_version,
        "episode_id": facts.episode_id,
        "split_clip_id": facts.split_clip_id,
        "source_id": facts.source_id,
        "source_session_id": facts.source_session_id,
        "source_session_location": facts.source_session_location,
        "start_ns": facts.start_ns,
        "exclusive_end_ns": facts.exclusive_end_ns,
        "timestamp_clock": facts.timestamp_clock,
        "timestamp_source": facts.timestamp_source,
        "split_contract_digest": facts.split_contract_digest,
        "materialization_digest": materialization_digest,
        "camera_media": ordered,
        "sensor_media": ordered_sensors,
    }


def resolve_camera_media(record: dict[str, Any], camera_key: str) -> dict[str, Any]:
    """Return exactly one camera descriptor by key."""
    matches = [camera for camera in record["camera_media"] if str(camera["camera_key"]) == camera_key]
    if len(matches) != 1:
        msg = f"Episode {record.get('episode_id')!r} has {len(matches)} camera descriptors for {camera_key!r}"
        raise ValueError(msg)
    return dict(matches[0])


def resolve_cameras(record: dict[str, Any], camera_keys: Sequence[str]) -> tuple[dict[str, Any], ...]:
    """Resolve an ordered selection without substituting or repeating views.

    Resolve the complete selection before media access so an absent or ambiguous
    later view cannot leave a partially prepared request.
    """
    if not camera_keys or len(set(camera_keys)) != len(camera_keys):
        msg = "Selected camera keys must be nonempty and unique"
        raise ValueError(msg)
    return tuple(resolve_camera_media(record, key) for key in camera_keys)
