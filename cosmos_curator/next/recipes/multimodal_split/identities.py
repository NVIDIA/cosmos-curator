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

"""Stable source, clip, episode, and materialization identifiers."""

from typing import Any

from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.grids import clip_duration_ns
from cosmos_curator.next.utils.identity import canonical_digest

# Bump when output media semantics or layout change, so incompatible artifacts get new clip IDs.
MEDIA_CONTRACT_VERSION = 10

# Bump when logical episode identity rules change, so incompatible identities stay distinct.
EPISODE_IDENTITY_VERSION = 1

# Bump when result-defining inputs or selection rules change.
SPLIT_CONTRACT_DIGEST_VERSION = 11

# Bump when materialization digest inputs or rules change, so incompatible fingerprints stay distinct.
MATERIALIZATION_DIGEST_VERSION = 7


def make_source_id(session_uri: str) -> str:
    """Hash the session URI with trailing slashes removed; moving it changes its source ID."""
    return canonical_digest(session_uri.rstrip("/"))


def make_clip_id(source_id: str, span: Span) -> str:
    """Hash the source ID, span bounds, and media contract version.

    All sensors in the interval share this clip ID. Encoding and sampling
    settings are excluded.
    """
    return canonical_digest(
        {
            "source_id": source_id,
            "start_ns": span.start_ns,
            "end_ns": span.end_ns,
            "media_contract_version": MEDIA_CONTRACT_VERSION,
        }
    )


def make_episode_id(source_id: str, span: Span) -> str:
    """Identify one logical source interval independently of its rendering."""
    return canonical_digest(
        {
            "kind": "multimodal-av-episode",
            "episode_identity_version": EPISODE_IDENTITY_VERSION,
            "source_id": source_id,
            "start_ns": span.start_ns,
            "exclusive_end_ns": span.end_ns,
        }
    )


def make_split_contract_digest(config: ResolvedMultimodalSplitConfig) -> str:
    """Hash source selection, windowing, timestamp declarations, and output encoding."""
    return canonical_digest(
        {
            "kind": "multimodal-av-split-contract",
            "split_contract_digest_version": SPLIT_CONTRACT_DIGEST_VERSION,
            "media_contract_version": MEDIA_CONTRACT_VERSION,
            "clip": {
                **({} if config.clip.whole_session else {"duration_ns": clip_duration_ns(config)}),
                "whole_session": config.clip.whole_session,
            },
            "mp4_index_uri": config.input.mp4_index_uri,
            "mcap_index_uri": config.input.mcap_index_uri,
            "sensors": {key: sensor.model_dump(mode="json") for key, sensor in sorted(config.sensors.items())},
            "video": config.video.model_dump(mode="json"),
        }
    )


def make_materialization_digest(
    *,
    episode_id: str,
    split_clip_id: str,
    split_contract_digest: str,
    camera_media: list[dict[str, Any]],
    sensor_media: list[dict[str, Any]] | None = None,
) -> str:
    """Bind an episode to the exact bytes of every artifact in its clip."""
    return canonical_digest(
        {
            "kind": "multimodal-av-episode-materialization",
            "materialization_digest_version": MATERIALIZATION_DIGEST_VERSION,
            "episode_id": episode_id,
            "split_clip_id": split_clip_id,
            "split_contract_digest": split_contract_digest,
            "camera_artifacts": [
                {
                    "camera_key": str(camera["camera_key"]),
                    "media_sha256": str(camera["media_sha256"]),
                    "index_sha256": str(camera["index_sha256"]),
                }
                for camera in sorted(camera_media, key=lambda camera: str(camera["camera_key"]))
            ],
            # Present even when empty, so an episode that carries a trajectory
            # and one that was never asked for it cannot digest alike.
            "sensor_artifacts": [
                {
                    "sensor_key": str(sensor["sensor_key"]),
                    "sensor_type": str(sensor["sensor_type"]),
                    "media_sha256": str(sensor["media_sha256"]),
                    "index_sha256": str(sensor["index_sha256"]),
                }
                for sensor in sorted(sensor_media or [], key=lambda sensor: str(sensor["sensor_key"]))
            ],
        }
    )
