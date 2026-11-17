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
MEDIA_CONTRACT_VERSION = 7

# Bump when logical episode identity rules change, so incompatible identities stay distinct.
EPISODE_IDENTITY_VERSION = 1

# 7: preserve source MCAP channel metadata in copied and GPS clips.
# 6: each camera's `.mp4.moov` payload became its `.mp4.index.arrow` index artifact, which its
# output index row names in place of the nested metadata and frames.
# 5: clip.whole_session joined the contract, because it decides whether a span
# is tiled by duration_s or is the whole session -- an entirely different clip
# for the same source, not a corrected rendering of the one duration_s already
# names. Without it, a rerun that flips the flag on a published dataset could
# only be told apart by episode_id, which differs for every geometry except
# the degenerate case where a session is exactly one duration_s clip long.
# 4: a camera's allow_pts_fallback joined the contract, because it decides
# whether the camera can produce output at all and which clock its timeline
# came from -- result-defining, not execution tuning, so a rerun that flips it
# must not reconcile against episodes planned under the old setting.
# 3: how an MCAP sensor is sampled joined the contract, because a sensor placed
# on the grid produces different bytes under each policy.
# 2: MCAP sensors joined the contract. A clip published under version 1 was cut
# from cameras alone, so it cannot be said to satisfy a config that also asks for
# a trajectory.
#
# 6: ordered camera timestamp preferences replace the PTS fallback switch.
SPLIT_CONTRACT_DIGEST_VERSION = 7

# Bump when materialization digest inputs or rules change, so incompatible fingerprints stay distinct.
MATERIALIZATION_DIGEST_VERSION = 4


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
    """Hash result-defining camera, sensor, sampling, and encoding settings."""
    return canonical_digest(
        {
            "kind": "multimodal-av-split-contract",
            "split_contract_digest_version": SPLIT_CONTRACT_DIGEST_VERSION,
            "media_contract_version": MEDIA_CONTRACT_VERSION,
            "clip": {
                # Absent rather than fixed in whole-session mode: plan_common_spans
                # never reads it there, so binding it would make an operator's
                # leftover duration_s trigger a needless re-split of every
                # already-published whole-session episode.
                **({} if config.clip.whole_session else {"duration_ns": clip_duration_ns(config)}),
                "sampling_fps": config.clip.sampling_fps,
                "whole_session": config.clip.whole_session,
            },
            # Index input can change the camera timeline and therefore frame selection.
            # Keep the digest key stable across the config field rename.
            "index_manifest_uri": config.input.mp4_index_uri,
            "cameras": [
                {
                    "camera_key": key,
                    "sensor_type": camera.sensor_type,
                    "uri_pattern": camera.uri_pattern,
                    "required": camera.required,
                    "camera_alignment_fields": camera.camera_alignment_fields,
                }
                for key, camera in sorted(config.cameras.items())
            ],
            # Every sensor that puts an artifact in a clip, so adding one makes
            # published clips stale rather than leaving them reconciling as
            # canonical against a contract they no longer satisfy. ``topic``
            # belongs here for the same reason: the same clip cut from a
            # different topic is different bytes under an unchanged identity.
            "mcap_sensors": [
                {
                    "sensor_key": key,
                    "sensor_type": sensor.sensor_type,
                    "uri_pattern": sensor.uri_pattern,
                    "required": sensor.required,
                    "topic": sensor.topic,
                    # How a sensor is placed on the grid decides what its clip
                    # holds, not merely how it was produced: the same span under
                    # nearest selection and under interpolation is different
                    # bytes. So is the bound, which decides which clips exist at
                    # all by refusing the ones it will not serve.
                    "sampling": sensor.sampling,
                    "sampling_bound_ns": sensor.sampling_bound_ns,
                }
                for key, sensor in sorted(config.mcap_sensors.items())
            ],
            "video": {
                "max_delta_ns": config.video.max_delta_ns,
                "encoder": {
                    "video_encoder": config.video.encoder.video_encoder,
                    "video_bitrate": config.video.encoder.video_bitrate,
                    "gop_size": config.video.encoder.gop_size,
                    "faststart": config.video.encoder.faststart,
                },
            },
        }
    )


def make_materialization_digest(  # noqa: PLR0913 -- every input is a normative digest field
    *,
    episode_id: str,
    split_clip_id: str,
    split_contract_digest: str,
    sampling_fps: int,
    row_count: int,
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
            "sampling_fps": sampling_fps,
            "row_count": row_count,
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
                }
                for sensor in sorted(sensor_media or [], key=lambda sensor: str(sensor["sensor_key"]))
            ],
        }
    )
