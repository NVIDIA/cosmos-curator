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

"""Sensor outcome descriptors, episode manifests, and frame iteration."""

import json
from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt

from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.reports import write_clip_manifest
from cosmos_curator.next.recipes.multimodal_split.setup import EpisodeSetup
from cosmos_curator.sensors.data.camera import CameraData


def write_episode_manifest(
    plan: dict[str, Any], config: ResolvedMultimodalSplitConfig, storage_profile: str, setup: EpisodeSetup
) -> None:
    """Persist the planned sensor set and shared episode facts."""
    entry = plan["episode"]
    write_clip_manifest(
        str(entry["source_session_id"]),
        str(entry["clip_id"]),
        Span(start_ns=int(entry["start_ns"]), end_ns=int(entry["exclusive_end_ns"])),
        entry["planned_camera_keys"],
        entry["planned_sensor_keys"],
        output_path=config.output.path,
        storage_profile=storage_profile,
        client=setup.client(config.output.path, overwrite=True),
        time_axes={
            source["sensor_key"]: {"field": source["timestamp_field"], "clock": source["timestamp_clock"]}
            for source in plan["sources"]
        },
    )


def _optional_str(value: object) -> str | None:
    """Return *value* as a string, or None where a sensor has no such artifact."""
    return None if value is None else str(value)


def sensor_outcome(
    plan: dict[str, Any],
    span: dict[str, Any],
    clip: dict[str, Any] | None,
    failures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build one terminal outcome for every planned span of one sensor."""
    if clip is None:
        success_fields: dict[str, Any] = {
            "media_location": None,
            "media_size_bytes": None,
            "media_sha256": None,
            "index_uri": None,
            "index_sha256": None,
        }
    else:
        # Only cameras carry output indexes; MCAPs are self-contained.
        success_fields = {
            "media_location": str(clip["clip_location"]),
            "media_size_bytes": int(clip["clip_bytes"]),
            "media_sha256": str(clip["media_sha256"]),
            "index_uri": _optional_str(clip["index_uri"]),
            "index_sha256": _optional_str(clip["index_sha256"]),
        }
    relevant_failures = [error for error in failures or [] if error["clip_id"] in (None, span["clip_id"])]
    return {
        "status": "success" if clip is not None else "failure",
        "failures_json": json.dumps(relevant_failures) if relevant_failures else None,
        "record_schema_version": int(span["record_schema_version"]),
        "media_contract_version": int(span["media_contract_version"]),
        "episode_id": str(span["episode_id"]),
        "split_clip_id": str(span["clip_id"]),
        "source_id": str(span["source_id"]),
        "source_session_id": str(span["source_session_id"]),
        "source_session_location": str(span["source_session_location"]),
        "start_ns": int(span["start_ns"]),
        "exclusive_end_ns": int(span["exclusive_end_ns"]),
        "timestamp_clock": str(span["timestamp_clock"]),
        "timestamp_source": str(span["timestamp_source"]),
        "split_contract_digest": str(span["split_contract_digest"]),
        "planned_camera_keys": [str(key) for key in span["planned_camera_keys"]],
        "planned_sensor_keys": [str(key) for key in span["planned_sensor_keys"]],
        "sensor_key": str(plan["sensor_key"]),
        "sensor_type": str(plan["sensor_type"]),
        "source_media_location": str(plan["sensor_uri"]),
        "source_index_uri": plan.get("source_index_uri"),
        "timestamp_field": plan.get("timestamp_field"),
        "source_channel_id": plan.get("channel_id"),
        "channel_id": clip.get("channel_id") if clip is not None else None,
        **success_fields,
    }


def decode_window(window: CameraData) -> Iterator[npt.NDArray[np.uint8]]:
    """Yield pixels while preserving decoder exceptions for failure classification."""
    for _align_ns, _source_ns, frame in window.frames():
        yield frame
