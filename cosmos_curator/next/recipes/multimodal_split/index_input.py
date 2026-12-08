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

"""Choose and validate indexed timelines for multimodal splitting."""

import hashlib
from typing import Any

import numpy as np
import numpy.typing as npt

from cosmos_curator.core.utils.storage.storage_utils import get_lance_storage_options
from cosmos_curator.next.recipes.multimodal_split.config import MultimodalSplitSensorConfig
from cosmos_curator.next.recipes.multimodal_split.reports import InputDataError
from cosmos_curator.next.utils.lance_fragment_recovery import sql_string_literal
from cosmos_curator.next.utils.lance_utils import open_dataset
from cosmos_curator.next.utils.media_reader import MediaObjectReader
from cosmos_curator.next.utils.uris import normalize_location
from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.containers.mcap.index import McapIndex
from cosmos_curator.sensors.containers.mcap.index_artifact import McapIndexArtifact, read_index_artifact
from cosmos_curator.sensors.containers.mp4.index import IndexedVideo, Mp4FrameIndex, Mp4Index, Mp4Metadata
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data._validation import require_1d, require_nondecreasing


def mcap_catalog_rows(uri: str, session_uri: str, *, storage_profile: str) -> dict[str, dict[str, Any]]:
    """Read one session's immutable MCAP index records without opening source recordings."""
    dataset = open_dataset(uri, storage_options=get_lance_storage_options(uri, profile_name=storage_profile))
    if dataset is None:
        msg = f"Configured mcap-index manifest does not exist: {uri}"
        raise FileNotFoundError(msg)
    prefix = sql_string_literal(normalize_location(session_uri).rstrip("/") + "/")
    rows = dataset.to_table(filter=f"starts_with(source_uri, {prefix})").to_pylist()
    result = {}
    for row in rows:
        location = normalize_location(row["source_uri"])
        if location in result:
            msg = f"Duplicate MCAP index records for {location}"
            raise InputDataError(msg)
        result[location] = row
    return result


def read_mcap_artifact(uri: str, *, reader: MediaObjectReader) -> McapIndexArtifact:
    """Load a measurement index through the shared media transport."""
    with reader.local_path(uri) as local:
        return read_index_artifact(local.read_bytes())


def read_episode_sensor_index(
    episode: dict[str, Any],
    descriptor: dict[str, Any],
    *,
    reader: MediaObjectReader,
    max_bytes: int,
    clock_mapping: ClockMapping | None = None,
) -> tuple[McapIndex, TimeAxis]:
    """Validate the exact supplied sensor index and its measurement clock before decoding."""
    payload = reader.read(descriptor["index_uri"], max_bytes=max_bytes, expected_sha256=descriptor["index_sha256"])
    artifact = read_index_artifact(payload)
    if (
        artifact.source_id != normalize_location(descriptor["media_location"])
        or artifact.source_size_bytes != descriptor["media_size_bytes"]
    ):
        msg = "Sensor index identifies different media"
        raise ValueError(msg)
    index = artifact.mcap_index()
    stream = index.stream_indexes[descriptor["channel_id"]]
    axis = TimeAxis("sensor_timestamp_ns", stream.time_axes["sensor_timestamp_ns"])
    clock = axis.clock
    times = stream.timestamps_ns(axis)
    if clock_mapping is not None:
        if clock_mapping.source_clock != clock:
            msg = "Sensor mapping source clock differs from its measurement index"
            raise ValueError(msg)
        clock = clock_mapping.target_clock
        times = clock_mapping.map(times)
    if clock != episode["timestamp_clock"]:
        msg = "Sensor measurement clock differs from the episode clock; supply an explicit clock mapping"
        raise ValueError(msg)
    if np.any(times < episode["start_ns"]) or np.any(times >= episode["exclusive_end_ns"]):
        msg = "Sensor index contains measurements outside its episode interval"
        raise ValueError(msg)
    return index, axis


def indexed_mcap_channel(artifact: McapIndexArtifact, sensor: MultimodalSplitSensorConfig) -> int:
    """Require one indexed channel and a complete, nondecreasing declared timeline."""
    index = artifact.mcap_index()
    matches = [
        channel_id
        for channel_id, stream in index.stream_indexes.items()
        if (sensor.channel_id is None or channel_id == sensor.channel_id)
        and (sensor.topic is None or stream.metadata.name == sensor.topic)
    ]
    if len(matches) != 1:
        msg = f"Expected one indexed MCAP channel, found {len(matches)}; choose topic or channel_id explicitly"
        raise InputDataError(msg)
    channel_id = matches[0]
    axis = TimeAxis(sensor.time_axis.field, sensor.time_axis.clock)
    try:
        times = index.stream_indexes[channel_id].timestamps_ns(axis)
        validate_timeline(times, observation_count=len(index.stream_indexes[channel_id].locations))
    except ValueError as error:
        raise InputDataError(str(error)) from error
    if not len(times):
        msg = "MCAP channel has no observations"
        raise InputDataError(msg)
    return channel_id


def indexed_timeline(
    index: Mp4FrameIndex, metadata: Mp4Metadata, *, time_axis: TimeAxis
) -> tuple[npt.NDArray[np.int64], str]:
    """Read one explicitly declared camera time axis in presentation order."""
    try:
        timeline = Mp4Index(IndexedVideo(index, metadata, b""), {time_axis.field: time_axis.clock}).timestamps_ns(
            time_axis
        )
    except ValueError as error:
        raise InputDataError(str(error)) from error
    validate_timeline(timeline, observation_count=len(index))
    if len(timeline) > 1 and timeline[0] == timeline[-1]:
        msg = "camera timeline has multiple frames with identical timestamps"
        raise InputDataError(msg)
    return timeline, time_axis.field


def validate_timeline(timeline: npt.NDArray[np.int64], *, observation_count: int) -> None:
    """Require one nondecreasing timeline value per indexed observation."""
    try:
        require_1d("indexed timeline", timeline, np.int64)
        require_nondecreasing("indexed timeline", timeline)
    except ValueError as error:
        raise InputDataError(str(error)) from error
    if len(timeline) != observation_count:
        msg = f"indexed timeline has {len(timeline)} timestamps for {observation_count} indexed observations"
        raise InputDataError(msg)


def timeline_sha256(timeline: npt.NDArray[np.int64]) -> str:
    """Return the SHA-256 of the timeline's little-endian int64 bytes."""
    return hashlib.sha256(timeline.astype("<i8", copy=False).tobytes()).hexdigest()


def mp4_artifact_locations(uri: str, session_uri: str, *, storage_profile: str) -> dict[str, str]:
    """Read source artifact locations needed to preserve one session's index layout."""
    dataset = open_dataset(uri, storage_options=get_lance_storage_options(uri, profile_name=storage_profile))
    if dataset is None:
        msg = f"Configured mp4-index manifest does not exist: {uri}"
        raise FileNotFoundError(msg)
    prefix = sql_string_literal(normalize_location(session_uri).rstrip("/") + "/")
    rows = dataset.to_table(
        columns=["media_location", "index_location"], filter=f"starts_with(media_location, {prefix})"
    )
    return {normalize_location(row["media_location"]): row["index_location"] for row in rows.to_pylist()}
