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

"""Plan session coverage into episode rows with source references and timeline hashes."""

from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa

from cosmos_curator.core.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.core.sensors.sampling.sampler import find_closest_indices
from cosmos_curator.core.sensors.types.types import TimestampSource
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.next.recipes.multimodal_split.config import (
    SENSOR_TYPE_CAMERA,
    ResolvedMultimodalSplitConfig,
)
from cosmos_curator.next.recipes.multimodal_split.grids import (
    clip_duration_ns,
    plan_clip_spans,
    sampling_grid_ns,
    timeline_end_ns,
)
from cosmos_curator.next.recipes.multimodal_split.identities import (
    MEDIA_CONTRACT_VERSION,
    make_clip_id,
    make_episode_id,
    make_source_id,
    make_split_contract_digest,
)
from cosmos_curator.next.recipes.multimodal_split.index_input import indexed_timeline, timeline_sha256
from cosmos_curator.next.recipes.multimodal_split.records import RECORD_SCHEMA_VERSION
from cosmos_curator.next.recipes.multimodal_split.recovery import SESSION_CONTROL_SCHEMA, session_control
from cosmos_curator.next.recipes.multimodal_split.reports import (
    InputDataError,
    log_failures,
    terminal_failure,
    write_plan_errors,
)
from cosmos_curator.next.recipes.multimodal_split.storage import (
    list_relative_files,
    load_mcap_bounds,
    resolve_sensor_pattern,
)

_PLANNED_SPAN_STRUCT = pa.struct(
    [
        pa.field("clip_id", pa.string(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("source_session_id", pa.large_string(), nullable=False),
        pa.field("source_session_location", pa.large_string(), nullable=False),
        pa.field("start_ns", pa.int64(), nullable=False),
        pa.field("exclusive_end_ns", pa.int64(), nullable=False),
        pa.field("sampling_fps", pa.int32(), nullable=False),
        pa.field("expected_row_count", pa.int64(), nullable=False),
        pa.field("timestamp_source", pa.string(), nullable=False),
        pa.field("record_schema_version", pa.int32(), nullable=False),
        pa.field("media_contract_version", pa.int32(), nullable=False),
        pa.field("split_contract_digest", pa.string(), nullable=False),
        pa.field(
            "planned_camera_keys",
            pa.large_list(pa.field("item", pa.string(), nullable=False)),
            nullable=False,
        ),
        pa.field(
            "planned_sensor_keys",
            pa.large_list(pa.field("item", pa.string(), nullable=False)),
            nullable=False,
        ),
    ]
)

_SOURCE_STRUCT = pa.struct(
    [
        pa.field("sensor_key", pa.string(), nullable=False),
        pa.field("sensor_uri", pa.large_string(), nullable=False),
        pa.field("sensor_type", pa.string(), nullable=False),
        pa.field("mp4_index_uri", pa.large_string()),
        pa.field("camera_alignment_field", pa.string()),
        pa.field("timeline_sha256", pa.string()),
    ]
)
PLANNING_RESULT_SCHEMA = pa.schema(
    [
        pa.field("source_session_id", pa.large_string(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("episode", _PLANNED_SPAN_STRUCT),
        pa.field("sources", pa.large_list(pa.field("item", _SOURCE_STRUCT, nullable=False))),
    ]
)


def open_cameras(
    session_id: str,
    session_uri: str,
    session_paths: list[str],
    *,
    config: ResolvedMultimodalSplitConfig,
    storage_profile: str,
) -> tuple[dict[str, str], dict[str, npt.NDArray[np.int64]], dict[str, str], list[dict[str, Any]]]:
    """Return resolved camera URIs, indexed timelines, selected clocks, and failures.

    Missing optional cameras are omitted. Missing required cameras and known
    index defects produce sensor-specific data failures. Infrastructure and
    unclassified errors propagate. External timestamp sidecars are ignored.
    """
    index_lookup = Mp4IndexLookup.open_required(config.input.mp4_index_uri, storage_profile=storage_profile)
    sensor_uris: dict[str, str] = {}
    timelines: dict[str, npt.NDArray[np.int64]] = {}
    alignment_fields: dict[str, str] = {}
    failures: list[dict[str, Any]] = []
    for key, camera in config.cameras.items():
        # Resolving and reading are separate because only the first can say the
        # camera is not in this session. A camera that resolved and then failed
        # to read is a fault whatever ``required`` says: a recording with video
        # and no timestamps is a broken camera, not an absent one.
        try:
            uri = resolve_sensor_pattern(
                session_uri, camera.uri_pattern, storage_profile=storage_profile, session_paths=session_paths
            )
        except FileNotFoundError as error:
            if camera.required:
                failures.append(terminal_failure(session_id, key, None, "open_sensor", InputDataError(str(error))))
            continue
        except ValueError as error:
            failures.append(terminal_failure(session_id, key, None, "open_sensor", InputDataError(str(error))))
            continue
        try:
            try:
                index, metadata = index_lookup.require_index_for(uri, storage_profile=storage_profile)
            except (ValueError, FileNotFoundError) as error:
                raise InputDataError(str(error)) from error
            assert camera.camera_alignment_fields is not None
            timeline, alignment_field = indexed_timeline(
                index, metadata, alignment_fields=camera.camera_alignment_fields
            )
        except Exception as error:  # noqa: BLE001 -- one unreadable timeline is one failed sensor
            failures.append(terminal_failure(session_id, key, None, "open_sensor", error))
            continue
        timelines[key] = timeline
        sensor_uris[key] = uri
        alignment_fields[key] = alignment_field

    if not sensor_uris and not failures:
        no_camera = InputDataError("no configured camera could be opened")
        failures.append(terminal_failure(session_id, None, None, "open_sensor", no_camera))
    return sensor_uris, timelines, alignment_fields, failures


def open_mcap_sensors(
    session_id: str,
    session_uri: str,
    session_paths: list[str],
    *,
    config: ResolvedMultimodalSplitConfig,
    storage_profile: str,
) -> tuple[dict[str, str], dict[str, tuple[int, int]], list[dict[str, Any]]]:
    """Return resolved MCAP URIs, inclusive topic bounds, and sensor-specific failures.

    Missing optional sensors are omitted. Known data failures produce diagnostics;
    infrastructure and unclassified errors propagate. Payloads are not decoded.
    """
    sensor_uris: dict[str, str] = {}
    bounds: dict[str, tuple[int, int]] = {}
    failures: list[dict[str, Any]] = []
    for key, sensor in config.mcap_sensors.items():
        try:
            uri = resolve_sensor_pattern(
                session_uri, sensor.uri_pattern, storage_profile=storage_profile, session_paths=session_paths
            )
        except FileNotFoundError as error:
            if sensor.required:
                failures.append(terminal_failure(session_id, key, None, "open_sensor", InputDataError(str(error))))
            continue
        except ValueError as error:
            failures.append(terminal_failure(session_id, key, None, "open_sensor", InputDataError(str(error))))
            continue
        try:
            bounds[key] = load_mcap_bounds(
                uri,
                sensor.topic,
                storage_profile=storage_profile,
                read_buffer_bytes=config.execution.read_buffer_bytes,
            )
        except Exception as error:  # noqa: BLE001 -- one unreadable sensor is one failed sensor
            failures.append(terminal_failure(session_id, key, None, "open_sensor", error))
            continue
        sensor_uris[key] = uri
    return sensor_uris, bounds, failures


def span_planner(
    item: dict[str, Any],
    *,
    config: ResolvedMultimodalSplitConfig,
    storage_profile: str = "default",
) -> list[dict[str, Any]]:
    """Return servable episode plans and persist the session's planning failures."""
    plans, failures = _plan_session(item, config=config, storage_profile=storage_profile)
    write_plan_errors(
        str(item["source_session_id"]), failures, output_path=config.output.path, storage_profile=storage_profile
    )
    return plans


def _plan_session(
    item: dict[str, Any], *, config: ResolvedMultimodalSplitConfig, storage_profile: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return servable plans and diagnostics, including sessions with no servable episodes."""
    session_id = str(item["source_session_id"])
    session_uri = str(item["session_uri"])

    # One listing for the whole rig. Resolving twelve wildcard patterns one at a
    # time lists the same session twelve times, which the previous comment here
    # claimed it did not.
    try:
        session_paths = list_relative_files(session_uri, profile_name=storage_profile)
    except Exception as error:  # noqa: BLE001 -- a session that cannot be listed is one failed session
        return [], [terminal_failure(session_id, None, None, "list_session", error)]

    sensor_uris, timelines, alignment_fields, failures = open_cameras(
        session_id, session_uri, session_paths, config=config, storage_profile=storage_profile
    )
    mcap_uris, mcap_bounds, mcap_failures = open_mcap_sensors(
        session_id, session_uri, session_paths, config=config, storage_profile=storage_profile
    )
    failures.extend(mcap_failures)

    # All or nothing across the sensors declared required: a clip is one moment
    # across everything the rig promised, so a session missing one produces no
    # clips rather than clips missing a modality.
    if failures:
        return [], failures

    try:
        spans = plan_common_spans(timelines, config, bounds=mcap_bounds)
    except Exception as error:  # noqa: BLE001 -- a rig whose views never overlap is one failed session
        return [], [terminal_failure(session_id, None, None, "plan_spans", error)]

    # Where the session is, not what it is called: two prefixes can each hold a
    # ``session-000``, and the name alone would key both into the same clips.
    source_id = make_source_id(session_uri)
    servable, refused = partition_by_coverage(spans, timelines, config, session_id, source_id)
    if not servable:
        return [], refused

    # The cameras that resolved, not the cameras configured. An optional one that
    # did not open is absent from the clip, and naming it here would promise a
    # view no manifest or episode can deliver.
    camera_keys = sorted(sensor_uris)
    mcap_keys = sorted(mcap_uris)
    split_contract_digest = make_split_contract_digest(config)
    # A clip is one moment across everything the rig promised, so one camera
    # reading its timeline from container PTS instead of a sensor clock marks
    # the whole episode CONTAINER_PTS -- there is no per-camera timestamp_source
    # on the row for a mixed episode to carry.
    timestamp_source = (
        TimestampSource.CONTAINER_PTS
        if any(field in ("pts_ns", "edited_pts_ns") for field in alignment_fields.values())
        else TimestampSource.SENSOR
    )
    planned: list[dict[str, Any]] = []
    for span in servable:
        entry: dict[str, Any] = {
            "clip_id": make_clip_id(source_id, span),
            "episode_id": make_episode_id(source_id, span),
            "source_id": source_id,
            "source_session_id": session_id,
            "source_session_location": session_uri,
            "start_ns": span.start_ns,
            "exclusive_end_ns": span.end_ns,
            "sampling_fps": config.clip.sampling_fps,
            # The delivered half-open grid is authoritative. Publication
            # regenerates it so a carried row count cannot diverge silently.
            "expected_row_count": len(sampling_grid_ns(span, config)),
            "timestamp_source": timestamp_source.value,
            "record_schema_version": RECORD_SCHEMA_VERSION,
            "media_contract_version": MEDIA_CONTRACT_VERSION,
            "split_contract_digest": split_contract_digest,
            "planned_camera_keys": camera_keys,
            # The non-camera sensors this clip is expected to carry, so assembly
            # can tell a trajectory that was never asked for from one that was
            # asked for and never written.
            "planned_sensor_keys": mcap_keys,
        }
        planned.append(entry)
    sources = [
        {
            "sensor_key": key,
            "sensor_uri": sensor_uris[key],
            "sensor_type": SENSOR_TYPE_CAMERA,
            "mp4_index_uri": config.input.mp4_index_uri,
            "camera_alignment_field": alignment_fields[key],
            "timeline_sha256": timeline_sha256(timelines[key]),
        }
        for key in camera_keys
    ] + [
        {
            "sensor_key": key,
            "sensor_uri": mcap_uris[key],
            "sensor_type": config.sensors[key].sensor_type,
        }
        for key in mcap_keys
    ]
    return [
        {
            "source_session_id": session_id,
            "episode_id": entry["episode_id"],
            "episode": entry,
            "sources": sources,
        }
        for entry in planned
    ], refused


EPISODES_PER_GROUP = 4
EPISODE_GROUP_SCHEMA = pa.schema(
    [
        pa.field("episode_plans", pa.large_list(pa.struct(PLANNING_RESULT_SCHEMA)), nullable=False),
        pa.field("session_control", pa.struct(SESSION_CONTROL_SCHEMA)),
    ]
)


def can_share_camera_pass(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    """Require contiguous episodes from the same session and identical sensor sources."""
    return bool(
        current["source_session_id"] == previous["source_session_id"]
        and current["sources"] == previous["sources"]
        and current["episode"]["start_ns"] == previous["episode"]["exclusive_end_ns"]
    )


def group_episode_plans(plans: pa.Table) -> pa.Table:
    """Group at most four contiguous episodes with identical sources; never cross sessions."""
    groups: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    for plan in plans.to_pylist():
        if current and (len(current) == EPISODES_PER_GROUP or not can_share_camera_pass(current[-1], plan)):
            groups.append({"episode_plans": current})
            current = []
        current.append(plan)
    if current:
        groups.append({"episode_plans": current})
    return pa.Table.from_pylist(groups, schema=EPISODE_GROUP_SCHEMA)


def plan_episodes_batch(
    sessions: pa.Table,
    *,
    config: ResolvedMultimodalSplitConfig,
    storage_profile: str = "default",
) -> pa.Table:
    """Emit bounded episode groups, including each session's partial final group."""
    groups = []
    for session in sessions.to_pylist():
        plans, failures = _plan_session(session, config=config, storage_profile=storage_profile)
        write_plan_errors(
            str(session["source_session_id"]), failures, output_path=config.output.path, storage_profile=storage_profile
        )
        log_failures(failures)
        groups.extend(group_episode_plans(pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA)).to_pylist())
        groups.append(
            {
                "episode_plans": [],
                "session_control": session_control(session, plans, failures, config=config),
            }
        )
    return pa.Table.from_pylist(groups, schema=EPISODE_GROUP_SCHEMA)


def plan_common_spans(
    timelines: dict[str, npt.NDArray[np.int64]],
    config: ResolvedMultimodalSplitConfig,
    *,
    bounds: dict[str, tuple[int, int]] | None = None,
) -> tuple[Span, ...]:
    """Tile the sensors' common time window into full-duration spans.

    Camera timelines and inclusive MCAP bounds determine the overlap. A shorter
    tail is dropped. Whole-session mode returns the common window as one span.
    """
    starts = [int(timestamps[0]) for timestamps in timelines.values()]
    ends = [timeline_end_ns(timestamps) for timestamps in timelines.values()]
    for first_ns, last_ns in (bounds or {}).values():
        starts.append(first_ns)
        # Exclusive, like a timeline's end: the last message is an instant, and a
        # span ending on it would be asking for one that has not arrived.
        ends.append(last_ns + 1)
    start_ns, end_ns = max(starts), min(ends)
    if end_ns <= start_ns:
        msg = f"Sensor timelines have no common coverage: start_ns={start_ns}, end_ns={end_ns}"
        raise InputDataError(msg)
    if config.clip.whole_session:
        return (Span(start_ns=start_ns, end_ns=end_ns),)
    return plan_clip_spans(start_ns=start_ns, end_ns=end_ns, duration_ns=clip_duration_ns(config))


def partition_by_coverage(
    spans: tuple[Span, ...],
    timelines: dict[str, npt.NDArray[np.int64]],
    config: ResolvedMultimodalSplitConfig,
    session_id: str,
    source_id: str,
) -> tuple[tuple[Span, ...], list[dict[str, Any]]]:
    """Return spans covered by every camera and diagnostic records for refused spans.

    Each grid timestamp must have a source frame within ``video.max_delta_ns``
    on every camera. Failure records include the session, sensor, and clip IDs.
    """
    servable: list[Span] = []
    refused: list[dict[str, Any]] = []
    for span in spans:
        references = sampling_grid_ns(span, config)
        missing = first_uncovered(references, timelines, config.video.max_delta_ns)
        if missing is None:
            servable.append(span)
            continue
        key, worst_ns = missing
        error = AlignmentError(
            AlignmentFailureReason.TOLERANCE_EXCEEDED,
            f"camera {key!r} cannot serve this moment: its nearest source frame is {worst_ns} ns from a "
            f"reference, further than the {config.video.max_delta_ns} ns the rig was given",
            sensor_id=key,
            align_timestamps_ns=references,
        )
        refused.append(terminal_failure(session_id, key, span, "coverage", error, make_clip_id(source_id, span)))
    return tuple(servable), refused


def first_uncovered(
    references_ns: npt.NDArray[np.int64],
    timelines: dict[str, npt.NDArray[np.int64]],
    max_delta_ns: int,
) -> tuple[str, int] | None:
    """Return the first camera that cannot reach every reference, and by how far."""
    for key, timestamps in timelines.items():
        serving = timestamps[find_closest_indices(timestamps, references_ns)]
        worst_ns = max(int(abs(int(left) - int(right))) for left, right in zip(serving, references_ns, strict=True))
        if worst_ns > max_delta_ns:
            return key, worst_ns
    return None
