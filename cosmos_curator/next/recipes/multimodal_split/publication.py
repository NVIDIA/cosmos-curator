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

"""Episode assembly and bounded canonical Lance publication."""

import json
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from typing import Any

import pyarrow as pa

from cosmos_curator.core.sensors.types.types import TimestampSource
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split.config import SENSOR_TYPE_CAMERA
from cosmos_curator.next.recipes.multimodal_split.lance_sink import write_episode_fragment
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA, EpisodeFacts, build_episode_record
from cosmos_curator.next.recipes.multimodal_split.reports import failure, write_sensor_errors
from cosmos_curator.next.recipes.multimodal_split.storage import retry_storage

_COMPLETE = "complete"
_DROPPED = "dropped"

ASSEMBLY_RESULT_SCHEMA = pa.schema(
    [
        pa.field("assembly_status", pa.string(), nullable=False),
        pa.field("failures_json", pa.large_string()),
        pa.field("camera_clips_written", pa.int64(), nullable=False),
        pa.field("camera_clip_bytes", pa.int64(), nullable=False),
        # Counted apart from the cameras rather than folded in. A trajectory is
        # not a clip of its own -- it rides along with one -- so adding it to the
        # camera total would report more clips than the run produced, and
        # dividing the bytes would hide that video is nearly all of them.
        pa.field("sensor_clips_written", pa.int64(), nullable=False),
        pa.field("sensor_clip_bytes", pa.int64(), nullable=False),
        *[pa.field(field.name, field.type, nullable=True, metadata=field.metadata) for field in EPISODE_SCHEMA],
    ]
)

PUBLICATION_RESULT_SCHEMA = pa.schema(
    [
        pa.field("candidate_json", pa.large_string(), nullable=False),
        pa.field("episode_count", pa.int64(), nullable=False),
    ]
)


@dataclass(frozen=True)
class PublicationSummary:
    """Canonical publication results for one invocation."""

    episodes_newly_published: int
    episodes_dropped: int
    camera_clips_written: int
    clip_bytes: int
    sensor_clips_written: int = 0
    sensor_clip_bytes: int = 0
    episodes_lance_version: int = 0


def _canonical_key_set(row: dict[str, Any], field: str, episode_id: object, label: str) -> tuple[str, ...]:
    """Require sorted, unique planned sensor keys."""
    keys = tuple(str(key) for key in row[field])
    if tuple(sorted(set(keys))) != keys:
        msg = f"Episode {episode_id} has a non-canonical planned {label} set"
        raise ValueError(msg)
    return keys


def _shared_fact_tuple(row: dict[str, Any]) -> tuple[object, ...]:
    """Return every episode fact that all camera outcomes must share."""
    return (
        int(row["record_schema_version"]),
        int(row["media_contract_version"]),
        str(row["episode_id"]),
        str(row["split_clip_id"]),
        str(row["source_id"]),
        str(row["source_session_id"]),
        str(row["source_session_location"]),
        int(row["start_ns"]),
        int(row["exclusive_end_ns"]),
        int(row["sampling_fps"]),
        int(row["expected_row_count"]),
        str(row["timestamp_source"]),
        str(row["split_contract_digest"]),
        tuple(str(key) for key in row["planned_camera_keys"]),
        tuple(str(key) for key in row["planned_sensor_keys"]),
    )


def _dropped_row(first: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Retain accounting for an incomplete episode without constructing a base row."""
    row: dict[str, Any] = {field.name: None for field in EPISODE_SCHEMA}
    row.update({field.name: first[field.name] for field in EPISODE_SCHEMA if field.name in first})
    row["row_count"] = int(first["expected_row_count"])
    failures = [error for outcome in rows for error in json.loads(outcome.get("failures_json") or "[]")]
    return {
        "assembly_status": _DROPPED,
        "failures_json": json.dumps(failures) if failures else None,
        "camera_clips_written": _written(rows, camera=True),
        "camera_clip_bytes": _written_bytes(rows, camera=True),
        "sensor_clips_written": _written(rows, camera=False),
        "sensor_clip_bytes": _written_bytes(rows, camera=False),
        **row,
    }


def _is_camera(outcome: dict[str, Any]) -> bool:
    return str(outcome["sensor_type"]) == SENSOR_TYPE_CAMERA


def _written(rows: list[dict[str, Any]], *, camera: bool) -> int:
    """Count the artifacts a dropped episode did write, so its cost is still accounted."""
    return sum(str(outcome["status"]) == "success" for outcome in rows if _is_camera(outcome) is camera)


def _written_bytes(rows: list[dict[str, Any]], *, camera: bool) -> int:
    return sum(
        int(outcome["media_size_bytes"])
        for outcome in rows
        if _is_camera(outcome) is camera and str(outcome["status"]) == "success"
    )


def _assembly_table(row: dict[str, Any]) -> pa.Table:
    return pa.Table.from_pylist([row], schema=ASSEMBLY_RESULT_SCHEMA)


def write_episode_reports(batch: pa.Table, *, output_path: str, storage_profile: str) -> pa.Table:
    """Persist episode diagnostics after processing; failures do not mark an episode complete."""
    for episode in batch.to_pylist():
        if episode["assembly_status"] == "planning_failure":
            continue
        grouped: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
        for error in json.loads(episode["failures_json"] or "[]"):
            grouped[error["sensor_key"]].append(error)
        for sensor_key, failures in grouped.items():
            retry_storage(
                partial(
                    write_sensor_errors,
                    str(episode["source_session_id"]),
                    sensor_key,
                    failures,
                    output_path=output_path,
                    storage_profile=storage_profile,
                    clip_id=str(episode["split_clip_id"]),
                    episode_id=str(episode["episode_id"]),
                ),
                attempts=None,
            )
    return batch


def stage_episode_batch(batch: pa.Table, *, uri: str, storage_profile: str) -> pa.Table:
    """Stage one bounded block of complete episode rows on a Ray worker."""
    statuses = {str(value) for value in batch["assembly_status"].to_pylist()}
    if statuses != {_COMPLETE}:
        msg = f"Episode publication received assembly states {sorted(statuses)}"
        raise ValueError(msg)
    episodes = batch.select(EPISODE_SCHEMA.names).cast(EPISODE_SCHEMA)
    candidate = retry_storage(
        partial(write_episode_fragment, episodes, uri=uri, storage_profile=storage_profile), attempts=None
    )
    if candidate is None:
        msg = "Episode publication received an empty complete block"
        raise ValueError(msg)
    return pa.Table.from_pylist(
        [{"candidate_json": candidate, "episode_count": episodes.num_rows}],
        schema=PUBLICATION_RESULT_SCHEMA,
    )


def assemble_sensor_outcomes(batch: pa.Table) -> pa.Table:  # noqa: C901, PLR0912 -- validate and assemble episode terminal states
    """Join one episode's expected sensor set with terminal upload outcomes, including all-failed work."""
    rows = batch.to_pylist()
    if rows and rows[0]["status"] == "planning_failure":
        return _assemble_planning_failures(rows)
    controls = [r for r in rows if r["sensor_type"] == "expectation"]
    if not controls or any(r != controls[0] for r in controls[1:]):
        msg = "Episode assembly requires one consistent planning expectation"
        raise ValueError(msg)
    expected = controls[0]
    if expected["status"] not in {"expected", "manifest_failure"}:
        msg = f"Invalid episode expectation status: {expected['status']}"
        raise ValueError(msg)
    expected_facts = _shared_fact_tuple(expected)
    if any(_shared_fact_tuple(row) != expected_facts for row in rows):
        msg = "Sensor outcomes conflict with their episode's planning expectation"
        raise ValueError(msg)
    planned_cameras = _canonical_key_set(expected, "planned_camera_keys", expected["episode_id"], "camera")
    planned_sensors = _canonical_key_set(expected, "planned_sensor_keys", expected["episode_id"], "sensor")
    if not planned_cameras:
        msg = "Episode expectation has a non-canonical planned camera set"
        raise ValueError(msg)
    by_sensor: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["sensor_type"] == "expectation":
            continue
        key = _terminal_sensor_key(row, planned_cameras, planned_sensors)
        if key in by_sensor and by_sensor[key] != row:
            msg = f"Conflicting outcomes for episode {row['episode_id']} sensor {key}"
            raise ValueError(msg)
        by_sensor[key] = row
    outcomes = list(by_sensor.values())
    missing = set(planned_cameras + planned_sensors) - set(by_sensor)
    if missing:
        errors = json.loads(expected["failures_json"] or "[]")
        errors.append(
            failure(
                expected["source_session_id"],
                None,
                Span(start_ns=expected["start_ns"], end_ns=expected["exclusive_end_ns"]),
                "assemble_episode",
                ValueError(f"Missing sensor outcomes: {', '.join(sorted(missing))}"),
                expected["split_clip_id"],
            )
        )
        expected = {**expected, "failures_json": json.dumps(errors)}
    if missing or expected["status"] == "manifest_failure" or any(row["status"] == "failure" for row in outcomes):
        return _assembly_table(_dropped_row(expected, [*outcomes, expected]))
    camera_media: list[dict[str, Any]] = []
    sensor_media: list[dict[str, Any]] = []
    for row in outcomes:
        is_camera = _is_camera(row)
        descriptor_fields = (
            "source_media_location",
            "media_location",
            "media_size_bytes",
            "media_sha256",
        ) + (
            (
                "mp4_index_uri",
                "index_sha256",
            )
            if is_camera
            else ()
        )
        if any(row[field] is None for field in descriptor_fields):
            msg = f"Successful outcome {row['sensor_key']!r} is missing artifact descriptors"
            raise ValueError(msg)
        descriptors = {field: row[field] for field in descriptor_fields}
        if is_camera:
            camera_media.append({"camera_key": str(row["sensor_key"]), **descriptors})
        else:
            sensor_media.append(
                {"sensor_key": str(row["sensor_key"]), "sensor_type": str(row["sensor_type"]), **descriptors}
            )

    facts = EpisodeFacts(
        record_schema_version=int(expected["record_schema_version"]),
        media_contract_version=int(expected["media_contract_version"]),
        episode_id=str(expected["episode_id"]),
        split_clip_id=str(expected["split_clip_id"]),
        source_id=str(expected["source_id"]),
        source_session_id=str(expected["source_session_id"]),
        source_session_location=str(expected["source_session_location"]),
        start_ns=int(expected["start_ns"]),
        exclusive_end_ns=int(expected["exclusive_end_ns"]),
        sampling_fps=int(expected["sampling_fps"]),
        row_count=int(expected["expected_row_count"]),
        timestamp_source=TimestampSource(str(expected["timestamp_source"])),
        split_contract_digest=str(expected["split_contract_digest"]),
    )
    episode = build_episode_record(facts, camera_media, sensor_media)
    return _assembly_table(
        {
            "assembly_status": _COMPLETE,
            "camera_clips_written": len(camera_media),
            "camera_clip_bytes": sum(int(row["media_size_bytes"]) for row in camera_media),
            "sensor_clips_written": len(sensor_media),
            "sensor_clip_bytes": sum(int(row["media_size_bytes"]) for row in sensor_media),
            **episode,
        }
    )


def _terminal_sensor_key(row: dict[str, Any], cameras: tuple[str, ...], sensors: tuple[str, ...]) -> str:
    key: str = row["sensor_key"]
    if key not in (cameras if _is_camera(row) else sensors):
        msg = f"Unexpected sensor outcome {key!r} for episode {row['episode_id']}"
        raise ValueError(msg)
    if row["status"] not in {"success", "failure"}:
        msg = f"Nonterminal sensor outcome for episode {row['episode_id']}"
        raise ValueError(msg)
    return key


def _assemble_planning_failures(rows: list[dict[str, Any]]) -> pa.Table:
    if (
        rows[0]["sensor_type"] != "planning"
        or not rows[0]["episode_id"].startswith("planning:")
        or any(row != rows[0] for row in rows)
        or not json.loads(rows[0]["failures_json"] or "[]")
    ):
        msg = "Planning diagnostics require one consistent nonempty failure outcome"
        raise ValueError(msg)
    return _assembly_table(
        {
            "assembly_status": "planning_failure",
            "failures_json": rows[0]["failures_json"],
            "camera_clips_written": 0,
            "camera_clip_bytes": 0,
            "sensor_clips_written": 0,
            "sensor_clip_bytes": 0,
        }
    )
