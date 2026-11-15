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

"""Clip manifests, planning reports, and failure diagnostics."""

import json
from typing import Any

from av.error import InvalidDataError
from loguru import logger
from mcap.exceptions import EndOfFile, InvalidMagic, RecordLengthLimitExceeded

from cosmos_curator.core.sensors.exceptions import AlignmentError
from cosmos_curator.core.sensors.mp4.errors import UnindexableVideoError
from cosmos_curator.core.sensors.sensors.streaming_camera_sensor import IndexRecordUnusableError
from cosmos_curator.core.sensors.utils.mcap import EmptyMcapTopicError
from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split.uris import clip_dir_uri
from cosmos_curator.next.utils.storage import write_media

_ERRORS_PREFIX = "errors"
# Named for the stage that wrote it, so a directory of them says which step of a
# run went wrong without opening one.
_PLAN_ERROR_NAME = "span_planner.json"
_MANIFEST_NAME = "clip.json"
# Long enough to name a cause, short enough that a thousand of them stay readable.
_MESSAGE_LIMIT = 500
_FAIL_CLIP = "fail_clip"
_UNCLASSIFIED = "unclassified"


def log_failures(failures: list[dict[str, Any]]) -> None:
    """Log bounded terminal diagnostics when the stage produces them."""
    for entry in failures:
        logger.warning(
            "Failed session {} clip {} sensor {} at {}: {} ({})",
            entry["source_session_id"],
            entry["clip_id"],
            entry["sensor_key"],
            entry["stage"],
            entry["message"],
            entry["category"],
        )


def errors_prefix(output_path: str) -> str:
    """Return the output prefix containing planning reports."""
    return f"{output_path.rstrip('/')}/{_ERRORS_PREFIX}"


def plan_error_uri(output_path: str, session_id: str) -> str:
    """Return where a session's planning failures are written, for a reader with the ID."""
    return f"{output_path.rstrip('/')}/{_ERRORS_PREFIX}/{session_id}/{_PLAN_ERROR_NAME}"


def write_plan_errors(
    session_id: str,
    failures: list[dict[str, Any]],
    *,
    output_path: str,
    storage_profile: str,
) -> None:
    """Write a session's planning failures; write nothing for an empty failure list."""
    if not failures:
        return
    payload = {
        "source_session_id": session_id,
        "stage": "span_planner",
        "failures": failures,
    }
    write_media(
        plan_error_uri(output_path, session_id),
        json.dumps(payload, indent=2).encode(),
        storage_profile=storage_profile,
    )


def failure(  # noqa: PLR0913 -- a diagnostic is exactly this many independent facts
    session_id: str,
    sensor_key: str | None,
    span: Span | None,
    stage: str,
    error: BaseException,
    clip_id: str | None = None,
) -> dict[str, Any]:
    """Build a bounded diagnostic record for a session or sensor failure.

    Session-level failures may omit ``sensor_key``, span bounds, and ``clip_id``.
    ``AlignmentError`` maps to ``fail_clip``; other exceptions are ``unclassified``.
    """
    return {
        "source_session_id": session_id,
        "sensor_key": sensor_key,
        "clip_id": clip_id,
        "start_ns": span.start_ns if span is not None else None,
        "exclusive_end_ns": span.end_ns if span is not None else None,
        "stage": stage,
        "category": type(error).__name__,
        "message": str(error)[:_MESSAGE_LIMIT],
        "terminal_policy": _FAIL_CLIP if isinstance(error, AlignmentError) else _UNCLASSIFIED,
    }


def write_clip_manifest(  # noqa: PLR0913 -- a clip is placed by exactly these facts
    session_id: str,
    clip_id: str,
    span: Span,
    cameras: list[str],
    sensors: list[str],
    *,
    output_path: str,
    sampling_fps: int,
    storage_profile: str,
    camera_alignment_fields: dict[str, str],
    client: StorageClient | None = None,
) -> None:
    """Write planned clip metadata to ``clip.json``; the manifest is not a completion receipt."""
    manifest = {
        "clip_id": clip_id,
        "parent_id": session_id,
        "start_ns": span.start_ns,
        "exclusive_end_ns": span.end_ns,
        "sampling_fps": sampling_fps,
        "planned_cameras": sorted(cameras),
        "planned_sensors": sorted(sensors),
        "camera_alignment_fields": camera_alignment_fields,
    }
    destination = f"{clip_dir_uri(output_path, session_id, clip_id)}/{_MANIFEST_NAME}"
    write_media(destination, json.dumps(manifest, indent=2).encode(), storage_profile=storage_profile, client=client)


class InputDataError(ValueError):
    """A classified source-data defect that retrying unchanged inputs cannot repair."""


def terminal_failure(  # noqa: PLR0913 -- matches the diagnostic contract
    session_id: str,
    sensor_key: str | None,
    span: Span | None,
    stage: str,
    error: BaseException,
    clip_id: str | None = None,
) -> dict[str, Any]:
    """Describe known data failures; propagate infrastructure and unclassified exceptions."""
    if not isinstance(
        error,
        (
            InputDataError,
            AlignmentError,
            UnindexableVideoError,
            IndexRecordUnusableError,
            EmptyMcapTopicError,
            EndOfFile,
            InvalidMagic,
            RecordLengthLimitExceeded,
            InvalidDataError,
        ),
    ):
        raise error
    return {**failure(session_id, sensor_key, span, stage, error, clip_id), "terminal_policy": _FAIL_CLIP}
