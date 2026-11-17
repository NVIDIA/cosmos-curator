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

"""Constants, identities, and Lance schemas for the ``mp4-index`` recipe.

Each video's frame index and boxes live in an index artifact
(:mod:`cosmos_curator.core.sensors.mp4.index_artifact`); the manifest holds summaries and its location.
"""

import posixpath
from typing import Final, Literal, NamedTuple

import pyarrow as pa

from cosmos_curator.next.utils.identity import canonical_digest

KIND = "mp4-index"

CONTAINER_KIND_FRAGMENTED = "fragmented"
CONTAINER_KIND_NONFRAGMENTED = "nonfragmented"

#: VIDEO_MANIFEST_SCHEMA's row-shape version -- extraction_contract_id versions behavior, not shape.
RECORD_SCHEMA_VERSION = 10

#: Which indexer built a video's frames and metadata, part of ``extraction_contract_id``.
Indexer = Literal["pyav", "box_walker"]
INDEXER_PYAV: Final[Indexer] = "pyav"
#: The box walker, which indexes a video whenever an extension decodes its UUID boxes.
INDEXER_BOX_WALKER: Final[Indexer] = "box_walker"


def make_video_id(media_location: str) -> str:
    """Identify a video by where it is, not a name a directory happens to have.

    Two different videos under two different prefixes never collide just by sharing a naming
    convention, and a video that moves to another location is treated as a different video.
    """
    return canonical_digest(media_location.rstrip("/"))


class UnresolvableMediaLocationError(ValueError):
    """media_location's own path structure has too few components to derive an identity."""


def make_session_camera_id(source_session_id: str, camera_key: str) -> str:
    """Identify a logical session/camera for manifest lookups."""
    return canonical_digest([source_session_id, camera_key])


class SessionPath(NamedTuple):
    """``media_location`` split around its session directory."""

    #: Everything ahead of the session directory, without a trailing slash.
    source_root: str
    source_session_id: str
    #: Directories below the session, then the filename.
    below_session: tuple[str, ...]


def split_session_path(media_location: str, *, session_id_path_depth: int) -> SessionPath:
    """Split *media_location* at the directory ``session_id_path_depth`` levels above its filename.

    A URI's scheme and authority stay in ``source_root``; empty path segments are ignored.

    Raises:
        UnresolvableMediaLocationError: The path has no filename or too few directories.

    """
    _scheme, separator, authority_and_path = media_location.partition("://")
    path = authority_and_path.partition("/")[2] if separator else media_location
    parts = [part for part in path.split("/") if part]
    if not parts:
        msg = f"media_location {media_location!r} has no path components to derive a filename from"
        raise UnresolvableMediaLocationError(msg)
    dir_parts = parts[:-1]
    if session_id_path_depth > len(dir_parts):
        msg = (
            f"media_location {media_location!r} has only {len(dir_parts)} directory component(s), "
            f"but execution.session_id_path_depth={session_id_path_depth} needs at least that many"
        )
        raise UnresolvableMediaLocationError(msg)
    session_index = len(dir_parts) - session_id_path_depth
    below_session = tuple(parts[session_index + 1 :])
    source_root = media_location
    for _ in range(len(below_session) + 1):
        source_root = source_root.rstrip("/").rpartition("/")[0]
    return SessionPath(source_root, dir_parts[session_index], below_session)


def derive_session_and_camera(media_location: str, *, session_id_path_depth: int) -> tuple[str, str]:
    """Derive ``(source_session_id, camera_key)`` from *media_location*'s own path structure.

    ``camera_key`` is everything after ``source_session_id`` -- every remaining directory
    component plus the filename stem, not the stem alone: two videos can share a session and
    filename stem while differing only by an intermediate directory (``unit-00``/``unit-01``,
    a real independently-discovered pair), and the stem alone would conflate their logical identities.
    """
    split = split_session_path(media_location, session_id_path_depth=session_id_path_depth)
    *dir_parts, filename = split.below_session
    return split.source_session_id, "/".join([*dir_parts, posixpath.splitext(filename)[0]])


#: One complete video record: source identity, provenance, summaries, and its index artifact.
VIDEO_MANIFEST_SCHEMA = pa.schema(
    [
        pa.field("video_id", pa.string(), nullable=False),
        pa.field("source_session_id", pa.large_string(), nullable=False),
        pa.field("camera_key", pa.string(), nullable=False),
        # Hash of (source_session_id, camera_key) -- stored so a scan can filter on it via a BTREE index.
        pa.field("session_camera_id", pa.string(), nullable=False),
        pa.field("media_location", pa.large_string(), nullable=False),
        pa.field("media_size_bytes", pa.int64(), nullable=False),
        pa.field("source_width", pa.int32(), nullable=False),
        pa.field("source_height", pa.int32(), nullable=False),
        pa.field("source_frame_rate", pa.float64(), nullable=False),
        pa.field("source_frame_count", pa.int64(), nullable=False),
        pa.field("source_duration_ns", pa.int64(), nullable=False),
        pa.field("source_video_codec", pa.string(), nullable=False),
        pa.field("index_location", pa.large_string(), nullable=False),
        pa.field("container_kind", pa.string(), nullable=False),
        pa.field("record_schema_version", pa.int32(), nullable=False),
        pa.field("extraction_contract_id", pa.large_string(), nullable=False),
    ]
)


#: One row per failed attempt -- keyed by the same video_id as VIDEO_MANIFEST_SCHEMA but never
#: unique, since a video can be retried across runs. Append-only, so failure history stays
#: queryable across runs without log-scraping. No reconciliation with VIDEO_MANIFEST_SCHEMA: a row
#: here records one failed attempt, not the video's current status.
ERROR_SCHEMA = pa.schema(
    [
        pa.field("video_id", pa.string(), nullable=False),
        pa.field("media_location", pa.large_string(), nullable=False),
        # Producer-defined category (e.g. an exception class name) -- a stable,
        # queryable value. error_message is free text, for a human reading one row.
        pa.field("error_type", pa.string(), nullable=False),
        pa.field("error_message", pa.large_string(), nullable=False),
        pa.field("attempted_at", pa.timestamp("us", tz="UTC"), nullable=False),
    ]
)
