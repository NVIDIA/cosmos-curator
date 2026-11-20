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

"""Construct URIs for session and clip artifacts."""

from cosmos_curator.next.utils.uris import join_location

SESSIONS_PREFIX = "sessions"


def slashed(location: str) -> str:
    """Return location with a trailing slash."""
    return location if location.endswith("/") else f"{location}/"


def resolve_sensor_uri(session_uri: str, uri_pattern: str) -> str:
    """Join a sensor's session-relative pattern onto a session URI."""
    return join_location(session_uri, uri_pattern)


def session_relative_path(session_uri: str, location: str) -> str:
    """Require a nonempty, traversal-free path within its source session."""
    prefix = slashed(session_uri)
    if not location.startswith(prefix):
        msg = f"Source {location} is outside session {session_uri}"
        raise ValueError(msg)
    relative = location[len(prefix) :]
    if not relative or any(part in ("", ".", "..") for part in relative.split("/")):
        msg = "Session-relative paths must contain nonempty segments without traversal"
        raise ValueError(msg)
    return relative


def clip_index_path(session_uri: str, media_uri: str, source_index_uri: str) -> str:
    """Preserve session-local index paths; place external input indexes under index/<media path>."""
    if source_index_uri.startswith(slashed(session_uri)):
        return session_relative_path(session_uri, source_index_uri)
    return f"index/{session_relative_path(session_uri, media_uri)}.index.arrow"


def clip_media_uri(clip_dir: str, session_uri: str, source_uri: str) -> str:
    """Place source-relative media under the output clip directory."""
    return f"{clip_dir}/{session_relative_path(session_uri, source_uri)}"


def clip_dir_uri(output_path: str, session_id: str, clip_id: str) -> str:
    """Return the directory holding one clip's artifacts."""
    return join_location(output_path, f"{SESSIONS_PREFIX}/{session_id}/{clip_id}")
