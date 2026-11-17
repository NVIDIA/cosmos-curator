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


def clip_media_uri(clip_dir: str, sensor_key: str, suffix: str = ".mp4") -> str:
    """Return <clip_dir>/<sensor_key><suffix>."""
    return f"{clip_dir}/{sensor_key}{suffix}"


def clip_dir_uri(output_path: str, session_id: str, clip_id: str) -> str:
    """Return the directory holding one clip's artifacts."""
    return join_location(output_path, f"{SESSIONS_PREFIX}/{session_id}/{clip_id}")
