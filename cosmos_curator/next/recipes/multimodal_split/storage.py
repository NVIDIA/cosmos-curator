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

"""Recipe artifact listing, sensor matching, MCAP bounds, and storage retries."""

import fnmatch
from collections.abc import Callable

import tenacity
from loguru import logger

from cosmos_curator.core.utils.storage.storage_utils import get_files_relative, get_storage_client
from cosmos_curator.next.recipes.multimodal_split.mcap_streams import read_bounds
from cosmos_curator.next.recipes.multimodal_split.uris import resolve_sensor_uri
from cosmos_curator.next.utils.storage import is_transient_storage_error, open_reader, storage_root

_STORAGE_RETRY_WAIT = tenacity.wait_random_exponential(multiplier=1, max=8)


def list_relative_files(location: str, *, profile_name: str = "default") -> list[str]:
    """List files relative to a validated recipe root using its configured profile."""
    client = get_storage_client(location, profile_name=profile_name)
    return get_files_relative(f"{storage_root(location).rstrip('/')}/", client=client)


def retry_storage[T](operation: Callable[[], T], *, attempts: int | None = 3) -> T:
    """Retry transient storage failures; None waits until storage recovers or the caller is cancelled."""
    return tenacity.Retrying(
        retry=tenacity.retry_if_exception(is_transient_storage_error),
        stop=tenacity.stop_never if attempts is None else tenacity.stop_after_attempt(attempts),
        wait=_STORAGE_RETRY_WAIT,
        before_sleep=_log_storage_retry,
        reraise=True,
    )(operation)


def _log_storage_retry(state: tenacity.RetryCallState) -> None:
    assert state.next_action is not None
    assert state.outcome is not None
    logger.warning(
        "Storage operation failed; retrying in {:.1f}s: {}", state.next_action.sleep, state.outcome.exception()
    )


def load_mcap_bounds(
    sensor_uri: str, topic: str | None, *, storage_profile: str = "default", read_buffer_bytes: int | None = None
) -> tuple[int, int]:
    """Return inclusive first and last MCAP topic log times in nanoseconds."""
    with open_reader(sensor_uri, storage_profile=storage_profile, read_buffer_bytes=read_buffer_bytes) as stream:
        return read_bounds(stream, topic)


def resolve_sensor_pattern(
    session_uri: str,
    uri_pattern: str,
    *,
    storage_profile: str = "default",
    session_paths: list[str] | None = None,
) -> str:
    """Return the URI of exactly one artifact matching a session-relative pattern.

    Match against session_paths when supplied; otherwise list the session.
    Raise FileNotFoundError for no match and ValueError for multiple matches.
    """
    listing = (
        session_paths if session_paths is not None else list_relative_files(session_uri, profile_name=storage_profile)
    )
    if "*" not in uri_pattern:
        # Checked against the listing rather than joined unchecked. The listing is
        # already in hand, so this costs nothing, and it is the only way absence
        # is reported as absence: opening a missing key raises whatever the
        # backend raises, and smart_open surfaces a missing S3 object as a plain
        # OSError rather than FileNotFoundError. A caller deciding whether a
        # sensor is optional cannot tell that apart from a timeout.
        if uri_pattern not in listing:
            msg = f"no artifact in {session_uri} matches {uri_pattern!r}"
            raise FileNotFoundError(msg)
        return resolve_sensor_uri(session_uri, uri_pattern)
    matches = sorted(match_session_paths(listing, uri_pattern))
    if not matches:
        msg = f"no artifact in {session_uri} matches {uri_pattern!r}"
        raise FileNotFoundError(msg)
    if len(matches) > 1:
        msg = (
            f"{uri_pattern!r} matches {len(matches)} artifacts in {session_uri}, so it names no single "
            f"camera: {', '.join(matches)}"
        )
        raise ValueError(msg)
    return resolve_sensor_uri(session_uri, matches[0])


def match_session_paths(paths: list[str], uri_pattern: str) -> list[str]:
    """Return the paths matching *uri_pattern*, one path segment at a time."""
    return [path for path in paths if _matches_by_segment(path, uri_pattern)]


def _matches_by_segment(path: str, uri_pattern: str) -> bool:
    """Match a pattern without allowing wildcards to cross path separators."""
    segments = path.split("/")
    wanted = uri_pattern.split("/")
    if len(segments) != len(wanted):
        return False
    return all(fnmatch.fnmatchcase(segment, expected) for segment, expected in zip(segments, wanted, strict=True))
