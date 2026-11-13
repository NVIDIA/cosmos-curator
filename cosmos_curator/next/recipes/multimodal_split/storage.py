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
from cosmos_curator.next.recipes.multimodal_split.reports import errors_prefix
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
    """Return the first and last message times on an MCAP sensor's topic.

    All planning needs from an MCAP, and two indexed seeks rather than the whole
    topic: a three-hour recording costs about what a twenty-second one does.
    """
    with open_reader(sensor_uri, storage_profile=storage_profile, read_buffer_bytes=read_buffer_bytes) as stream:
        return read_bounds(stream, topic)


def resolve_sensor_pattern(
    session_uri: str,
    uri_pattern: str,
    *,
    storage_profile: str = "default",
    session_paths: list[str] | None = None,
) -> str:
    """Resolve one camera's pattern against a session, wildcards and all.

    Both an exact pattern and a wildcard one are matched against the session's
    contents -- a rig spreads twelve cameras over five recorders, and which
    recorder holds which is the rig's business rather than the config's.

    Pass ``session_paths`` to resolve a whole rig against one listing. Without
    it every camera lists the session again, which is twelve recursive listings
    of the same prefix for one twelve-camera session.

    Exactly one match, or neither answer is safe: none means the camera is not in
    this session, and several mean the pattern describes the rig rather than a
    camera in it. Picking one would silently drop a view from every clip.

    A pattern naming its path exactly is checked against the listing too, so that
    a sensor the session does not carry raises ``FileNotFoundError`` here rather
    than surfacing later as whatever the storage backend raises on a missing
    object. That distinction is what ``required: false`` turns on.

    Args:
        session_uri: The session to resolve within.
        uri_pattern: A session-relative path, optionally with ``*`` segments.
        storage_profile: Profile name used to build storage clients.
        session_paths: A listing of the session to match against, so a whole rig
            resolves from one listing instead of one per camera.

    Returns:
        The session-relative path that matched, joined onto *session_uri*.

    Raises:
        FileNotFoundError: If nothing in the session matches.
        ValueError: If more than one thing does.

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


def list_error_reports(output_path: str, *, storage_profile: str = "default") -> list[str]:
    """Return every failure report a run wrote, by one listing of the errors tree.

    Empty when nothing failed, which is the common case and answers in a single
    request: reports are written only where there was something to report, so
    asking each session for one instead is a request per session that misses
    whenever the session was fine.

    A tree that was never created is not a fault. Nothing failed, so there is
    nothing to list, and the backends disagree about whether an absent prefix is
    an error or an empty answer.
    """
    prefix = errors_prefix(output_path)
    try:
        names = list_relative_files(prefix, profile_name=storage_profile)
    except (FileNotFoundError, NotADirectoryError):
        return []
    return [f"{prefix.rstrip('/')}/{name}" for name in names if name.endswith(".json")]


def match_session_paths(paths: list[str], uri_pattern: str) -> list[str]:
    """Return the paths matching *uri_pattern*, one path segment at a time."""
    return [path for path in paths if _matches_by_segment(path, uri_pattern)]


def _matches_by_segment(path: str, uri_pattern: str) -> bool:
    """Match a session-relative path against a pattern one path segment at a time.

    ``fnmatch`` alone would not do: its ``*`` spans separators, so ``*/front.mp4``
    would also match ``recorder-00/sub/front.mp4``. The local branch globs, where
    ``*`` is exactly one segment, and the two backends have to agree -- otherwise
    the same config finds a camera on S3 and reports it missing on a local copy
    of the same session.
    """
    segments = path.split("/")
    wanted = uri_pattern.split("/")
    if len(segments) != len(wanted):
        return False
    return all(fnmatch.fnmatchcase(segment, expected) for segment, expected in zip(segments, wanted, strict=True))
