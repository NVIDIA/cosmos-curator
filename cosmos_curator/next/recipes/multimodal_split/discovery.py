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

"""Driver-side candidate session discovery for Curator Next ``multimodal-split``.

Discovery turns the configured input location into a deterministic PyArrow table
of candidate sessions for the first Ray Data stage. It deliberately stops at the
session boundary: it does not resolve camera, IMU, GPS, or calibration artifact
paths, check that any artifact exists, or decode media. Those belong to the
splitting stage.

The production output is a ``pyarrow.Table`` rather than a sequence of Python
session objects because a large run may discover millions of sessions, and one
Python object per session would add avoidable Ray Data serialization, copying,
and garbage-collection overhead.

A ``session_uri`` is the configured prefix with a session ID appended: an
``s3://`` URI for remote input and an absolute filesystem path for local input.
Both forms are accepted directly by the storage helpers and the sensor library,
so the splitting stage can join artifact patterns onto them without converting
anything first.
"""

from functools import partial

import pyarrow as pa
import pyarrow.compute as pc

from cosmos_curator.core.utils.storage.storage_utils import get_storage_client, read_text
from cosmos_curator.next.recipes.multimodal_split.config import MultimodalSplitInputConfig
from cosmos_curator.next.recipes.multimodal_split.storage import retry_storage
from cosmos_curator.next.utils.storage import artifact_uri, list_child_names, storage_root

CANDIDATE_SESSION_SCHEMA = pa.schema(
    [
        pa.field("source_session_id", pa.large_string(), nullable=False),
        pa.field("session_uri", pa.large_string(), nullable=False),
    ]
)

_RESERVED_SESSION_IDS = frozenset({".", ".."})
_UTF8_BOM = "\ufeff"
_URI_SEPARATOR = pa.scalar("/", type=pa.large_string())


def discover_candidate_sessions(
    config: MultimodalSplitInputConfig,
    *,
    storage_profile: str = "default",
) -> pa.Table:
    """Enumerate candidate sessions as a table of ``CANDIDATE_SESSION_SCHEMA`` rows.

    With ``input_path_prefix`` alone, the immediate children of the prefix are the
    candidate sessions. When ``session_id_list_path`` is also set, the session IDs
    are read from that file instead and joined to the prefix without listing it.

    In both modes the IDs are deduplicated and sorted before ``limit`` is applied,
    so a given configuration and input always produce the same rows in the same
    order.

    In session-ID-list mode the prefix is only a join base and is never listed or
    checked for existence, so a prefix that does not exist yields rows rather than
    an error. Confirming that a session is real is the splitting stage's job.

    A candidate is not guaranteed to be a distinct recording. Local listing
    follows symlinks, so a ``latest -> session-a`` convention produces two
    candidates for one recording; see ``storage_utils.list_child_directories``. A caller
    that must not process a recording twice should deduplicate by resolved target
    rather than assuming session IDs are one-to-one with recordings.

    The returned table becomes a single Ray Data block, because ``from_arrow``
    maps one table to one block regardless of how the table is chunked. A caller
    wanting parallelism across a large selection should repartition it.

    Args:
        config: The resolved candidate session selection.
        storage_profile: Profile name used to build S3 clients.

    Returns:
        A table with one row per candidate session.

    Raises:
        FileNotFoundError: If a listed local prefix does not exist, a listed S3
            prefix holds no objects, or a local session ID list does not exist.
        NotADirectoryError: If a local prefix names a file instead of a directory.
        ValueError: If a session ID is not a single immediate child name or is not
            valid UTF-8.

    """
    if config.session_id_list_path is not None:
        session_ids = _read_session_id_list(config.session_id_list_path, storage_profile=storage_profile)
    else:
        session_ids = _list_child_session_ids(config.input_path_prefix, storage_profile=storage_profile)

    ordered = sorted({_validate_session_id(session_id) for session_id in session_ids})
    if config.limit is not None:
        ordered = ordered[: config.limit]
    return _build_candidate_session_table(ordered, config.input_path_prefix)


def _build_candidate_session_table(session_ids: list[str], input_path_prefix: str) -> pa.Table:
    """Join canonical session IDs onto the prefix without a Python object per session."""
    base = pa.scalar(storage_root(input_path_prefix), type=pa.large_string())
    ids = pa.array(session_ids, type=pa.large_string())
    uris = pc.binary_join_element_wise(base, ids, _URI_SEPARATOR)
    return pa.Table.from_arrays([ids, uris], schema=CANDIDATE_SESSION_SCHEMA)


def _validate_session_id(session_id: str) -> str:
    """Reject anything that is not a single immediate child name.

    Every current caller already drops empty entries, but an empty ID would join
    to a bare trailing separator that names the prefix itself rather than a
    session, so the validator rejects it on its own terms.
    """
    if not session_id or "/" in session_id or session_id in _RESERVED_SESSION_IDS:
        msg = f"Invalid session ID {session_id!r}: a session ID must name one immediate child of the input prefix"
        raise ValueError(msg)
    try:
        # POSIX directory names are bytes, so a non-UTF-8 name reaches us through
        # surrogateescape. Arrow rejects surrogates, and its own error names
        # neither the entry nor the prefix it came from.
        session_id.encode("utf-8")
    except UnicodeEncodeError as exc:
        msg = f"Session ID {session_id!r} is not valid UTF-8 and cannot be recorded"
        raise ValueError(msg) from exc
    return session_id


def _list_child_session_ids(input_path_prefix: str, *, storage_profile: str) -> list[str]:
    """List immediate session names without inspecting their artifacts."""
    try:
        return list_child_names(input_path_prefix, profile_name=storage_profile)
    except FileNotFoundError as error:
        msg = f"Input path prefix does not exist or contains no objects: {input_path_prefix}"
        raise FileNotFoundError(msg) from error
    except NotADirectoryError as error:
        msg = f"Input path prefix is not a directory: {input_path_prefix}"
        raise NotADirectoryError(msg) from error


def _read_session_id_list(session_id_list_path: str, *, storage_profile: str) -> list[str]:
    """Read newline-delimited session IDs without probing session artifacts."""
    try:
        client = get_storage_client(session_id_list_path, profile_name=storage_profile)
        contents = retry_storage(partial(read_text, artifact_uri(session_id_list_path), client=client, max_attempts=1))
    except Exception as error:
        error.add_note(f"Cannot read session ID list: {session_id_list_path}")
        raise
    return _parse_session_id_list(contents)


def _parse_session_id_list(contents: str) -> list[str]:
    r"""Split list contents into session IDs, dropping blank lines and padding.

    A UTF-8 BOM is removed explicitly because it is not whitespace: leaving it in
    place would turn the first entry into a session ID that silently matches
    nothing, and list files exported by Windows tooling routinely carry one.

    Splitting on ``\n`` rather than with ``str.splitlines`` keeps the format
    exactly "newline-delimited". ``splitlines`` also breaks on ``\v``, ``\f``,
    ``\x1c``-``\x1e``, ``\x85``, ``U+2028``, and ``U+2029``, all of which are
    legal in POSIX filenames and S3 keys, so it would split one real session ID
    into two that match nothing. Trailing ``\r`` is removed by the strip below.
    """
    return [stripped for line in contents.removeprefix(_UTF8_BOM).split("\n") if (stripped := line.strip())]
