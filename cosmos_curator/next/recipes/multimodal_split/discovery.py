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

"""Discover candidate sessions as a deterministic Arrow table.

Session URIs append the session ID to the input prefix, using S3 URIs or
absolute filesystem paths.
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
    """Return candidate sessions as a table with CANDIDATE_SESSION_SCHEMA.

    List immediate prefix children, or read session IDs from the configured list
    without probing the prefix. Deduplicate and sort IDs before applying the limit.
    IDs must be valid UTF-8 immediate child names. Local directory symlinks are
    followed; aliases remain separate candidates.

    Raises:
        FileNotFoundError: If the listed prefix is missing, a listed S3 prefix
            holds no objects, or the session ID list does not exist.
        NotADirectoryError: If a local prefix names a file.
        ValueError: If a session ID is invalid.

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
    """Build candidate rows by joining session IDs onto the canonical prefix."""
    base = pa.scalar(storage_root(input_path_prefix), type=pa.large_string())
    ids = pa.array(session_ids, type=pa.large_string())
    uris = pc.binary_join_element_wise(base, ids, _URI_SEPARATOR)
    return pa.Table.from_arrays([ids, uris], schema=CANDIDATE_SESSION_SCHEMA)


def _validate_session_id(session_id: str) -> str:
    """Require a nonempty UTF-8 immediate child name other than ``.`` or ``..``."""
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
    """Parse LF- or CRLF-delimited IDs, removing a leading UTF-8 BOM, blank lines, and surrounding whitespace."""
    return [stripped for line in contents.removeprefix(_UTF8_BOM).split("\n") if (stripped := line.strip())]
