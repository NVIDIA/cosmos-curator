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

"""Find each declared source's files under one data-integrity session.

A session is one recording, e.g. a ``clips/<uuid>/`` prefix. It is listed once, and
each source's session-relative ``glob`` / ``exclude_glob`` picks its files from that
listing. Globs are anchored at the session: ``*`` does not cross ``/`` and ``**``
spans subdirectories, so ``recorder-*/front.mp4`` skips a ``__original/`` copy.
"""

import pathlib
import re
from collections.abc import Iterable

from loguru import logger

from cosmos_curator.core.utils.storage.storage_utils import is_remote_path
from cosmos_curator.core.utils.storage_cli import list_storage_objects
from cosmos_curator.next.recipes.data_integrity.config import SourceConfig


def _matches_any(relative: str, patterns: tuple[str, ...]) -> bool:
    """Whether a session-relative path matches one of ``patterns``, anchored at the session."""
    candidate = pathlib.PurePosixPath(relative)
    return any(candidate.full_match(pattern) for pattern in patterns)


def _session_base(session_path: str) -> str:
    """Return the prefix every file of ``session_path`` begins with, delimiter included."""
    return f"{session_path.rstrip('/')}/"


#: A glob's last segment that ends in a literal extension, e.g. ``*.mp4`` or ``gps.mcap``.
_LITERAL_SUFFIX = re.compile(r"(\.[A-Za-z0-9]+)$")


def listing_suffixes(sources: Iterable[SourceConfig]) -> tuple[str, ...] | None:
    """Return the extensions every source glob ends in, or ``None`` when one ends in a wildcard."""
    suffixes: set[str] = set()
    for source in sources:
        for glob in source.glob:
            last = glob.rsplit("/", 1)[-1]
            match = _LITERAL_SUFFIX.search(last)
            if match is None:
                return None
            suffixes.add(match.group(1).lower())
    return tuple(sorted(suffixes))


def list_session_files(
    session_path: str,
    *,
    suffixes: tuple[str, ...] | None = None,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> list[str]:
    """List the files under one session, sorted; ``suffixes`` narrows a cloud listing.

    A prefix listing also answers with ``clips/abc-backup/...`` for ``clips/abc``, so
    files outside the session's own prefix are dropped.

    Raises:
        FileNotFoundError: if a local ``session_path`` is not a directory.

    """
    base = _session_base(session_path)
    if is_remote_path(session_path):
        listed = list_storage_objects(
            session_path,
            s3_profile_name=s3_profile_name,
            endpoint_url=endpoint_url,
            limit=0,
            suffixes=suffixes,
        )
        kept: list[str] = []
        for uri in sorted(listed):
            if uri.startswith(base):
                kept.append(uri)
            else:
                logger.warning("listed file {} is not under session {}; skipping it", uri, session_path)
        return kept
    path = pathlib.Path(session_path)
    if not path.is_dir():
        msg = f"session path is not a directory: {session_path}"
        raise FileNotFoundError(msg)
    return sorted(str(p) for p in path.rglob("*") if p.is_file())


def session_has_files(
    session_path: str,
    *,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> bool:
    """Whether the session holds any file at all, whatever its suffix.

    Uncapped, because a capped listing counts directory placeholders before dropping
    them.
    """
    if is_remote_path(session_path):
        return bool(
            list_storage_objects(
                _session_base(session_path),
                s3_profile_name=s3_profile_name,
                endpoint_url=endpoint_url,
                limit=0,
            )
        )
    return any(p.is_file() for p in pathlib.Path(session_path).rglob("*"))


def _relative(session_path: str, file: str) -> str:
    if is_remote_path(session_path):
        return file.removeprefix(_session_base(session_path))
    return pathlib.Path(file).relative_to(session_path).as_posix()


def match_source(files: list[str], session_path: str, source: SourceConfig) -> list[str]:
    """Return the session files ``source`` names, in listing order."""
    return [
        file
        for file in files
        if _matches_any(rel := _relative(session_path, file), source.glob)
        and not _matches_any(rel, source.exclude_glob)
    ]


def missing_source_path(session_path: str, source: SourceConfig) -> str:
    """Name where a missing source was looked for: the session joined with its first glob."""
    return f"{_session_base(session_path)}{source.glob[0]}"
