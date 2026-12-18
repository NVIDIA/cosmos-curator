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

"""Read video frame indexes through a ``manifest.lance`` written by this recipe.

Each lookup finds the video's row in the manifest, then reads the row's index artifact with the
credentials the manifest was opened with. The artifact is returned as the sensor library's
:class:`Mp4FrameIndex` and :class:`Mp4Metadata`. This module finds and reads the artifact, the
sensor library interprets it, and consumers choose which timestamps to use.

Source videos, manifests, and artifacts must remain immutable during a run. Size checks catch
changed-length replacements, not equal-size replacements.

``FRAME_INDEX_SCHEMA`` has no ``is_discard`` column, so the index includes samples
that a decoder may discard. This difference cannot be detected from the index alone.
"""

from collections.abc import Callable, Iterable
from typing import Literal, Self, overload

import lance  # type: ignore[import-untyped]
import pyarrow as pa
from loguru import logger

from cosmos_curator.core.utils.storage.s3_client import S3Client, S3Prefix
from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.core.utils.storage.storage_utils import (
    backend_key,
    get_lance_storage_options,
    get_storage_client,
    is_remote_path,
    path_exists,
    read_bytes,
)
from cosmos_curator.core.utils.storage_cli import get_lance_storage_options as get_cli_lance_storage_options
from cosmos_curator.core.utils.storage_cli import make_storage_client
from cosmos_curator.next.recipes.mp4_index.contracts import RECORD_SCHEMA_VERSION
from cosmos_curator.next.utils.lance_fragment_recovery import sql_string_literal
from cosmos_curator.next.utils.lance_utils import open_dataset
from cosmos_curator.next.utils.local_uri import local_path
from cosmos_curator.next.utils.uris import normalize_location
from cosmos_curator.sensors.containers.mp4.index import IndexedVideo, Mp4FrameIndex, Mp4Metadata
from cosmos_curator.sensors.containers.mp4.index_artifact import read_index_artifact

#: The columns one lookup projects. ``media_size_bytes`` is compared against the
#: object's current size before the row is used (see :meth:`Mp4IndexLookup.index_for`).
_PROJECTION = ("media_location", "media_size_bytes", "index_location")

#: Schemes :func:`normalize_location` can spell. An ``az://`` source is never in a
#: manifest, and normalizing one resolves it as a relative local path, which would
#: then be looked up as if it were a real key.
_INDEXABLE_SCHEMES = ("s3://",)

#: Resolves the client that reads a remote artifact location.
type ArtifactClientFactory = Callable[[str], StorageClient | None]


class Mp4IndexLookup:
    """An open ``manifest.lance``, queried for one video's frame index.

    Opened once and held across a session's streams. Each lookup is a point query
    against the manifest's BTREE index on ``media_location``, then one artifact read.
    Optional lookups return ``None`` for unusable records, including a missing or corrupt
    artifact; required lookups raise. Errors reaching an artifact propagate either way.
    """

    def __init__(self, dataset: lance.LanceDataset, *, artifact_client: ArtifactClientFactory | None = None) -> None:
        """Wrap an already-open manifest dataset; *artifact_client* defaults to the ``default`` profile."""
        self._dataset = dataset
        self._artifact_client: ArtifactClientFactory = artifact_client or get_storage_client
        self._artifact_clients: dict[str, StorageClient | None] = {}
        # Warn once per process rather than once per stream: if one metadata lookup
        # fails, they all will.
        self._warned_unverifiable = False

    @classmethod
    def open(
        cls,
        manifest_uri: str,
        *,
        s3_profile_name: str | None = None,
        endpoint_url: str | None = None,
        storage_profile: str | None = None,
    ) -> Self | None:
        """Open *manifest_uri*, or return ``None`` when there is no dataset there.

        Use :meth:`open_required` when the manifest must exist.
        ``storage_profile`` selects recipe profiles; otherwise use CLI credentials.
        Artifacts are read with the same credentials as the manifest.

        Raises:
            ValueError: if the manifest's rows predate the current
                ``RECORD_SCHEMA_VERSION``.

        """
        storage_options = (
            get_lance_storage_options(manifest_uri, profile_name=storage_profile)
            if storage_profile is not None
            else get_cli_lance_storage_options(manifest_uri, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
        )

        def artifact_client(location: str) -> StorageClient | None:
            if storage_profile is not None:
                return get_storage_client(location, profile_name=storage_profile)
            if not is_remote_path(location):
                return None
            return make_storage_client(location, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)

        dataset = open_dataset(manifest_uri, storage_options=storage_options)
        if dataset is None:
            return None
        _reject_stale_schema(dataset, manifest_uri)
        return cls(dataset, artifact_client=artifact_client)

    @classmethod
    def open_required(
        cls,
        manifest_uri: str,
        *,
        storage_profile: str = "default",
    ) -> Self:
        """Open a required manifest using recipe profiles, raising FileNotFoundError if absent."""
        lookup = cls.open(normalize_location(manifest_uri), storage_profile=storage_profile)
        if lookup is None:
            msg = f"Configured mp4-index manifest does not exist: {manifest_uri}"
            raise FileNotFoundError(msg)
        return lookup

    def require_index_for(self, source: str, *, storage_profile: str) -> tuple[Mp4FrameIndex, Mp4Metadata]:
        """Read the source's current size and require a matching indexed record."""
        indexed = self.require_indexed_video_for(source, storage_profile=storage_profile)
        return indexed.frame_index, indexed.metadata

    def require_indexed_video_for(
        self,
        source: str,
        *,
        storage_profile: str,
        client: StorageClient | None = None,
        media_size_bytes: int | None = None,
    ) -> IndexedVideo:
        """Require a matching indexed record and return its frame index, metadata, and ``moov``.

        The source is statted with *client*, or a *storage_profile* client, unless
        *media_size_bytes* already describes the opened source. The artifact reuses *client*
        only for the same backend and authority. Missing, stale, or unreadable inputs raise.
        """
        location = normalize_location(source)
        if media_size_bytes is None:
            if is_remote_path(location):
                if client is None:
                    client = get_storage_client(location, profile_name=storage_profile)
                if not isinstance(client, S3Client):
                    msg = f"Cannot check the indexed source size for {source}"
                    raise ValueError(msg)
                media_size_bytes = client.stat(S3Prefix(location)).size_bytes
            else:
                media_size_bytes = local_path(location).stat().st_size
        return self._indexed_video_for(location, media_size_bytes=media_size_bytes, required=True, client=client)

    @overload
    def index_for(
        self, source: str, *, media_size_bytes: int | None, required: Literal[True]
    ) -> tuple[Mp4FrameIndex, Mp4Metadata]: ...

    @overload
    def index_for(
        self, source: str, *, media_size_bytes: int | None, required: bool = False
    ) -> tuple[Mp4FrameIndex, Mp4Metadata] | None: ...

    def index_for(
        self, source: str, *, media_size_bytes: int | None, required: bool = False
    ) -> tuple[Mp4FrameIndex, Mp4Metadata] | None:
        """Return the frame index for *source*, or ``None`` if the manifest has no usable row.

        Args:
            source: the video's location, however the caller spelled it.
            media_size_bytes: the object's current size, or ``None`` if it could not be
                read. Compared against the indexed size, because this recipe keys its
                rows on location alone, so a replaced video keeps its old row.
            required: Raise on missing, ambiguous, stale, or invalid records rather
                than returning None. For consumers that require indexed input.

        Returns:
            The video's frame index and box metadata, or ``None`` if there is no row for
            *source*, its size does not match, or its artifact is missing or corrupt.

        """
        indexed = self._indexed_video_for(source, media_size_bytes=media_size_bytes, required=required)
        return None if indexed is None else (indexed.frame_index, indexed.metadata)

    def indexed_video_for(self, source: str, *, media_size_bytes: int | None) -> IndexedVideo | None:
        """Return *source*'s record as :meth:`index_for` does, with its ``moov``, or ``None`` if unusable."""
        return self._indexed_video_for(source, media_size_bytes=media_size_bytes, required=False)

    @overload
    def _indexed_video_for(
        self, source: str, *, media_size_bytes: int | None, required: Literal[True], client: StorageClient | None = None
    ) -> IndexedVideo: ...

    @overload
    def _indexed_video_for(
        self, source: str, *, media_size_bytes: int | None, required: bool, client: StorageClient | None = None
    ) -> IndexedVideo | None: ...

    def _indexed_video_for(
        self, source: str, *, media_size_bytes: int | None, required: bool, client: StorageClient | None = None
    ) -> IndexedVideo | None:
        """Return *source*'s usable indexed video, as :meth:`index_for` describes, with its ``moov``."""
        key = _manifest_key(source)
        if key is None:
            if required:
                msg = f"Cannot look up indexed source {source}"
                raise ValueError(msg)
            return None
        index_location = self._index_location_for(source, key, media_size_bytes=media_size_bytes, required=required)
        if index_location is None:
            return None
        # Reaching the artifact is not a fact about it: access errors propagate in both modes.
        artifact_client = self._client_for(index_location, source, client)
        try:
            if not path_exists(index_location, artifact_client):
                msg = f"mp4-index artifact {index_location} for {source} does not exist; re-run mp4-index"
                raise FileNotFoundError(msg)  # noqa: TRY301 -- strict errors propagate; optional reads fall back
            artifact = read_index_artifact(read_bytes(index_location, artifact_client))
            if artifact.media_location != key:
                msg = f"mp4-index artifact {index_location} indexes {artifact.media_location}, not {source}"
                raise ValueError(msg)  # noqa: TRY301 -- strict errors propagate; optional reads fall back
            if artifact.media_size_bytes != media_size_bytes:
                msg = (
                    f"mp4-index artifact {index_location} describes {source} as {artifact.media_size_bytes} "
                    f"bytes but it is {media_size_bytes}; re-run mp4-index"
                )
                raise ValueError(msg)  # noqa: TRY301 -- strict errors propagate; optional reads fall back
            return artifact.indexed_video()
        except (ValueError, FileNotFoundError):
            if required:
                raise
            logger.opt(exception=True).warning("mp4-index artifact for {} unusable; opening the video", source)
            return None

    def _index_location_for(self, source: str, key: str, *, media_size_bytes: int | None, required: bool) -> str | None:
        """Return the artifact location of *key*'s single current manifest row."""
        # Optional consumers can read the media when the stored row is unusable.
        # Required consumers propagate the original error.
        try:
            table = self._dataset.to_table(columns=list(_PROJECTION), filter=_media_location_filter([key]))
            if table.num_rows != 1:
                if required:
                    msg = f"mp4-index must contain exactly one record for {source}; found {table.num_rows}"
                    raise ValueError(msg)  # noqa: TRY301 -- strict errors propagate; optional reads fall back
                return None
            if not self._describes_current_bytes(source, table, media_size_bytes):
                if required:
                    msg = f"mp4-index size is stale or unverifiable for {source}; re-run mp4-index"
                    raise ValueError(msg)  # noqa: TRY301 -- strict errors propagate; optional reads fall back
                return None
        except (ValueError, OSError):
            if required:
                raise
            # Unexpected: if the manifest fails this way for every row, the run is slow
            # and nothing explains why. Warn so there is something to read.
            logger.opt(exception=True).warning("mp4-index row for {} unusable; opening the video", source)
            return None
        index_location: str = table.column("index_location")[0].as_py()
        return index_location

    def _client_for(self, location: str, source: str, client: StorageClient | None) -> StorageClient | None:
        """Reuse *client* for an artifact on *source*'s backend; otherwise resolve one per backend."""
        if not is_remote_path(location):
            return None
        backend = backend_key(location)
        if client is not None and backend == backend_key(source):
            return client
        if backend not in self._artifact_clients:
            self._artifact_clients[backend] = self._artifact_client(location)
        return self._artifact_clients[backend]

    def _describes_current_bytes(self, source: str, table: pa.Table, media_size_bytes: int | None) -> bool:
        """Whether the indexed row still matches the object now at *source*.

        Warns and returns ``False`` when the indexed size differs from the current one, and
        when the current size could not be read. The caller opens the video in both cases.
        """
        if media_size_bytes is None:
            if not self._warned_unverifiable:
                self._warned_unverifiable = True
                logger.warning(
                    "cannot read the size of {} to check the mp4-index against it; opening videos "
                    "directly for the rest of this run",
                    source,
                )
            return False
        indexed_size_bytes = table.column("media_size_bytes")[0].as_py()
        if indexed_size_bytes != media_size_bytes:
            logger.warning(
                "mp4-index describes {} as {} bytes but it is {} now; the index is stale for this "
                "video, opening it directly (re-run mp4-index to refresh it)",
                source,
                indexed_size_bytes,
                media_size_bytes,
            )
            return False
        return True


def _manifest_key(source: str) -> str | None:
    """Normalize *source* into the ``media_location`` value this recipe would have stored.

    Returns ``None`` if *source* is not a location the manifest could hold. Uses the
    recipe's own normalizer so a writer and a reader spell a location the same way.
    """
    if not source.startswith(_INDEXABLE_SCHEMES) and "://" in source:
        return None
    try:
        return normalize_location(source)
    except ValueError:
        return None


def _reject_stale_schema(dataset: lance.LanceDataset, manifest_uri: str) -> None:
    """Raise unless every row is at the record schema version this reader understands.

    Checked once on open. This fails the run rather than falling back, because a
    manifest built by an older ``mp4-index`` means the run is misconfigured.

    Raises:
        ValueError: if any row is at a different ``record_schema_version``.

    """
    stale = dataset.count_rows(filter=f"record_schema_version != {RECORD_SCHEMA_VERSION}")
    if stale:
        msg = (
            f"{manifest_uri} has {stale} row(s) at a record_schema_version other than "
            f"{RECORD_SCHEMA_VERSION}; re-run mp4-index to rebuild it"
        )
        raise ValueError(msg)


def _media_location_filter(keys: Iterable[str]) -> str:
    """Build a ``media_location IN (...)`` predicate over the manifest's BTREE-indexed column."""
    literals = ",".join(sql_string_literal(key) for key in keys)
    return f"media_location IN ({literals})"
