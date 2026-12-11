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

"""Discover, extract, and index one video in a single pass, writing its index artifact."""

import io
import pathlib
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import urlsplit

import attrs
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import smart_open  # type: ignore[import-untyped]
from loguru import logger  # type: ignore[import-untyped]

from cosmos_curator.core.utils.storage.s3_client import S3Prefix
from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.core.utils.storage.storage_utils import (
    get_smart_open_client_params,
    get_storage_client,
    is_missing_object_error,
)
from cosmos_curator.next.recipes.mp4_index.config import Mp4IndexRunConfig
from cosmos_curator.next.recipes.mp4_index.contracts import (
    CONTAINER_KIND_FRAGMENTED,
    INDEXER_BOX_WALKER,
    INDEXER_PYAV,
    RECORD_SCHEMA_VERSION,
    VIDEO_MANIFEST_SCHEMA,
    Indexer,
    UnresolvableMediaLocationError,
    derive_session_and_camera,
    make_session_camera_id,
)
from cosmos_curator.next.recipes.mp4_index.placement import index_artifact_location
from cosmos_curator.next.utils.storage import read_media_if_present, write_if_absent, write_media
from cosmos_curator.sensors.containers.mp4 import box_locate
from cosmos_curator.sensors.containers.mp4.box_probe import index_from_boxes
from cosmos_curator.sensors.containers.mp4.box_traversal import UuidCallbackError, UuidHandler
from cosmos_curator.sensors.containers.mp4.byte_range import FetchRange
from cosmos_curator.sensors.containers.mp4.errors import UnindexableVideoError
from cosmos_curator.sensors.containers.mp4.fragment_table import parse_fragment_table
from cosmos_curator.sensors.containers.mp4.index import Mp4Metadata, video_track_sample_arrays
from cosmos_curator.sensors.containers.mp4.index_artifact import (
    FRAME_INDEX_SCHEMA,
    InvalidIndexArtifactError,
    Mp4IndexArtifact,
    read_index_artifact,
    write_index_artifact,
)
from cosmos_curator.sensors.containers.mp4.moof_walk import NoFragmentsFoundError, walk_moofs
from cosmos_curator.sensors.containers.mp4.moov import parse_video_track
from cosmos_curator.sensors.containers.mp4.moov_track import VideoTrack
from cosmos_curator.sensors.containers.mp4.probing import check_frame_byte_ranges

#: Every VIDEO_MANIFEST_SCHEMA field a failed video carries as None.
_VIDEO_ONLY_FIELDS = tuple(set(VIDEO_MANIFEST_SCHEMA.names) - {"video_id", "media_location"})


def failed_result(row: dict[str, Any], error: Exception) -> dict[str, Any]:
    """Retain source fields and clear derived fields for a failed video."""
    return {
        "status": "failed",
        **row,
        "error_type": type(error).__name__,
        "error_message": str(error),
        **dict.fromkeys(_VIDEO_ONLY_FIELDS),
    }


def _standard_frame_columns(
    dts: npt.NDArray[np.int64],
    composition_offsets: npt.NDArray[np.int64] | None,
    keyframes: npt.NDArray[np.bool_],
    offset: npt.NDArray[np.int64],
    size: npt.NDArray[np.int64],
) -> pa.RecordBatch:
    """Build the frame columns owned by standard MP4 indexing."""
    arrays = {
        "dts_ticks": pa.array(dts, type=pa.int64()),
        "composition_offset_ticks": pa.nulls(len(dts), type=pa.int64())
        if composition_offsets is None
        else pa.array(composition_offsets),
        "is_keyframe": pa.array(keyframes),
        "offset": pa.array(offset),
        "size": pa.array(size),
    }
    return pa.RecordBatch.from_arrays(
        list(arrays.values()), schema=pa.schema([FRAME_INDEX_SCHEMA.field(name) for name in arrays])
    )


def _validate_frame_column(field: pa.Field, column: pa.Array) -> None:
    if field.name not in FRAME_INDEX_SCHEMA.names:
        msg = f"Unknown frame column {field.name!r}"
        raise ValueError(msg)
    expected = FRAME_INDEX_SCHEMA.field(field.name)
    if field.type != expected.type:
        msg = f"Frame column {field.name!r} has an incompatible type"
        raise ValueError(msg)
    if column.null_count and (not field.nullable or not expected.nullable):
        msg = f"Frame column {field.name!r} is non-nullable but contains nulls"
        raise ValueError(msg)


def _frame_table(standard: pa.RecordBatch, extension: pa.RecordBatch | None = None) -> pa.Table:
    """Merge disjoint frame batches into a ``FRAME_INDEX_SCHEMA`` table, filling omitted nullable fields."""
    arrays: dict[str, pa.Array] = {}
    for batch in (standard, extension):
        if batch is None:
            continue
        if batch.num_rows != standard.num_rows:
            msg = f"Frame batch has {batch.num_rows} rows for {standard.num_rows} frames"
            raise ValueError(msg)
        for field, column in zip(batch.schema, batch.columns, strict=True):
            if field.name in arrays:
                msg = f"Frame column {field.name!r} is supplied more than once"
                raise ValueError(msg)
            _validate_frame_column(field, column)
            arrays[field.name] = column
    for field in FRAME_INDEX_SCHEMA:
        if field.name not in arrays:
            if not field.nullable:
                msg = f"Required frame column {field.name!r} is missing"
                raise ValueError(msg)
            arrays[field.name] = pa.nulls(standard.num_rows, type=field.type)
    return pa.Table.from_arrays([arrays[field.name] for field in FRAME_INDEX_SCHEMA], schema=FRAME_INDEX_SCHEMA)


def result_table(result: dict[str, Any], *, schema: pa.Schema = VIDEO_MANIFEST_SCHEMA) -> pa.Table:
    """Wrap one extraction result as a single row of *schema* plus its status columns.

    Failure rows have absent derived fields, so the result schema is nullable throughout.
    """
    result_schema = pa.schema(
        [pa.field(field.name, field.type) for field in schema]
        + [pa.field(name, pa.string()) for name in ("status", "error_type", "error_message")]
    )
    return pa.Table.from_arrays(
        [pa.array([result.get(field.name)], type=field.type) for field in result_schema], schema=result_schema
    )


class IndexArtifactConflictError(RuntimeError):
    """An existing index artifact names another source or another content contract.

    Raised rather than recorded as a per-video failure, so the run stops without overwriting it.
    """


class _ExtensionContractError(Exception):
    """Keep extension bugs outside per-video failure handling."""

    def __init__(self, error: Exception) -> None:
        super().__init__(str(error))
        self.error = error


def _media_stat(media_location: str, storage_client: StorageClient | None) -> tuple[int, datetime | None, str | None]:
    """Return *media_location*'s ``(size, last_modified, etag)``; the last two where the store reports them."""
    if storage_client is not None:
        stat = storage_client.stat(S3Prefix(media_location))
        if stat.size_bytes is None:
            msg = f"{media_location}: storage backend reported no size for an object that exists"
            raise UnindexableVideoError(msg)
        return stat.size_bytes, stat.last_modified, stat.etag
    local_stat = pathlib.Path(media_location).stat()
    return local_stat.st_size, datetime.fromtimestamp(local_stat.st_mtime, UTC), None


def _reusable_artifact(  # noqa: PLR0913 -- the artifact's location, the identity it must match, and storage access
    index_location: str,
    *,
    media_location: str,
    media_size_bytes: int,
    content_contract: dict[str, object],
    storage_profile: str,
    client: StorageClient | None,
) -> Mp4IndexArtifact | None:
    """Return the artifact at *index_location* if it describes *media_location* at its current size.

    Returns ``None`` when no artifact exists, or it is unreadable or stale. Storage errors propagate.

    Raises:
        IndexArtifactConflictError: The artifact names another source or another content contract.

    """
    data = read_media_if_present(index_location, storage_profile=storage_profile, client=client)
    if data is None:
        return None
    try:
        artifact = read_index_artifact(data)
    except InvalidIndexArtifactError as exc:
        logger.warning("mp4-index: {} is unreadable ({}); re-extracting it from the source", index_location, exc)
        return None
    if artifact.media_location != media_location:
        msg = (
            f"mp4-index: {index_location} already indexes {artifact.media_location!r}, not {media_location!r}; "
            "use a different output.index_placement root or optional_path"
        )
        raise IndexArtifactConflictError(msg)
    if dict(artifact.content_contract) != content_contract:
        msg = (
            f"mp4-index: {index_location} was built under content contract {dict(artifact.content_contract)}, "
            f"not this run's {content_contract}; write to a new output.index_placement root or optional_path, "
            "or remove the existing artifacts"
        )
        raise IndexArtifactConflictError(msg)
    if artifact.media_size_bytes != media_size_bytes:
        logger.info(
            "mp4-index: {} describes {} bytes but {} is {} now; re-extracting it",
            index_location,
            artifact.media_size_bytes,
            media_location,
            media_size_bytes,
        )
        return None
    return artifact


def _make_fetch_range(uri: str, transport_params: dict[str, Any] | None) -> FetchRange:
    """Build a :data:`FetchRange` over *uri* using ``smart_open`` -- already a normal dependency at this layer."""

    def fetch_range(offset: int, length: int) -> bytes:
        with smart_open.open(uri, "rb", transport_params=transport_params) as handle:
            handle.seek(offset)
            return handle.read(length)

    return fetch_range


def _reusing_head(fetch_range: FetchRange) -> FetchRange:
    """Wrap *fetch_range* to serve reads within the longest range fetched from offset 0 without refetching."""
    head = b""

    def fetch(offset: int, length: int) -> bytes:
        nonlocal head
        if offset + length <= len(head):
            return head[offset : offset + length]
        data = fetch_range(offset, length)
        if offset == 0 and len(data) > len(head):
            head = data
        return data

    return fetch


def _fetch_boxes(
    media_location: str,
    *,
    container_kind: str,
    file_size: int,
    chunk_bytes: int,
    transport_params: dict[str, Any] | None,
) -> tuple[bytes | None, bytes, list[tuple[int, bytes]] | None]:
    """Return the source's ``(ftyp_bytes, moov_bytes, moof_rows)``; ``moof_rows`` is ``None`` unless fragmented."""
    fetch_range = _reusing_head(_make_fetch_range(media_location, transport_params))
    moov_bytes = box_locate.get_moov_auto(file_size, fetch_range, source_name=media_location)
    ftyp_bytes = box_locate.get_ftyp(file_size, fetch_range)
    if container_kind != CONTAINER_KIND_FRAGMENTED:
        return ftyp_bytes, moov_bytes, None
    with smart_open.open(media_location, "rb", transport_params=transport_params) as handle:
        moof_rows = list(walk_moofs(file_size, handle, chunk_bytes=chunk_bytes))
    if not moof_rows:
        msg = f"{media_location}: input.container_kind=fragmented but no moof boxes found"
        raise NoFragmentsFoundError(msg)
    return ftyp_bytes, moov_bytes, moof_rows


@attrs.define(frozen=True)
class Mp4Extraction:
    """A parsed track and the moov/moof bytes used to build it."""

    media_location: str
    video_track: VideoTrack
    moov_bytes: bytes
    moof_rows: list[tuple[int, bytes]] | None = None


class Mp4IndexExtension(Protocol):
    """Register UUID decoders and contribute columns within the existing frame schema.

    PyAV does not read UUID boxes, so a run with an extension indexes with the box walker,
    which runs the decoders while it lists the track's samples.

    Report malformed source data through explicit ``UnindexableVideoError``
    subclasses. Contract violations and other unexpected errors fail the run.
    """

    @property
    def uuid_handlers(self) -> tuple[UuidHandler, ...]:
        """Return handlers local to this parsing attempt."""
        ...

    @property
    def frame_schema(self) -> pa.Schema:
        """Declare the columns produced after standard track parsing."""
        ...

    def frame_columns(self, extraction: Mp4Extraction) -> pa.RecordBatch:
        """Align collected box records with the track's decode-order frames."""
        ...


Mp4ExtensionFactory = Callable[[str], Mp4IndexExtension]


def _extension_frame_columns(extension: Mp4IndexExtension, extraction: Mp4Extraction) -> pa.RecordBatch:
    columns = extension.frame_columns(extraction)
    if not columns.schema.equals(extension.frame_schema):
        msg = "Extension frame columns do not match their declared schema"
        raise ValueError(msg)
    return columns


def indexer_for(extension_factory: Mp4ExtensionFactory | None) -> Indexer:
    """Return the indexer a run uses: the box walker exactly when an extension decodes UUID boxes."""
    return INDEXER_PYAV if extension_factory is None else INDEXER_BOX_WALKER


def _parse_mp4(  # noqa: PLR0913 -- the video's location, each extracted box, size, and extension
    media_location: str,
    moov_bytes: bytes,
    moof_rows: list[tuple[int, bytes]] | None,
    extension_factory: Mp4ExtensionFactory | None,
    *,
    file_size: int,
    ftyp_bytes: bytes | None,
) -> tuple[Mp4Metadata, pa.Table]:
    if extension_factory is None:
        index = index_from_boxes(file_size, moov_bytes, moof_rows or (), ftyp_bytes=ftyp_bytes)
        probe = index.probe
        standard = _standard_frame_columns(
            probe.dts, probe.composition_offset, probe.is_keyframe, probe.offset, probe.size
        )
        return index.metadata, _frame_table(standard)
    try:
        extension = extension_factory(media_location)
        handlers = extension.uuid_handlers
    except UnindexableVideoError:
        raise
    except Exception as exc:
        raise _ExtensionContractError(exc) from exc
    try:
        track = (
            parse_video_track(moov_bytes, uuid_handlers=handlers, file_size=file_size)
            if moof_rows is None
            else parse_fragment_table(moov_bytes, moof_rows, uuid_handlers=handlers, file_size=file_size)
        )
    except UuidCallbackError as exc:
        if isinstance(exc.error, UnindexableVideoError):
            raise exc.error from exc
        raise _ExtensionContractError(exc.error) from exc
    check_frame_byte_ranges(track.offset, track.size, file_size)
    extraction = Mp4Extraction(media_location, track, moov_bytes, moof_rows)
    standard = _standard_frame_columns(*video_track_sample_arrays(track), track.offset, track.size)
    try:
        columns = _extension_frame_columns(extension, extraction)
        frames = _frame_table(standard, columns)
    except UnindexableVideoError:
        raise
    except Exception as exc:
        raise _ExtensionContractError(exc) from exc
    return Mp4Metadata.from_video_track(track, ftyp_bytes=ftyp_bytes), frames


def process_one_video(
    row: dict[str, Any],
    *,
    config: Mp4IndexRunConfig,
    input_storage_client: StorageClient | None = None,
    output_storage_client: StorageClient | None = None,
    extension_factory: Mp4ExtensionFactory | None = None,
) -> dict[str, Any]:
    """Reuse or build one video's index artifact and return its manifest record.

    An artifact already at the video's placement is reused, without reading the source's boxes,
    when it names this source, was built under the run's artifact contract, and records the
    source's current size. Otherwise the boxes are fetched from the source and indexed, and the
    artifact is written atomically before this returns. PyAV indexes from the boxes alone; with
    *extension_factory*, the box walker indexes instead, so the extension's UUID decoders run.

    Returns manifest fields plus ``status``, ``error_type``, and ``error_message``.
    On failure, video-specific manifest fields are ``None``.

    Args:
        row: Discovered ``video_id`` and ``media_location``.
        config: Resolved recipe configuration.
        input_storage_client: Source-video reads; ``None`` for local files.
        output_storage_client: Index artifact reads and overwriting writes; ``None`` for local files.
        extension_factory: Optional factory for an extension local to each parsing attempt.

    Known per-video errors produce a ``"failed"`` result. Unexpected errors, storage access
    failures, and :class:`IndexArtifactConflictError` propagate.

    """
    container_kind = config.input.container_kind
    session_id_path_depth = config.execution.session_id_path_depth
    storage_profile = config.execution.storage_profile
    indexer = indexer_for(extension_factory)
    content_contract = config.artifact_contract(indexer=indexer)

    media_location = row["media_location"]
    video_id = row["video_id"]
    input_transport_params = (
        get_smart_open_client_params(input_storage_client)["transport_params"]
        if input_storage_client is not None
        else None
    )

    try:
        source_session_id, camera_key = derive_session_and_camera(
            media_location, session_id_path_depth=session_id_path_depth
        )
        index_location = index_artifact_location(
            media_location,
            root=config.output.index_root,
            optional_path=config.output.index_placement.optional_path,
            session_id_path_depth=session_id_path_depth,
        )
        file_size, last_modified, etag = _media_stat(media_location, input_storage_client)
        artifact = _reusable_artifact(
            index_location,
            media_location=media_location,
            media_size_bytes=file_size,
            content_contract=content_contract,
            storage_profile=storage_profile,
            client=output_storage_client,
        )
        reused = artifact is not None
        if artifact is None:
            ftyp_bytes, moov_bytes, moof_rows = _fetch_boxes(
                media_location,
                container_kind=container_kind,
                file_size=file_size,
                chunk_bytes=config.execution.chunk_bytes,
                transport_params=input_transport_params,
            )
            metadata, frames = _parse_mp4(
                media_location, moov_bytes, moof_rows, extension_factory, file_size=file_size, ftyp_bytes=ftyp_bytes
            )
            artifact = Mp4IndexArtifact(
                metadata=metadata,
                moov_bytes=moov_bytes,
                moofs=tuple(moof_rows or ()),
                frames=frames,
                media_location=media_location,
                media_size_bytes=file_size,
                content_contract=content_contract,
                media_last_modified=last_modified,
                media_etag=etag,
            )
    except _ExtensionContractError as exc:
        raise exc.error from exc
    except (
        UnindexableVideoError,
        UnresolvableMediaLocationError,
        OSError,
        pa.ArrowInvalid,
        OverflowError,
    ) as exc:
        if isinstance(exc, OSError) and not is_missing_object_error(exc):
            raise
        logger.warning("mp4-index: {} could not be indexed: {}", media_location, exc)
        return failed_result({"video_id": video_id, "media_location": media_location}, exc)

    if not reused:
        sink = io.BytesIO()
        write_index_artifact(artifact, sink)
        data = sink.getvalue()
        # Another run may create this path after the check above, so only an absent artifact is created
        # blindly; anything present is judged again, and only a stale or unreadable one is replaced.
        if not write_if_absent(index_location, data, storage_profile=storage_profile, client=output_storage_client):
            existing = _reusable_artifact(
                index_location,
                media_location=media_location,
                media_size_bytes=file_size,
                content_contract=content_contract,
                storage_profile=storage_profile,
                client=output_storage_client,
            )
            if existing is None:
                write_media(index_location, data, storage_profile=storage_profile, client=output_storage_client)
            else:
                artifact = existing
    metadata = artifact.metadata
    return {
        "status": "success",
        "video_id": video_id,
        "media_location": media_location,
        "source_session_id": source_session_id,
        "camera_key": camera_key,
        "session_camera_id": make_session_camera_id(source_session_id, camera_key),
        "media_size_bytes": file_size,
        "source_width": metadata.width,
        "source_height": metadata.height,
        "source_frame_rate": metadata.avg_frame_rate_num / metadata.avg_frame_rate_den,
        "source_frame_count": metadata.frame_count,
        "source_duration_ns": metadata.duration_ns,
        "source_video_codec": metadata.codec_name,
        "index_location": index_location,
        "container_kind": container_kind,
        "record_schema_version": RECORD_SCHEMA_VERSION,
        "extraction_contract_id": config.extraction_contract_id(indexer=indexer),
        "error_type": None,
        "error_message": None,
    }


class _ProcessOneVideo:
    """Ray Data actor UDF wrapping :func:`process_one_video`.

    ``_storage_clients`` caches one client per URI scheme and write permission, not a single
    client: nothing in ``input.uris`` stops one run from mixing local and ``s3://`` locations.
    """

    def __init__(
        self,
        *,
        config: Mp4IndexRunConfig,
        extension_factory: Mp4ExtensionFactory | None = None,
    ) -> None:
        self._config = config
        self._extension_factory = extension_factory
        self._storage_clients: dict[tuple[str, bool], StorageClient | None] = {}

    def _client_for(self, location: str, *, overwrite: bool = False) -> StorageClient | None:
        key = (urlsplit(location).scheme, overwrite)
        if key not in self._storage_clients:
            self._storage_clients[key] = get_storage_client(
                location, profile_name=self._config.execution.storage_profile, can_overwrite=overwrite
            )
        return self._storage_clients[key]

    def __call__(self, batch: pa.Table) -> pa.Table:
        index_root = self._config.output.index_root
        results = [
            result_table(
                process_one_video(
                    row,
                    config=self._config,
                    input_storage_client=self._client_for(row["media_location"]),
                    output_storage_client=self._client_for(index_root or row["media_location"], overwrite=True),
                    extension_factory=self._extension_factory,
                )
            )
            for row in batch.to_pylist()
        ]
        return pa.concat_tables(results)
