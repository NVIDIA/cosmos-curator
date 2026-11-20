# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage each MCAP, index selected channels, and durably publish its artifact."""

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa
from mcap.exceptions import McapError

from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.core.utils.storage.storage_utils import (
    backend_key,
    get_storage_client,
    is_remote_path,
    path_to_prefix,
)
from cosmos_curator.next.recipes.mcap_index.config import ResolvedMcapIndexConfig
from cosmos_curator.next.recipes.mcap_index.contracts import RESULT_SCHEMA, error_result
from cosmos_curator.next.recipes.mp4_index.placement import index_artifact_location
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.next.utils.media_reader import (
    MediaObjectError,
    MediaObjectReader,
    MediaSizeLimitError,
    classify_media_error,
)
from cosmos_curator.next.utils.storage import read_media_if_present, write_if_absent
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.index_artifact import (
    InvalidIndexArtifactError,
    McapIndexArtifact,
    read_index_artifact,
    write_index_artifact,
)
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index
from cosmos_curator.sensors.contracts import Decoder, StreamMetadata, TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder

_DATA_TYPES: dict[str, type[GpsData | ImuData | EgoTrajectory]] = {
    "gps": GpsData,
    "imu": ImuData,
    "egotrajectory": EgoTrajectory,
}


class IndexMcapFiles:
    """Index file batches while reusing decoder configuration and worker-local storage clients."""

    def __init__(self, config: ResolvedMcapIndexConfig) -> None:
        """Initialize process-local decoder and transport state."""
        self.config = config
        self.contract_id = canonical_digest(config.artifact_contract)
        self.reader = MediaObjectReader(
            storage_profile=config.execution.storage_profile, max_attempts=config.execution.media_attempts
        )
        self.decoders: list[Decoder[Any, Any]] = [
            ProtobufDecoder(
                rule.mapping,
                data_type=_DATA_TYPES[rule.decoder],
                time_axes=[TimeAxis(field, clock) for field, clock in rule.time_axes.items()],
            )
            for rule in config.index.channels
        ]
        self._clients: dict[str, StorageClient | None] = {}

    def _client(self, uri: str) -> StorageClient | None:
        key = backend_key(uri)
        if key not in self._clients:
            self._clients[key] = get_storage_client(uri, profile_name=self.config.execution.storage_profile)
        return self._clients[key]

    def _source_stat(self, uri: str) -> tuple[int, str | None]:
        try:
            if not is_remote_path(uri):
                stat_local = Path(uri).stat()
                return stat_local.st_size, str(stat_local.st_mtime_ns)
            client = self._client(uri)
            assert client is not None
            stat = client.stat(path_to_prefix(uri))
        except Exception as exc:
            raise classify_media_error(uri, exc, storage_profile=self.config.execution.storage_profile) from exc
        if stat.size_bytes is None:
            msg = f"source metadata omitted object size: {uri}"
            raise RuntimeError(msg)
        return stat.size_bytes, stat.etag

    def _select(self, streams: Mapping[int, StreamMetadata]) -> tuple[dict[int, Decoder[Any, Any]], dict[str, Any]]:
        decoders: dict[int, Decoder[Any, Any]] = {}
        contracts = []
        for channel_id, metadata in sorted(streams.items()):
            matched = [
                position
                for position, rule in enumerate(self.config.index.channels)
                if rule.schema_name == metadata.schema_name and (rule.topic is None or rule.topic == metadata.name)
            ]
            if not matched:
                continue
            if len(matched) != 1:
                msg = f"multiple configured rules match channel {channel_id}: {metadata.name}"
                raise RuntimeError(msg)
            if metadata.encoding != "protobuf" or metadata.schema_encoding != "protobuf":
                msg = f"selected channel {channel_id} does not use protobuf encoding"
                raise ValueError(msg)
            position = matched[0]
            rule = self.config.index.channels[position]
            decoders[channel_id] = self.decoders[position]
            contracts.append(
                {
                    "channel_id": channel_id,
                    "extractor_id": f"{rule.decoder}-protobuf",
                    "extractor_version": "1",
                    "configuration": {"mapping": rule.mapping},
                    "time_axes": [{"field": field, "clock": clock} for field, clock in sorted(rule.time_axes.items())],
                }
            )
        if not decoders:
            msg = "no MCAP channels match configured schema/topic rules"
            raise ValueError(msg)
        return decoders, {"indexing_version": self.config.index.indexing_version, "streams": contracts}

    def _cached(self, location: str, uri: str, size: int, revision: str | None) -> McapIndexArtifact | None:
        payload = read_media_if_present(
            location, storage_profile=self.config.execution.storage_profile, client=self._client(location)
        )
        if payload is None:
            return None
        artifact = read_index_artifact(payload)
        _, contract = self._select(artifact.mcap_index().streams)
        artifact.validate_compatibility(
            source_id=uri, source_size_bytes=size, source_revision=revision, content_contract=contract
        )
        return artifact

    def _build(self, path: Path, uri: str, revision: str | None) -> McapIndexArtifact:
        with path.open("rb") as source:
            with McapContainer(source) as container:
                decoders, contract = self._select(container.streams)
            index = build_mcap_index(source, decoders=decoders, content_contract=contract)
        return McapIndexArtifact.from_index(index, source_id=uri, source_revision=revision)

    def _result(self, item: dict[str, Any], artifact: McapIndexArtifact, location: str) -> dict[str, Any]:
        index = artifact.mcap_index()
        channels = []
        for channel_id, stream in index.stream_indexes.items():
            channels.append(
                {
                    "channel_id": channel_id,
                    "topic": stream.metadata.name,
                    "schema_name": stream.metadata.schema_name,
                    "message_count": len(stream.locations),
                    "time_axes": [
                        {
                            "field": field,
                            "clock": clock,
                            "min_ns": int(values.min()) if len(values) else None,
                            "max_ns": int(values.max()) if len(values) else None,
                        }
                        for field, clock in stream.time_axes.items()
                        for values in [stream.timelines[field]]
                    ],
                }
            )
        return {
            **item,
            "source_size_bytes": artifact.source_size_bytes,
            "source_revision": artifact.source_revision,
            "index_uri": location,
            "contract_id": self.contract_id,
            "channels": channels,
            "error_stage": None,
            "error_message": None,
        }

    def _index(self, item: dict[str, Any]) -> dict[str, Any]:
        uri = item["source_uri"]
        size, revision = self._source_stat(uri)
        location = index_artifact_location(
            uri,
            root=self.config.output.index_root,
            optional_path=self.config.output.index_placement.optional_path,
            session_id_path_depth=self.config.execution.session_id_path_depth,
        )
        artifact = self._cached(location, uri, size, revision)
        if artifact is not None:
            return self._result(item, artifact, location)
        with self.reader.local_path(uri, max_bytes=self.config.execution.source_max_bytes) as path:
            if path.stat().st_size != size:
                msg = f"source size changed during staging: {uri}"
                raise RuntimeError(msg)
            try:
                artifact = self._build(path, uri, revision)
            except InvalidIndexArtifactError:
                raise
            except (ValueError, EOFError, McapError) as exc:
                return error_result(
                    item, contract_id=self.contract_id, stage="index", error=f"{type(exc).__name__}: {exc}"
                )
        with TemporaryDirectory(prefix="mcap_index_") as temporary:
            artifact_path = Path(temporary) / "index.arrow"
            with artifact_path.open("wb") as sink:
                write_index_artifact(artifact, sink)
            if not write_if_absent(
                location,
                artifact_path,
                storage_profile=self.config.execution.storage_profile,
                client=self._client(location),
            ):
                cached = self._cached(location, uri, size, revision)
                if cached is None:
                    msg = f"existing MCAP artifact disappeared during publication: {location}"
                    raise RuntimeError(msg)
                artifact = cached
        return self._result(item, artifact, location)

    def __call__(self, batch: pa.Table) -> pa.Table:
        """Return one complete outcome per file after its artifact is durable."""
        results = []
        for item in batch.to_pylist():
            try:
                results.append(self._index(item))
            except MediaSizeLimitError:
                raise
            except MediaObjectError as exc:
                results.append(
                    error_result(
                        item, contract_id=self.contract_id, stage="source-read", error=f"{type(exc).__name__}: {exc}"
                    )
                )
        return pa.Table.from_pylist(results, schema=RESULT_SCHEMA)
