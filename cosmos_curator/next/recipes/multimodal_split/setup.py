# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actor-local storage clients and bounded immutable input caches."""

from functools import cached_property, lru_cache

from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.core.utils.storage.storage_utils import backend_key, get_storage_client
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.identities import make_split_contract_digest
from cosmos_curator.next.recipes.multimodal_split.index_input import (
    read_mcap_artifact,
    timeline_sha256,
)
from cosmos_curator.next.utils.media_reader import MediaObjectReader
from cosmos_curator.sensors.containers.mcap.index import McapIndex
from cosmos_curator.sensors.containers.mcap.index_artifact import McapIndexArtifact
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.contracts import TimeAxis


class EpisodeSetup:
    """Reuse clients and immutable index data; retain no streams or decoded frames."""

    def __init__(self, config: ResolvedMultimodalSplitConfig, *, storage_profile: str) -> None:
        """Bind caches to one actor's configuration and credential profile."""
        self.config = config
        self.storage_profile = storage_profile
        self.split_contract_digest = make_split_contract_digest(config)
        self._clients: dict[tuple[str, bool], StorageClient | None] = {}
        self.camera = lru_cache(maxsize=len(config.cameras))(self._load_camera)
        self.mcap = lru_cache(maxsize=max(1, len(config.mcap_sensors)))(self._load_mcap)
        self.media = MediaObjectReader(storage_profile=storage_profile)

    def client(self, location: str, *, overwrite: bool = False) -> StorageClient | None:
        """Reuse successful client resolutions by backend and write permission."""
        key = (backend_key(location), overwrite)
        if key not in self._clients:
            self._clients[key] = get_storage_client(
                location, profile_name=self.storage_profile, can_overwrite=overwrite
            )
        return self._clients[key]

    @cached_property
    def index(self) -> Mp4IndexLookup:
        """Pin the input manifest on first use; failed opens remain retryable."""
        return Mp4IndexLookup.open_required(self.config.input.mp4_index_uri, storage_profile=self.storage_profile)

    def _load_camera(self, uri: str, timestamp_field: str, media_size_bytes: int) -> tuple[Mp4Index, str]:
        indexed = self.index.require_indexed_video_for(
            uri,
            storage_profile=self.storage_profile,
            client=self.client(uri),
            media_size_bytes=media_size_bytes,
        )
        clock = next(iter(self.config.cameras.values())).time_axis.clock
        index = Mp4Index(indexed, {timestamp_field: clock})
        return index, timeline_sha256(index.timestamps_ns(TimeAxis(timestamp_field, clock)))

    def _load_mcap(self, uri: str) -> tuple[McapIndexArtifact, McapIndex]:
        artifact = read_mcap_artifact(uri, reader=self.media)
        return artifact, artifact.mcap_index()
