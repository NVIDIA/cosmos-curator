# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actor-local storage clients and bounded immutable input caches."""

from functools import cached_property, lru_cache

from cosmos_curator.core.sensors.data.mp4 import IndexedVideo
from cosmos_curator.core.sensors.sensors.streaming_camera_sensor import StreamingCameraSensor
from cosmos_curator.core.sensors.types.types import VideoFrameAlignmentField
from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.core.utils.storage.storage_utils import backend_key, get_storage_client
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.identities import make_split_contract_digest
from cosmos_curator.next.recipes.multimodal_split.index_input import timeline_sha256


class EpisodeSetup:
    """Reuse clients and immutable index data; retain no streams or decoded frames."""

    def __init__(self, config: ResolvedMultimodalSplitConfig, *, storage_profile: str) -> None:
        """Bind caches to one actor's configuration and credential profile."""
        self.config = config
        self.storage_profile = storage_profile
        self.split_contract_digest = make_split_contract_digest(config)
        self._clients: dict[tuple[str, bool], StorageClient | None] = {}
        self.camera = lru_cache(maxsize=len(config.cameras))(self._load_camera)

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

    def _load_camera(self, uri: str, alignment_field: str, media_size_bytes: int) -> tuple[IndexedVideo, str]:
        indexed = self.index.require_indexed_video_for(
            uri,
            storage_profile=self.storage_profile,
            client=self.client(uri),
            media_size_bytes=media_size_bytes,
        )
        sensor = StreamingCameraSensor(
            metadata=indexed.metadata,
            frame_index=indexed.frame_index,
            alignment_field=VideoFrameAlignmentField(alignment_field),
        )
        return indexed, timeline_sha256(sensor.timestamps_ns)
