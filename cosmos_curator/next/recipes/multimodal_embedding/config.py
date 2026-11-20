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

"""Strict configuration for the ``multimodal-embedding`` recipe."""

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.recipes.result_keys import RESULT_KEY_PATTERN, camera_result_key
from cosmos_curator.next.utils.uris import normalize_location

SchemaVersion = Literal[1]
MultimodalEmbeddingKind = Literal["multimodal-embedding"]
ModelVariant = Literal["cosmos_embed1_224p", "cosmos_embed1_336p", "cosmos_embed1_448p"]


def _default_staging_root(episodes_lance_uri: str) -> str:
    if episodes_lance_uri.lower().startswith("s3://"):
        parent = episodes_lance_uri.rsplit("/", 1)[0]
        return f"{parent.rstrip('/')}/staging/multimodal-embedding"
    return str(Path(episodes_lance_uri).parent / "staging" / "multimodal-embedding")


class MultimodalEmbeddingInputConfig(ConfigSection):
    """Canonical ``episodes.lance`` produced by ``multimodal-split``."""

    episodes_lance_uri: str = Field(
        min_length=1,
        description=(
            "Canonical episodes table written by multimodal-split, as a local path, file:// URI, or s3:// URI. "
            "output.staging_root_uri defaults to staging/multimodal-embedding beside it; set it to stage elsewhere."
        ),
    )

    @field_validator("episodes_lance_uri")
    @classmethod
    def _normalize_episodes_uri(cls, location: str) -> str:
        return normalize_location(location)


class VideoEmbeddingConfig(ConfigSection):
    """Select a nonempty camera list, or discover all cameras from the input table."""

    camera_keys: list[str] | Literal["all"] = Field(
        default="all",
        description=(
            "all embeds every camera MP4 per canonical episode, discovering the cameras from the input table. "
            "A nonempty list of distinct names limits the selected views, such as [front_wide, rear]; "
            "[front_wide] selects one camera. Every selected camera must appear exactly once in every episode."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _default_selection(cls, value: object) -> object:
        return {} if value is None else value

    @field_validator("camera_keys")
    @classmethod
    def _validate_camera_keys(cls, value: list[str] | Literal["all"]) -> list[str] | Literal["all"]:
        if isinstance(value, list):
            if not value or len(value) != len(set(value)):
                msg = "video.camera_keys must be a nonempty list of distinct cameras or 'all'"
                raise ValueError(msg)
            if any(not key or key != key.strip() for key in value):
                msg = "video.camera_keys cannot contain empty names or surrounding whitespace"
                raise ValueError(msg)
            return sorted(value)
        return value


class MultimodalEmbeddingModelConfig(ConfigSection):
    """Pinned video model choice; arbitrary checkpoints are not supported."""

    variant: ModelVariant = Field(
        default="cosmos_embed1_336p",
        description=(
            "Cosmos-Embed1 variant: cosmos_embed1_224p, cosmos_embed1_336p, or cosmos_embed1_448p. Each samples "
            "eight endpoint-inclusive frames, with the pinned processor defaults unchanged."
        ),
    )


class MultimodalEmbeddingOutputConfig(ConfigSection):
    """Result namespace and durable staging location."""

    result_key: str = Field(
        default="default",
        pattern=RESULT_KEY_PATTERN,
        description="Base result key, part of every vector and metadata field name.",
    )
    tag_camera_key: bool = Field(
        default=True,
        description=(
            "Name each camera's fields with <result_key>_<camera_key>, using the exact camera key. Tagged keys "
            "must match ^[a-z][a-z0-9_]{0,47}$; cameras are never renamed or truncated. Disable tagging only with "
            "an explicit one-camera video.camera_keys list and a valid result_key."
        ),
    )
    staging_root_uri: str = Field(
        default="",
        description="Recovery workspace. Defaults to staging/multimodal-embedding beside input.episodes_lance_uri.",
    )

    @field_validator("staging_root_uri")
    @classmethod
    def _normalize_staging_uri(cls, location: str) -> str:
        return normalize_location(location)


class EmbeddingSelectionConfig(ConfigSection):
    """Eligibility policy, deliberately excluded from the vector contract."""

    max_episode_duration_s: float = Field(
        default=60.0,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Longest eligible episode in seconds; longer episodes get an unsupported_duration result without a "
            "vector. It decides which rows are eligible; it does not change eligible vector values. A new maximum "
            "scopes staging; completed rows are not reconsidered until the planned rewrite phase."
        ),
    )
    # Reserved as Literal[False] until the rewrite phase lands, so the schema shows the only
    # accepted value and configs that already spell out false keep validating.
    retry_errors: Literal[False] = Field(
        default=False,
        description=(
            "Recompute published error results. Not supported yet, so only false is accepted; use a new "
            "output.result_key to recompute."
        ),
    )


class MultimodalEmbeddingExecutionConfig(ConfigSection):
    """Runtime tuning, deliberately excluded from the vector contract."""

    storage_profile: str = Field(
        default="default",
        min_length=1,
        description="Credential profile for the episodes table, the staging root, and the camera media.",
    )
    media_concurrency: Concurrency = Field(
        default="auto",
        description=(
            "A positive limit on media-download actors, or auto to let Ray scale them within each node's "
            "curator_io capacity."
        ),
    )
    decode_concurrency: Concurrency = Field(
        default="auto",
        description=(
            "A positive limit on CPU decode and preprocessing actors, or auto to let Ray scale them with available "
            "CPUs and memory."
        ),
    )
    inference_concurrency: Concurrency = Field(
        default="auto",
        description=(
            "Maximum GPU inference actors, or auto to grow with live GPUs up to one actor per inference batch of "
            "selected camera videos."
        ),
    )
    inference_batch_size: int = Field(
        default=4,
        ge=1,
        description=(
            "Videos per inference batch, counting each selected camera separately. Increase it only when the "
            "target GPU has sufficient memory."
        ),
    )
    inference_cpus: float = Field(
        default=1.0, gt=0.0, allow_inf_nan=False, description="CPU reservation per inference actor."
    )
    inference_gpus: float = Field(
        default=1.0, gt=0.0, allow_inf_nan=False, description="GPU reservation per inference actor."
    )
    decode_cpus: int = Field(
        default=1, ge=1, description="CPU reservation per decode actor, also its decoder and preprocessor threads."
    )
    decode_memory_gib: float = Field(
        default=2.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Memory per decode actor in GiB: a scheduling reservation, not a hard memory limit.",
    )
    media_attempts: int = Field(
        default=3, ge=1, description="Attempts per camera MP4 read for transient storage faults."
    )
    lance_read_batch_size: int = Field(
        default=256,
        ge=1,
        description="Episodes per Lance scanner batch, and episode-camera pairs per block before download.",
    )
    parquet_rows_per_file: int = Field(
        default=4_096,
        ge=1,
        description="Staged episode-camera results per Parquet file in the recovery workspace.",
    )
    commit_attempts: int = Field(
        default=5, ge=1, description="Attempts for registering the result fields and for publication."
    )
    progress: bool = Field(default=False, description="Show Ray Data progress bars.")


class ResolvedMultimodalEmbeddingConfig(RecipeConfig):
    """Canonical v1 configuration for video-only AV embedding."""

    schema_version: SchemaVersion
    kind: MultimodalEmbeddingKind
    input: MultimodalEmbeddingInputConfig
    video: VideoEmbeddingConfig = Field(default_factory=VideoEmbeddingConfig)
    model: MultimodalEmbeddingModelConfig = Field(
        default_factory=MultimodalEmbeddingModelConfig,
        description=(
            "Stage model assets under /config/models on the driver and all nodes that may run recipe actors; "
            "Cosmos-Embed1 CPU preparation needs its checkpoint processor files too."
        ),
    )
    output: MultimodalEmbeddingOutputConfig = Field(default_factory=MultimodalEmbeddingOutputConfig)
    selection: EmbeddingSelectionConfig = Field(
        default_factory=EmbeddingSelectionConfig,
        description="Eligibility policy, excluded from the vector contract.",
    )
    execution: MultimodalEmbeddingExecutionConfig = Field(
        default_factory=MultimodalEmbeddingExecutionConfig,
        description="Runtime tuning, excluded from the vector contract.",
    )

    @model_validator(mode="before")
    @classmethod
    def _derive_staging_root(cls, value: object) -> object:
        """Resolve output defaults for mappings and typed nested config objects alike."""
        if not isinstance(value, Mapping):
            return value
        resolved = copy.deepcopy(dict(value))
        for section, config_type in (
            ("input", MultimodalEmbeddingInputConfig),
            ("video", VideoEmbeddingConfig),
            ("output", MultimodalEmbeddingOutputConfig),
        ):
            nested = resolved.get(section)
            if isinstance(nested, config_type):
                resolved[section] = nested.model_dump(exclude_unset=True)
        input_mapping = resolved.get("input")
        if not isinstance(input_mapping, Mapping):
            return resolved
        episodes_uri = input_mapping.get("episodes_lance_uri")
        if not isinstance(episodes_uri, str):
            return resolved
        normalized_uri = normalize_location(episodes_uri)
        output_mapping = resolved.get("output", {})
        if not isinstance(output_mapping, Mapping):
            return resolved
        output = dict(output_mapping)
        output.setdefault("staging_root_uri", _default_staging_root(normalized_uri))
        resolved["output"] = output
        return resolved

    @model_validator(mode="after")
    def _validate_result_namespace(self) -> "ResolvedMultimodalEmbeddingConfig":
        if not self.output.tag_camera_key and (
            not isinstance(self.video.camera_keys, list) or len(self.video.camera_keys) != 1
        ):
            msg = "output.tag_camera_key: false requires an explicit one-camera video.camera_keys list"
            raise ValueError(msg)
        if isinstance(self.video.camera_keys, list):
            for camera_key in self.video.camera_keys:
                self.result_key_for_camera(camera_key)
        return self

    def result_key_for_camera(self, camera_key: str) -> str:
        """Derive the namespace from config and camera identity, never table history."""
        return (
            camera_result_key(self.output.result_key, camera_key)
            if self.output.tag_camera_key
            else self.output.result_key
        )
