# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict video-dedup configuration: the clustering and retention settings are the result contract."""

import copy
from collections.abc import Mapping
from typing import Literal

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.core.config import ConfigSection, RecipeConfig
from cosmos_curator.next.recipes.video_embed.config import ModelVariant
from cosmos_curator.next.utils.uris import normalize_location

Device = Literal["cuda", "cpu"]


class InputConfig(ConfigSection):
    """The canonical clip table that video-embed enriched."""

    media_root: str = Field(
        min_length=1,
        description=(
            "Video-transcode media root. input.clips_lance_uri defaults to <media_root>/lance; set it to override."
        ),
    )
    clips_lance_uri: str = Field(default="", description="Defaults to <media_root>/lance.")

    @field_validator("media_root", "clips_lance_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return normalize_location(value)


class EmbeddingConfig(ConfigSection):
    """Which video-embed vector field to deduplicate; the variant names the field."""

    variant: ModelVariant = Field(
        default="336p",
        description=(
            "Cosmos-Embed1 variant whose video-embed vectors are deduplicated: 224p, 336p, or 448p. Each variant "
            "publishes its own dedup_cosmos_embed1_<variant>_v1 column; clips whose embedding is pending or failed "
            "are left NULL."
        ),
    )


class ClusteringConfig(ConfigSection):
    """Spherical e-means partition that bounds each all-pairs comparison to one cluster."""

    mean_cluster_rows: int = Field(
        default=10_000,
        ge=1,
        description="Target mean clips per cluster: k = ceil(eligible clips / mean_cluster_rows).",
    )
    fit_sample_rows: int = Field(
        default=1_000_000,
        ge=1,
        description="Clips in the uniform sample that trains the centroids; smaller tables are used whole.",
    )
    epochs: int = Field(default=5, ge=1, description="e-means passes over the fit sample.")
    seed: int = Field(default=42, ge=0, description="Seeds the fit sample and e-means.")


class DedupConfig(ConfigSection):
    """The SemDeDup threshold; nearest similarities are stored, so other thresholds can be applied later."""

    eps: float = Field(
        default=0.01,
        ge=1e-4,
        lt=1.0,
        allow_inf_nan=False,
        description="A clip is a duplicate when its nearest earlier similarity in its cluster exceeds 1 - eps.",
    )


class ExecutionConfig(ConfigSection):
    """Resources, storage, and publication tuning, excluded from the result contract."""

    storage_profile: str = Field(default="default", min_length=1, description="Credential profile for the clip table.")
    device: Device = Field(
        default="cuda",
        description=(
            "Where the e-means fit and per-cluster similarity run: 'cuda' uses one GPU per task; "
            "'cpu' suits small runs and tests."
        ),
    )
    lance_read_batch_size: int = Field(default=4_096, ge=1, description="Clip rows per Lance scanner batch.")
    publication_memory_gib: float = Field(
        default=8.0,
        gt=0,
        allow_inf_nan=False,
        description="Memory reserved per fragment preparation task in GiB.",
    )
    commit_attempts: int = Field(default=5, ge=1, description="Attempts for registering the field and publishing.")
    progress: bool = Field(default=False, description="Show Ray Data progress bars.")


class ResolvedVideoDedupConfig(RecipeConfig):
    """Mark near-duplicate clips with SemDeDup over video-embed vectors, in one atomic Lance update."""

    schema_version: Literal[1]
    kind: Literal["video-dedup"]
    input: InputConfig
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    dedup: DedupConfig = Field(default_factory=DedupConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    @model_validator(mode="before")
    @classmethod
    def _locations(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        result = copy.deepcopy(dict(value))
        source = result.get("input")
        if not isinstance(source, Mapping) or not isinstance(source.get("media_root"), str):
            return result
        source = dict(source)
        source.setdefault("clips_lance_uri", f"{source['media_root'].rstrip('/')}/lance")
        result["input"] = source
        return result
