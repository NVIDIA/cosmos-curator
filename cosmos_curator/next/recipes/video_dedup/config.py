# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict video-dedup configuration: the clustering and retention settings are the result contract."""

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cosmos_curator.next.core.config import apply_dotted_overrides
from cosmos_curator.next.recipes.video_embed.config import ModelVariant
from cosmos_curator.next.utils.uris import normalize_location

Device = Literal["cuda", "cpu"]


class _Config(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class InputConfig(_Config):
    """The canonical clip table that video-embed enriched."""

    media_root: str = Field(min_length=1)
    clips_lance_uri: str = Field(default="", description="Defaults to <media_root>/lance.")

    @field_validator("media_root", "clips_lance_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return normalize_location(value)


class EmbeddingConfig(_Config):
    """Which video-embed vector field to deduplicate; the variant names the field."""

    variant: ModelVariant = "336p"


class ClusteringConfig(_Config):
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


class DedupConfig(_Config):
    """The SemDeDup threshold; nearest similarities are stored, so other thresholds can be applied later."""

    eps: float = Field(
        default=0.01,
        ge=1e-4,
        lt=1.0,
        allow_inf_nan=False,
        description="A clip is a duplicate when its nearest earlier similarity exceeds 1 - eps.",
    )


class ExecutionConfig(_Config):
    """Resources, storage, and publication tuning, excluded from the result contract."""

    storage_profile: str = Field(default="default", min_length=1)
    device: Device = Field(
        default="cuda",
        description="Where the e-means fit and per-cluster similarity run; 'cpu' suits small runs and tests.",
    )
    lance_read_batch_size: int = Field(default=4_096, ge=1, description="Clip rows per Lance scanner batch.")
    publication_memory_gib: float = Field(
        default=8.0,
        gt=0,
        allow_inf_nan=False,
        description="Memory reserved per fragment preparation task in GiB.",
    )
    commit_attempts: int = Field(default=5, ge=1, description="Attempts for registering the field and publishing.")
    progress: bool = False


class ResolvedVideoDedupConfig(_Config):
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


def resolve_config_data(data: Mapping[str, object], *, overrides: Sequence[str] = ()) -> ResolvedVideoDedupConfig:
    """Resolve defaults and typed overrides without importing the runtime."""
    values = copy.deepcopy(dict(data))
    apply_dotted_overrides(values, overrides)
    return ResolvedVideoDedupConfig.model_validate(values)


def resolve_config(path: str | Path, *, overrides: Sequence[str] = ()) -> ResolvedVideoDedupConfig:
    """Read YAML or JSON through the same strict resolver used by the CLI."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = "video-dedup config must be a mapping"
        raise TypeError(msg)
    return resolve_config_data(data, overrides=overrides)


def resolved_config_to_json(config: ResolvedVideoDedupConfig) -> str:
    """Render canonical configuration without runtime credentials."""
    return json.dumps(config.model_dump(mode="json"), indent=2, sort_keys=True)


def config_schema_json() -> str:
    """Render the strict configuration schema."""
    return json.dumps(ResolvedVideoDedupConfig.model_json_schema(), indent=2)


def config_template() -> dict[str, object]:
    """Show every default, leaving the derived table location tied to the media root."""
    return resolve_config_data(
        {"schema_version": 1, "kind": "video-dedup", "input": {"media_root": "s3://example-bucket/curated/videos"}}
    ).model_dump(mode="json", exclude={"input": {"clips_lance_uri"}})


def config_template_yaml() -> str:
    """Describe the input, clustering, and threshold defaults alongside a runnable template."""
    return (
        "# Deduplicates the video-embed vectors of embedding.variant (224p, 336p, 448p) on input.clips_lance_uri,\n"
        "# which defaults to <media_root>/lance. Clips whose embedding is pending or failed are left NULL.\n"
        "# k = ceil(eligible clips / clustering.mean_cluster_rows); e-means trains on ~fit_sample_rows clips.\n"
        "# A clip is a duplicate when its nearest earlier similarity in its cluster exceeds 1 - dedup.eps.\n"
        "# execution.device 'cuda' runs the fit and each cluster's similarity on one GPU per task.\n"
        + yaml.safe_dump(config_template(), sort_keys=False)
    )


def config_template_payload() -> dict[str, object]:
    """Describe the recipe for the generic pipeline CLI."""
    return {
        "kind": "video-dedup",
        "description": "Mark near-duplicate clips with SemDeDup over video-embed vectors, clustered by e-means.",
        "required_fields": [
            {"path": "schema_version", "example": 1},
            {"path": "kind", "example": "video-dedup"},
            {"path": "input.media_root", "example": "s3://example-bucket/curated/videos"},
        ],
        "config": config_template(),
    }
