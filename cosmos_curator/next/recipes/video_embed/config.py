# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict video-embed configuration; model preprocessing is a pinned contract."""

import copy
from collections.abc import Mapping
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.utils.uris import normalize_location

ModelVariant = Literal["224p", "336p", "448p"]


class InputConfig(ConfigSection):
    """Completed video-transcode clips, from either cutting strategy."""

    media_root: str = Field(
        min_length=1,
        description=(
            "Video-transcode media root. input.clips_lance_uri defaults to <media_root>/lance and "
            "output.staging_root_uri to <media_root>/staging/video-embed; set either to override it."
        ),
    )
    clips_lance_uri: str = Field(default="", description="Defaults to <media_root>/lance.")

    @field_validator("media_root", "clips_lance_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return normalize_location(value)


class OutputConfig(ConfigSection):
    """Durable temporary results, readable by every worker and replacement driver."""

    staging_root_uri: str = Field(default="", description="Defaults to <media_root>/staging/video-embed.")

    @field_validator("staging_root_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return normalize_location(value)


class ModelConfig(ConfigSection):
    """Only the three repository-pinned Cosmos-Embed1 checkpoints are supported."""

    variant: ModelVariant = Field(
        default="336p",
        description=(
            "Cosmos-Embed1 variant: 224p, 336p, or 448p. Each variant fills its own "
            "embedding_cosmos_embed1_<variant>_v1 fields."
        ),
    )


class ExecutionConfig(EnrichmentExecutionConfig):
    """Resource and durability tuning, excluded from embedding identity."""

    lance_read_batch_size: int = Field(
        default=128, ge=1, description="Clip rows per Lance scanner batch and per download task."
    )
    media_attempts: int = Field(default=3, ge=1, description="Attempts per clip download for transient storage faults.")
    inference_concurrency: Concurrency = Field(
        default="auto",
        description=(
            "Maximum inference actors, or auto to grow with live GPUs up to one actor per batch of selected clips."
        ),
    )
    inference_gpus: float = Field(
        default=1.0,
        gt=0,
        le=1,
        allow_inf_nan=False,
        description="GPU share reserved by each inference actor; a fraction places several actors on one GPU.",
    )
    inference_batch_size: int = Field(
        default=16, ge=1, description="Clips per inference actor call, embedded together in one model call."
    )


class ResolvedVideoEmbedConfig(RecipeConfig):
    """One visual embedding per clip, atomically published across all selected fragments."""

    schema_version: Literal[1]
    kind: Literal["video-embed"]
    input: InputConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    model: ModelConfig = Field(
        default_factory=ModelConfig,
        description=(
            "Pinned Cosmos-Embed1 checkpoint. Weights must already be staged under /config/models/<model_id> on every "
            "inference node. NVDEC samples eight evenly spaced frames; the pinned processor runs on the GPU."
        ),
    )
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
        root = source["media_root"].rstrip("/")
        source.setdefault("clips_lance_uri", f"{root}/lance")
        result["input"] = source
        output = result.get("output", {})
        if isinstance(output, Mapping):
            output = dict(output)
            output.setdefault("staging_root_uri", f"{root}/staging/video-embed")
            result["output"] = output
        return result

    @model_validator(mode="after")
    def _separate(self) -> Self:
        locations = [self.input.clips_lance_uri, self.output.staging_root_uri, f"{self.input.media_root}/clips"]
        for index, left in enumerate(locations):
            for right in locations[index + 1 :]:
                if left == right or left.startswith(right + "/") or right.startswith(left + "/"):
                    msg = "Lance, staging, and clip locations must be separate directories"
                    raise ValueError(msg)
        return self
