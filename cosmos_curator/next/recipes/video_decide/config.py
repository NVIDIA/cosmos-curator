# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration and deterministic resolution for ``video-decide``."""

import copy
from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StringConstraints, field_validator, model_validator

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.core.types import IDENTIFIER_PATTERN
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.inference.decision_questions import QuestionSet
from cosmos_curator.next.recipes.video_caption.config import ModelVariant as CaptionVariant
from cosmos_curator.next.utils.uris import join_location, normalize_location

SchemaVersion = Literal[1]
VideoDecideKind = Literal["video-decide"]
ModelVariant = Literal["d3"]
_METADATA_SUFFIX = "_metadata"


def _not_a_metadata_name(name: str) -> str:
    # Set <name> stores decision_<name>_metadata, which is the answers field of a set named <name>_metadata.
    if name.endswith(_METADATA_SUFFIX):
        msg = f"a decision set name must not end in {_METADATA_SUFFIX}, the suffix of every set's metadata field"
        raise ValueError(msg)
    return name


# Leaves room for the ``decision_`` prefix and ``_metadata`` suffix in field names.
DecisionSetName = Annotated[
    str, StringConstraints(pattern=IDENTIFIER_PATTERN, max_length=48), AfterValidator(_not_a_metadata_name)
]


class VideoDecideInputConfig(ConfigSection):
    """The canonical clip table, captioned by ``video-caption``."""

    media_root: str = Field(
        min_length=1,
        examples=["s3://example-bucket/curated/video-transcode"],
        description=(
            "Video-transcode media root. input.clips_lance_uri defaults to <media_root>/lance and "
            "output.staging_root_uri to <media_root>/staging/video-decide; set either to override it."
        ),
    )
    clips_lance_uri: str = Field(default="", description="Defaults to <media_root>/lance.")
    caption_variant: CaptionVariant = Field(
        default="qwen3_8_27b_fp8",
        description=(
            "The video-caption variant whose captions are each clip's state. Every clip must hold a terminal "
            "caption_<variant>_v1 result before a run starts."
        ),
    )

    @field_validator("media_root", "clips_lance_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return normalize_location(value)


class DecisionSetConfig(ConfigSection):
    """One named, versioned set of typed questions asked about every clip."""

    name: DecisionSetName = Field(
        examples=["scene_v1"],
        description=(
            "Names the output fields decision_<name> and decision_<name>_metadata, so it must not end in "
            "_metadata. Changing a question or the model changes the results, so it needs a new name, such as a "
            "bumped version suffix."
        ),
    )
    questions: QuestionSet


class VideoDecideModelConfig(ConfigSection):
    """Pinned decision model; arbitrary model IDs and weights paths are forbidden."""

    variant: ModelVariant = Field(
        default="d3",
        description=(
            "Pinned decision model: d3, the Decision 3.0 model of vLLM Semantic Router (Apache-2.0, Qwen3.8-27B "
            "backbone), read through vLLM's structured decisions."
        ),
    )


class VideoDecideOutputConfig(ConfigSection):
    """Durable recovery workspace, derived from the media root by default."""

    staging_root_uri: str = Field(default="", description="Defaults to <media_root>/staging/video-decide.")

    @field_validator("staging_root_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return normalize_location(value)


class VideoDecideExecutionConfig(EnrichmentExecutionConfig):
    """Execution-only tuning, excluded from decision identity."""

    inference_concurrency: Concurrency = Field(
        default="auto",
        description=(
            "Maximum decision engine replicas, one GPU each, or auto. The pool starts with the replicas the GPUs "
            "free at startup can hold, grows as GPUs join, and never exceeds one replica per inference batch of "
            "selected clips."
        ),
    )
    inference_batch_size: int = Field(default=16, ge=1, description="Clips per decision actor call.")
    max_concurrent_batches: int = Field(
        default=4, ge=1, description="Concurrent actor calls per replica, so the engine always holds queued reads."
    )
    max_model_len: int = Field(
        default=32_768,
        ge=1_024,
        description=(
            "Longest read, a caption plus one question, the engine admits; a longer read fails the run rather "
            "than being truncated. The default fits the model on an 80 GB GPU; the model's own maximum does not."
        ),
    )


class ResolvedVideoDecideConfig(RecipeConfig):
    """Canonical v1 execution config for Curator Next ``video-decide``."""

    schema_version: SchemaVersion
    kind: VideoDecideKind
    input: VideoDecideInputConfig
    decisions: DecisionSetConfig
    model: VideoDecideModelConfig = Field(
        default_factory=VideoDecideModelConfig,
        description=(
            "Pinned decision model. Weights must already exist under /config/models on every inference worker; "
            "the runtime does not download them."
        ),
    )
    output: VideoDecideOutputConfig = Field(default_factory=VideoDecideOutputConfig)
    execution: VideoDecideExecutionConfig = Field(default_factory=VideoDecideExecutionConfig)

    @model_validator(mode="before")
    @classmethod
    def _derive_locations(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        resolved = copy.deepcopy(dict(value))
        source = resolved.get("input")
        if not isinstance(source, Mapping) or not isinstance(source.get("media_root"), str):
            return resolved
        source = dict(source)
        root = source["media_root"]
        source.setdefault("clips_lance_uri", join_location(root, "lance"))
        resolved["input"] = source
        output = resolved.get("output", {})
        if isinstance(output, Mapping):
            output = dict(output)
            output.setdefault("staging_root_uri", join_location(join_location(root, "staging"), "video-decide"))
            resolved["output"] = output
        return resolved

    @model_validator(mode="after")
    def _separate(self) -> Self:
        table, staging = self.input.clips_lance_uri, self.output.staging_root_uri
        if table == staging or table.startswith(staging + "/") or staging.startswith(table + "/"):
            msg = "The clip table and the staging root must be separate directories"
            raise ValueError(msg)
        return self
