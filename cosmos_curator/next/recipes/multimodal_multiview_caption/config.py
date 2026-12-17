# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration for multimodal-multiview-caption."""

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.recipes.multimodal_alignment import ToleranceSeconds
from cosmos_curator.next.recipes.result_keys import RESULT_KEY_PATTERN, is_valid_result_key
from cosmos_curator.next.utils.local_uri import local_media_path
from cosmos_curator.next.utils.uris import normalize_s3_uri
from cosmos_curator.sensors.clock_config import (
    ClockMappingConfig,
    validate_clock_mappings,
    validate_sensor_clock_mapping,
)


def _normalize_location(location: str, *, label: str) -> str:
    if not location or location != location.strip():
        msg = f"{label} must be non-empty and cannot have surrounding whitespace"
        raise ValueError(msg)
    parsed = urlsplit(location)
    if parsed.scheme.lower() == "s3":
        return normalize_s3_uri(location, strip_trailing_slash=True)
    if parsed.scheme.lower() == "file":
        try:
            path = local_media_path(location)
        except ValueError as error:
            msg = f"Unsupported local file URI for {label}: {location!r}"
            raise ValueError(msg) from error
        return str(path.expanduser().resolve())
    if parsed.scheme:
        msg = f"{label} must be a local path or s3:// URI, got {location!r}"
        raise ValueError(msg)
    return str(Path(location).expanduser().resolve())


def _default_staging_root(episodes_lance_uri: str) -> str:
    if episodes_lance_uri.lower().startswith("s3://"):
        parent = episodes_lance_uri.rsplit("/", 1)[0]
        return f"{parent.rstrip('/')}/staging/multimodal-multiview-caption"
    return str(Path(episodes_lance_uri).parent / "staging" / "multimodal-multiview-caption")


class MultiviewCaptionInputConfig(ConfigSection):
    """Canonical episodes table produced by ``multimodal-split``."""

    episodes_lance_uri: str = Field(
        min_length=1,
        description=(
            "Canonical episodes table from multimodal-split, as a local path, file:// URI, or s3:// URI. "
            "The recovery workspace defaults beside this table."
        ),
    )

    @field_validator("episodes_lance_uri")
    @classmethod
    def _normalize_episodes_uri(cls, location: str) -> str:
        return _normalize_location(location, label="input.episodes_lance_uri")


class CaptionCameraConfig(ConfigSection):
    """One ordered camera selection, its label, and optional measured clock mapping."""

    camera_key: str = Field(min_length=1, description="Exact key in the episode's camera_media descriptors.")
    label: str | None = Field(default=None, description="View label; omitted means camera_key.")
    clock_mapping: str | None = Field(default=None, min_length=1, description="Named mapping to the episode clock.")

    @field_validator("camera_key")
    @classmethod
    def _camera_key(cls, value: str) -> str:
        if value != value.strip():
            msg = "camera_key cannot have surrounding whitespace"
            raise ValueError(msg)
        return value

    @field_validator("label")
    @classmethod
    def _label(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            msg = "camera label must contain a non-whitespace character"
            raise ValueError(msg)
        return value

    @model_validator(mode="before")
    @classmethod
    def _resolve_label(cls, value: object) -> object:
        if isinstance(value, Mapping) and value.get("label") is None:
            return {**value, "label": value.get("camera_key")}
        return value


class MultiViewContextConfig(ConfigSection):
    """Separate ordered videos sampled on the same episode interval and clock."""

    variant: Literal["video_only"] = Field(default="video_only", description="Video-only context; Ego is unsupported.")
    cameras: tuple[CaptionCameraConfig, ...] = Field(
        min_length=2,
        description="Ordered, unique camera selections. Resource/context admission bounds supported request sizes.",
    )
    camera_max_delta_s: ToleranceSeconds = Field(
        default=0.05, description="Inclusive nearest frame tolerance for every selected view, in seconds."
    )

    @field_validator("cameras", mode="before")
    @classmethod
    def _cameras_tuple(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def _unique_cameras(self) -> "MultiViewContextConfig":
        keys = [camera.camera_key for camera in self.cameras]
        if len(set(keys)) != len(keys):
            msg = "context.cameras must select unique camera keys"
            raise ValueError(msg)
        return self


class DefaultPromptConfig(ConfigSection):
    """Select the chosen context definition's code-owned default prompt."""

    mode: Literal["default"]


class CustomPromptConfig(ConfigSection):
    """Select one exact caller-supplied prompt template."""

    mode: Literal["custom"]
    template: str = Field(
        description=(
            "Exact final caption instruction, preserved after YAML parsing. Curator adds the shared-time "
            "preamble and camera headers. No {ego_trajectory_context} sentinel is allowed; other braces remain literal."
        )
    )

    @field_validator("template")
    @classmethod
    def _require_non_whitespace_template(cls, value: str) -> str:
        if not value.strip():
            msg = "inference.prompt.template must contain at least one non-whitespace character"
            raise ValueError(msg)
        return value


PromptConfig = Annotated[DefaultPromptConfig | CustomPromptConfig, Field(discriminator="mode")]


class MultiviewCaptionInferenceConfig(ConfigSection):
    """Required prompt-selection provenance."""

    prompt: PromptConfig = Field(
        description=(
            "Required default or custom caption instruction. Custom templates are preserved after YAML parsing "
            "and require a result key that does not start with default."
        )
    )


class MultiviewCaptionModelConfig(ConfigSection):
    """The qualified separate-video model."""

    variant: Literal["qwen3_8_27b_fp8"] = Field(default="qwen3_8_27b_fp8", description="Pinned Qwen3.8-27B FP8 model.")


class MultiviewCaptionOutputConfig(ConfigSection):
    """Joint result namespace and durable workspace."""

    result_key: str = Field(
        default="default",
        pattern=RESULT_KEY_PATTERN,
        description="Joint caption result key; custom prompts cannot use a key starting with default.",
    )
    staging_root_uri: str = Field(
        default="", description="Defaults to staging/multimodal-multiview-caption beside the episode table."
    )

    @field_validator("staging_root_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return _normalize_location(value, label="output.staging_root_uri")


class MultiviewCaptionExecutionConfig(EnrichmentExecutionConfig):
    """Placement and batching; excluded from result identity."""

    inference_concurrency: Concurrency = Field(
        default="auto", description="Maximum vLLM replicas, or auto for late-worker autoscaling."
    )
    inference_batch_size: int = Field(default=1, ge=1, description="Episodes per inference batch.")
    max_concurrent_batches: int = Field(default=1, ge=1, description="Concurrent batch calls per vLLM replica.")
    tensor_parallel_size: int = Field(default=1, ge=1, description="GPUs per tensor-parallel group.")
    pipeline_parallel_size: int = Field(default=1, ge=1, description="Pipeline-parallel groups per replica.")
    media_concurrency: Concurrency = Field(
        default=1, description="Maximum media preparation tasks; defaults to one. Auto scheduling remains opt-in."
    )
    media_batch_size: int = Field(default=1, ge=1, description="Episodes prepared sequentially per media task.")
    media_cpus: float = Field(
        default=0.25, gt=0, allow_inf_nan=False, description="CPUs reserved per media preparation task."
    )
    media_attempts: int = Field(default=3, ge=1, description="Total attempts for transient media reads.")
    lance_read_batch_size: int = Field(
        default=256, ge=1, description="Episodes per Lance scanner batch; media tasks repartition independently."
    )


class ResolvedMultiviewCaptionConfig(RecipeConfig):
    """One joint result from ordered episode cameras."""

    schema_version: Literal[1]
    kind: Literal["multimodal-multiview-caption"]
    input: MultiviewCaptionInputConfig
    context: MultiViewContextConfig
    clock_mappings: dict[str, ClockMappingConfig] = Field(
        default_factory=dict, description="Named measured clock correspondences and chains."
    )
    model: MultiviewCaptionModelConfig = Field(default_factory=MultiviewCaptionModelConfig)
    inference: MultiviewCaptionInferenceConfig
    output: MultiviewCaptionOutputConfig = Field(default_factory=MultiviewCaptionOutputConfig)
    execution: MultiviewCaptionExecutionConfig = Field(default_factory=MultiviewCaptionExecutionConfig)

    @model_validator(mode="before")
    @classmethod
    def _derive_staging_root(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        resolved = copy.deepcopy(dict(value))
        section = resolved.get("input")
        output = resolved.get("output", {})
        if (
            isinstance(section, Mapping)
            and isinstance(section.get("episodes_lance_uri"), str)
            and isinstance(output, Mapping)
        ):
            resolved["output"] = dict(output)
            resolved["output"].setdefault(
                "staging_root_uri",
                _default_staging_root(
                    _normalize_location(section["episodes_lance_uri"], label="input.episodes_lance_uri")
                ),
            )
        return resolved

    @model_validator(mode="after")
    def _request_contract(self) -> "ResolvedMultiviewCaptionConfig":
        if not is_valid_result_key(self.output.result_key):
            msg = "Invalid joint result key"
            raise ValueError(msg)
        prompt = self.inference.prompt
        if prompt.mode == "custom":
            if self.output.result_key.startswith("default"):
                msg = "custom prompt mode requires an explicit output.result_key that does not start with default"
                raise ValueError(msg)
            if "{ego_trajectory_context}" in prompt.template:
                msg = "Multi-view prompts cannot contain the {ego_trajectory_context} sentinel"
                raise ValueError(msg)
        validate_clock_mappings(self.clock_mappings, supported_kinds={"paired_values", "chain"})
        target = None
        for camera in self.context.cameras:
            known = validate_sensor_clock_mapping(
                self.clock_mappings, camera.clock_mapping, sensor_id=camera.camera_key, target_clock=target
            )
            if target is None:
                target = known
        return self

    @property
    def effective_result_key(self) -> str:
        """The explicit joint namespace has no per-camera tag."""
        return self.output.result_key
