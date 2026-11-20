# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration for the ``multimodal-caption`` recipe."""

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Final, Literal
from urllib.parse import unquote, urlsplit

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.recipes.result_keys import RESULT_KEY_PATTERN, is_valid_result_key
from cosmos_curator.next.utils.uris import normalize_s3_uri

SchemaVersion = Literal[1]
MultimodalCaptionKind = Literal["multimodal-caption"]
ContextVariant = Literal[
    "video_only",
    "ego_trajectory_summary",
    "ego_trajectory_absolute_poses",
    "ego_trajectory_absolute_poses_with_relative_motion",
]
ModelVariant = Literal["qwen3_8_27b_fp8", "qwen3_8_27b", "cosmos3_nano", "cosmos3_super"]
PromptMode = Literal["default", "custom"]
# Defined here rather than in contracts so that config validation, which runs in the host CLI, can check prompts.
EGO_PROMPT_SENTINEL: Final = "{ego_trajectory_context}"


def _normalize_location(location: str, *, label: str) -> str:
    if not location or location != location.strip():
        msg = f"{label} must be non-empty and cannot have surrounding whitespace"
        raise ValueError(msg)
    parsed = urlsplit(location)
    if parsed.scheme.lower() == "s3":
        return normalize_s3_uri(location, strip_trailing_slash=True)
    if parsed.scheme.lower() == "file":
        if parsed.netloc.lower() not in {"", "localhost"} or not parsed.path:
            msg = f"Unsupported local file URI for {label}: {location!r}"
            raise ValueError(msg)
        return str(Path(unquote(parsed.path)).expanduser().resolve())
    if parsed.scheme:
        msg = f"{label} must be a local path or s3:// URI, got {location!r}"
        raise ValueError(msg)
    return str(Path(location).expanduser().resolve())


def _default_staging_root(episodes_lance_uri: str) -> str:
    if episodes_lance_uri.lower().startswith("s3://"):
        parent = episodes_lance_uri.rsplit("/", 1)[0]
        return f"{parent.rstrip('/')}/staging/multimodal-caption"
    return str(Path(episodes_lance_uri).parent / "staging" / "multimodal-caption")


class MultimodalCaptionInputConfig(ConfigSection):
    """Canonical episodes table produced by ``multimodal-split``."""

    episodes_lance_uri: str = Field(
        min_length=1,
        description=(
            "Canonical episodes table written by multimodal-split, as a local path, file:// URI, or s3:// URI. "
            "output.staging_root_uri defaults to staging/multimodal-caption beside it; set it to stage elsewhere."
        ),
    )

    @field_validator("episodes_lance_uri")
    @classmethod
    def _normalize_episodes_uri(cls, location: str) -> str:
        return _normalize_location(location, label="input.episodes_lance_uri")


class EgoContextConfig(ConfigSection):
    """Runtime source selection for the fixed EgoTrajectory context contract."""

    sensor_key: str = Field(
        min_length=1,
        description=(
            "Sensor key matching exactly one egotrajectory entry in every episode's sensor_media; its MCAP "
            "supplies the poses."
        ),
    )
    topic: str = Field(min_length=1, description="MCAP topic carrying the foxglove.PoseInFrame messages.")
    frame: str = Field(
        min_length=1,
        description=(
            "Label for the poses' coordinate frame, serialized into the context. The recipe does not check it "
            "against the messages or infer axes from it."
        ),
    )

    @field_validator("sensor_key", "topic", "frame")
    @classmethod
    def _forbid_surrounding_whitespace(cls, value: str) -> str:
        if value != value.strip():
            msg = "Ego context values cannot have surrounding whitespace"
            raise ValueError(msg)
        return value


class _CaptionContextBase(ConfigSection):
    """Fields shared by every explicit context selection."""

    camera_key: str = Field(
        min_length=1,
        description=(
            "Camera to caption, matching exactly one camera_media entry in every episode. Required; there is no "
            "default camera."
        ),
    )

    @field_validator("camera_key")
    @classmethod
    def _validate_camera_key(cls, value: str) -> str:
        if value != value.strip():
            msg = "context.camera_key cannot have surrounding whitespace"
            raise ValueError(msg)
        return value


class VideoOnlyContextConfig(_CaptionContextBase):
    """Context-free captioning over one selected camera."""

    variant: Literal["video_only"]


class EgoCaptionContextConfig(_CaptionContextBase):
    """Captioning over one camera plus the configured EgoTrajectory source."""

    variant: Literal["ego_trajectory_summary", "ego_trajectory_absolute_poses"]
    ego: EgoContextConfig


class RelativeEgoContextConfig(EgoContextConfig):
    """Operator assertion of the qualified body-to-local-ENU source convention."""

    pose_convention: Literal["rfu_body_local_enu_v1"] = Field(
        description=(
            "Declares that source quaternions rotate body axes (+X right, +Y forward, +Z up) into local ENU. "
            "Declare it only for sources whose producer provenance establishes that convention; the recipe does "
            "not verify it."
        )
    )


class AbsolutePosesWithRelativeMotionCaptionContextConfig(_CaptionContextBase):
    """Absolute poses and motion relative to the initial horizontal heading."""

    variant: Literal["ego_trajectory_absolute_poses_with_relative_motion"]
    ego: RelativeEgoContextConfig


MultimodalCaptionContextConfig = Annotated[
    VideoOnlyContextConfig | EgoCaptionContextConfig | AbsolutePosesWithRelativeMotionCaptionContextConfig,
    Field(discriminator="variant"),
]


class DefaultPromptConfig(ConfigSection):
    """Select the chosen context definition's code-owned default prompt."""

    mode: Literal["default"]


class CustomPromptConfig(ConfigSection):
    """Select one exact caller-supplied prompt template."""

    mode: Literal["custom"]
    template: str = Field(
        description=(
            "Exact prompt, preserved byte for byte after YAML parsing. Ego variants require exactly one literal "
            "{ego_trajectory_context} sentinel, replaced with the canonical context JSON; video_only allows none."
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


class MultimodalCaptionInferenceConfig(ConfigSection):
    """Required prompt-selection provenance."""

    prompt: PromptConfig = Field(
        description=(
            "Prompt selection; every run sets mode explicitly. mode: default uses the context variant's built-in "
            "prompt. mode: custom takes an exact template and requires an explicit output.result_key that does "
            "not start with default. Custom templates are preserved exactly, so YAML folding, indentation, and "
            "chomping affect result identity; video_only templates must contain no literal "
            "{ego_trajectory_context} sentinel, and Ego templates exactly one."
        )
    )


class MultimodalCaptionModelConfig(ConfigSection):
    """Pinned caption model choice."""

    variant: ModelVariant = Field(
        default="qwen3_8_27b_fp8",
        description="Caption model: qwen3_8_27b_fp8, qwen3_8_27b, cosmos3_nano, or cosmos3_super.",
    )


class MultimodalCaptionOutputConfig(ConfigSection):
    """Human-readable result identity and durable recovery workspace."""

    result_key: str = Field(
        default="default",
        pattern=RESULT_KEY_PATTERN,
        description=(
            "Base result key, part of the caption field names. Custom prompts require an explicit key that does "
            "not start with 'default'."
        ),
    )
    tag_camera_key: bool = Field(
        default=False,
        description=(
            "Append '_' and the exact camera_key to the base key. The effective key must match "
            "^[a-z][a-z0-9_]{0,47}$, including its 48-character limit; cameras are never renamed. For other "
            "camera alphabets or longer names, turn tagging off and supply an explicit valid result_key."
        ),
    )
    staging_root_uri: str = Field(
        default="",
        description="Recovery workspace. Defaults to staging/multimodal-caption beside input.episodes_lance_uri.",
    )

    @field_validator("staging_root_uri")
    @classmethod
    def _normalize_staging_uri(cls, location: str) -> str:
        return _normalize_location(location, label="output.staging_root_uri")


class MultimodalCaptionExecutionConfig(ConfigSection):
    """Execution-only tuning excluded from caption identity."""

    storage_profile: str = Field(
        default="default",
        min_length=1,
        description="Credential profile for the episodes table, the staging root, and the camera and Ego media.",
    )
    inference_concurrency: Concurrency = Field(
        default="auto",
        description=(
            "Maximum vLLM replicas, or auto. The pool starts with the replicas the GPUs free at startup can hold, "
            "grows as GPUs join, and never exceeds one replica per inference batch of selected episodes."
        ),
    )
    inference_batch_size: int = Field(default=32, ge=1, description="Episodes per vLLM batch.")
    max_concurrent_batches: int = Field(default=8, ge=1, description="Concurrent batch calls per vLLM replica.")
    tensor_parallel_size: int = Field(
        default=1,
        ge=1,
        description=(
            "Tensor-parallel degree per vLLM replica. Each replica reserves tensor_parallel_size times "
            "pipeline_parallel_size GPUs."
        ),
    )
    pipeline_parallel_size: int = Field(default=1, ge=1, description="Pipeline-parallel degree per vLLM replica.")
    media_concurrency: Concurrency = Field(
        default="auto",
        description=(
            "A positive limit on concurrent media-fetch tasks, or auto to let Ray scale them within each node's "
            "curator_io capacity."
        ),
    )
    media_batch_size: int = Field(default=4, ge=1, description="Episodes per media-fetch call.")
    media_cpus: float = Field(
        default=0.25, gt=0.0, allow_inf_nan=False, description="CPUs reserved by each media-fetch task."
    )
    media_attempts: int = Field(
        default=3, ge=1, description="Attempts per camera MP4 or Ego MCAP read for transient storage faults."
    )
    lance_read_batch_size: int = Field(
        default=256, ge=1, description="Episodes per Lance scanner batch and per media-fetch task."
    )
    parquet_rows_per_file: int = Field(
        default=4_096, ge=1, description="Staged results per Parquet file in the recovery workspace."
    )
    commit_attempts: int = Field(
        default=5, ge=1, description="Attempts for registering the caption fields and for publication."
    )
    progress: bool = Field(default=False, description="Show Ray Data progress bars.")


class ResolvedMultimodalCaptionConfig(RecipeConfig):
    """Canonical v1 ``multimodal-caption`` configuration."""

    schema_version: SchemaVersion
    kind: MultimodalCaptionKind
    input: MultimodalCaptionInputConfig
    context: MultimodalCaptionContextConfig = Field(
        description=(
            "Camera to caption and the context sent with its video. variant video_only captions the video alone; "
            "ego_trajectory_summary, ego_trajectory_absolute_poses, and "
            "ego_trajectory_absolute_poses_with_relative_motion add EgoTrajectory context from an ego section "
            "(sensor_key, topic, frame), and the last also requires ego.pose_convention: rfu_body_local_enu_v1. "
            "Ego variants require episodes with timestamp_source sensor and a duration of at most 10 seconds. "
            "Each variant writes its own result fields; see docs/curator/design/multimodal-av-captioning.md for "
            "each context's payload."
        )
    )
    model: MultimodalCaptionModelConfig = Field(
        default_factory=MultimodalCaptionModelConfig,
        description="Weights must already exist under /config/models on every inference worker.",
    )
    inference: MultimodalCaptionInferenceConfig
    output: MultimodalCaptionOutputConfig = Field(default_factory=MultimodalCaptionOutputConfig)
    execution: MultimodalCaptionExecutionConfig = Field(
        default_factory=MultimodalCaptionExecutionConfig,
        description="Execution tuning, excluded from caption identity.",
    )

    @model_validator(mode="before")
    @classmethod
    def _derive_staging_root(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        resolved = copy.deepcopy(dict(value))
        raw_input = resolved.get("input")
        if not isinstance(raw_input, Mapping):
            return resolved
        episodes_uri = raw_input.get("episodes_lance_uri")
        if not isinstance(episodes_uri, str):
            return resolved
        normalized_uri = _normalize_location(episodes_uri, label="input.episodes_lance_uri")
        raw_output = resolved.get("output", {})
        if not isinstance(raw_output, Mapping):
            return resolved
        output = dict(raw_output)
        output.setdefault("staging_root_uri", _default_staging_root(normalized_uri))
        resolved["output"] = output
        return resolved

    @model_validator(mode="after")
    def _validate_prompt_result_namespace(self) -> "ResolvedMultimodalCaptionConfig":
        if self.inference.prompt.mode == "custom" and self.output.result_key.startswith("default"):
            msg = "custom prompt mode requires an explicit output.result_key that does not start with 'default'"
            raise ValueError(msg)
        if not is_valid_result_key(self.effective_result_key):
            msg = (
                f"Invalid effective result key {self.effective_result_key!r}: must match {RESULT_KEY_PATTERN} "
                "and be at most 48 characters. Turn tag_camera_key off and set an explicit valid result_key."
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _validate_custom_prompt_sentinels(self) -> "ResolvedMultimodalCaptionConfig":
        prompt = self.inference.prompt
        if isinstance(prompt, CustomPromptConfig):
            expected = 0 if isinstance(self.context, VideoOnlyContextConfig) else 1
            found = prompt.template.count(EGO_PROMPT_SENTINEL)
            if found != expected:
                msg = (
                    f"inference.prompt.template must contain exactly {expected} literal {EGO_PROMPT_SENTINEL} "
                    f"sentinel(s) for context variant {self.context.variant}, found {found}"
                )
                raise ValueError(msg)
        return self

    @property
    def effective_result_key(self) -> str:
        """Resolve the field namespace without changing reloadable base-key provenance."""
        base = self.output.result_key
        return f"{base}_{self.context.camera_key}" if self.output.tag_camera_key else base
