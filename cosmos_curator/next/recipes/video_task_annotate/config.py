# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define video task annotation settings and resolve where and how to run."""

from collections.abc import Mapping
from itertools import combinations
from typing import Literal, Self

from pydantic import Field, model_validator

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.core.types import Location
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.inference.video_sampling import VideoSamplingConfig
from cosmos_curator.next.recipes.video_task_annotate.questions import DEFAULT_DEFECT_QUESTIONS, DefectQuestionSet
from cosmos_curator.next.utils.uris import join_location, normalize_location


class VideoTaskAnnotateGenerationConfig(ConfigSection):
    """Control generation behavior recorded in the annotation contract digest."""

    temperature: float = Field(default=0.1, ge=0.0, le=2.0, allow_inf_nan=False, description="Sampling temperature.")
    top_p: float = Field(
        default=0.001, gt=0.0, le=1.0, allow_inf_nan=False, description="Nucleus-sampling probability mass."
    )
    repetition_penalty: float = Field(
        default=1.05,
        gt=0.0,
        allow_inf_nan=False,
        description="Penalty for tokens seen in the prompt or generated text.",
    )
    # vLLM also accepts -1 as no limit, but only 0 is admitted so one setting has one digest.
    top_k: int = Field(default=0, ge=0, description="Number of top tokens to consider; 0 disables the limit.")
    min_p: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Minimum probability relative to the most likely token; 0 disables the filter.",
    )
    presence_penalty: float = Field(
        default=0.0,
        ge=-2.0,
        le=2.0,
        allow_inf_nan=False,
        description="Penalty for tokens already present in generated text; 0 is neutral.",
    )
    max_output_tokens: int = Field(default=512, ge=1, description="Generated-token cap for one whole-clip response.")
    max_model_len: int = Field(
        default=32_768,
        ge=2,
        description="Engine context length for video, prompt, and generation tokens; must exceed max_output_tokens.",
    )

    @model_validator(mode="after")
    def _require_output_headroom(self) -> Self:
        """Require the context window to exceed the generation token cap."""
        if self.max_output_tokens >= self.max_model_len:
            msg = "generation.max_output_tokens must be smaller than generation.max_model_len"
            raise ValueError(msg)
        return self

    def sampling_params(self) -> dict[str, float | int]:
        """Return the per-request vLLM sampling settings."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "max_tokens": self.max_output_tokens,
        }


class VideoTaskAnnotateModelConfig(ConfigSection):
    """Select the pinned annotation model from the global model registry."""

    variant: Literal["qwen3_vl_32b"] = Field(default="qwen3_vl_32b", description="Pinned model registry key.")


class VideoTaskAnnotateVideoConfig(VideoSamplingConfig):
    """Set the annotation recipe's video defaults; a section overrides only the fields it names."""

    # Match the Qwen3-VL checkpoint and processor defaults and the qwen-vl-utils per-frame cap.
    # Pass them explicitly: an upstream default can change after an upgrade without changing the digest.
    # Each Field restates the shared bounds: redeclaring a pydantic field replaces its whole Field.
    fps: float | None = Field(
        default=2.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Target frames per second. Null it with min_frames and max_frames to delegate temporal "
        "sampling to the selected backend.",
    )
    min_frames: int | None = Field(
        default=4,
        ge=1,
        description="Sampling floor in frames. Null it with fps and max_frames to delegate temporal sampling.",
    )
    max_frames: int | None = Field(
        default=768,
        ge=1,
        description="Sampling ceiling in frames. Null it with fps and min_frames to delegate temporal sampling.",
    )
    min_pixels: int | None = Field(
        default=4096,
        gt=0,
        description="Processor-native pixel floor. Null it with max_pixels to delegate pixel bounds to the backend.",
    )
    max_pixels: int | None = Field(
        default=25_165_824,
        gt=0,
        description="Processor-native pixel ceiling. Null it with min_pixels to delegate pixel bounds to the backend.",
    )
    max_video_tokens: int | None = Field(
        default=768, gt=0, description=VideoSamplingConfig.model_fields["max_video_tokens"].description
    )


class InputConfig(ConfigSection):
    """Locate the transcoded clips and their table."""

    media_root: Location = Field(
        description="Video-transcode root containing the clips/ directory (local path, file:// URI, or s3:// URI)."
    )
    # A factory publishes no schema default; default="" would publish a value that validation refuses.
    clips_lance_uri: Location = Field(
        default_factory=str,
        description="Full location of the existing clip table; defaults to <media_root>/lance when omitted. "
        "Must not overlap <media_root>/clips or the staging root.",
    )


class OutputConfig(ConfigSection):
    """Locate durable results before publishing their columns."""

    # A factory publishes no schema default; default="" would publish a value that validation refuses.
    staging_root_uri: Location = Field(
        default_factory=str,
        description="Durable staging root accessible to workers and replacement drivers; defaults to "
        "<media_root>/staging/video-task-annotate. Must not overlap the clip table or <media_root>/clips.",
    )


class VideoTaskAnnotateExecutionConfig(EnrichmentExecutionConfig):
    """Tune execution without changing result identity."""

    inference_concurrency: Concurrency = Field(
        default="auto", description="Maximum vLLM replicas, or auto to grow with available GPUs and pending work."
    )
    inference_batch_size: int = Field(default=4, ge=1, description="Clip rows per Ray Data inference batch.")
    source_frame_pixels: int = Field(
        default=1920 * 1080,
        gt=0,
        description=(
            "Source frame area (width x height) assumed by the CPU preparation and forwarding memory reservations. "
            "A clip with more pixels per frame can exceed the reservation and exhaust a worker's host memory. "
            "Must be positive."
        ),
    )
    max_concurrent_batches: int = Field(
        default=8,
        ge=1,
        description="Maximum concurrent Ray actor calls per vLLM replica, at least 1. "
        "One call can process several inference batches. "
        "Lower it to reduce host memory held by the engine stage.",
    )
    tensor_parallel_size: int = Field(
        default=2,
        ge=1,
        description="GPUs sharing the model within a vLLM replica. The 32B BF16 weights and KV cache for one "
        "max_model_len sequence do not fit in the engine's memory budget on one 80 GB GPU at the default context "
        "length.",
    )
    media_concurrency: Concurrency = Field(
        default="auto",
        description="Maximum concurrent clip download actors across the job. Auto follows live curator_io slots.",
    )
    media_attempts: int = Field(default=3, ge=1, description="Attempts per clip download for transient storage faults.")
    rows_per_media_task: int = Field(
        default=16,
        ge=1,
        description=(
            "Clips each download task fetches in turn, at least 1; the last task may hold fewer. A retry repeats "
            "all of a task's clips, and Ray Data fails the run when nothing progresses for its no-progress "
            "timeout, so keep the slowest task well inside it."
        ),
    )


class ResolvedVideoTaskAnnotateConfig(RecipeConfig):
    """Resolve the model, video policy, defect questions, generation, and run sections at one YAML level."""

    schema_version: Literal[1] = Field(description="Annotation run config version.")
    kind: Literal["video-task-annotate"] = Field(description="Recipe discriminator.")
    input: InputConfig = Field(description="Input locations; excluded from the result digest.")
    # A factory, not an instance: the instance's placeholder staging_root_uri would publish a schema default that
    # validation refuses.
    output: OutputConfig = Field(
        default_factory=OutputConfig, description="Staging location; excluded from the result digest."
    )
    model: VideoTaskAnnotateModelConfig = Field(
        default=VideoTaskAnnotateModelConfig(), description="Pinned annotation model."
    )
    video: VideoTaskAnnotateVideoConfig = Field(
        default=VideoTaskAnnotateVideoConfig(),
        description="Video sampling and pixel overrides. A section overrides only the fields it names.",
    )
    questions: DefectQuestionSet = Field(default=DEFAULT_DEFECT_QUESTIONS)
    generation: VideoTaskAnnotateGenerationConfig = Field(
        default=VideoTaskAnnotateGenerationConfig(), description="Result-defining generation settings."
    )
    execution: VideoTaskAnnotateExecutionConfig = Field(
        default=VideoTaskAnnotateExecutionConfig(), description="Execution tuning; excluded from the result digest."
    )

    @model_validator(mode="before")
    @classmethod
    def _derive_locations(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        raw_input = value.get("input")
        if isinstance(raw_input, InputConfig):
            raw_input = raw_input.model_dump(exclude_unset=True)
        if not isinstance(raw_input, Mapping) or not isinstance(media_root := raw_input.get("media_root"), str):
            return value
        try:
            root = normalize_location(media_root)
        except ValueError:
            # Let Location report the bad root at input.media_root without generating invalid defaults.
            return value

        resolved = dict(value)
        raw_output = value.get("output", {})
        if isinstance(raw_output, OutputConfig):
            raw_output = raw_output.model_dump(exclude_unset=True)
        for section, raw_section, field, suffix in (
            ("input", raw_input, "clips_lance_uri", "lance"),
            ("output", raw_output, "staging_root_uri", "staging/video-task-annotate"),
        ):
            if isinstance(raw_section, Mapping):
                section_config = dict(raw_section)
                section_config.setdefault(field, join_location(root, suffix))
                resolved[section] = section_config
        return resolved

    @model_validator(mode="after")
    def _separate(self) -> Self:
        locations = (
            ("input.clips_lance_uri", self.input.clips_lance_uri),
            ("output.staging_root_uri", self.output.staging_root_uri),
            # Normalized like the Location fields, so a symlinked clips directory is compared at its target.
            ("<media_root>/clips", normalize_location(join_location(self.input.media_root, "clips"))),
        )
        # Compare the normalized text at directory boundaries so sibling prefixes such as clips and clips2 do not
        # count as overlap. Normalization resolves local symlinks; an alias it cannot reveal, such as a bind mount
        # or a different letter case on a case-insensitive filesystem, is not caught.
        for (left_name, left), (right_name, right) in combinations(locations, 2):
            left_dir, right_dir = left.rstrip("/") + "/", right.rstrip("/") + "/"
            if left_dir.startswith(right_dir) or right_dir.startswith(left_dir):
                msg = f"{left_name} ({left!r}) and {right_name} ({right!r}) must be separate directories"
                raise ValueError(msg)
        return self
