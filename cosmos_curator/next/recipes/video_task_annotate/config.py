# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define only the settings that affect video task annotation results."""

from typing import Literal, Self

from pydantic import Field, model_validator

from cosmos_curator.next.core.config import ConfigSection
from cosmos_curator.next.inference.video_sampling import VideoSamplingConfig
from cosmos_curator.next.recipes.video_task_annotate.questions import DEFAULT_DEFECT_QUESTIONS, DefectQuestionSet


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


class VideoTaskAnnotateConfig(ConfigSection):
    """Compose the model, video policy, defect questions, and generation settings."""

    model: VideoTaskAnnotateModelConfig = Field(
        default=VideoTaskAnnotateModelConfig(), description="Pinned annotation model."
    )
    video: VideoTaskAnnotateVideoConfig = Field(
        default=VideoTaskAnnotateVideoConfig(),
        description="Video sampling and pixel overrides. A section overrides only the fields it names.",
    )
    questions: DefectQuestionSet = Field(default=DEFAULT_DEFECT_QUESTIONS)
    generation: VideoTaskAnnotateGenerationConfig = Field(
        default_factory=VideoTaskAnnotateGenerationConfig, description="Result-defining generation settings."
    )
