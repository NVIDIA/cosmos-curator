# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration and deterministic resolution for Curator Next ``caption-judge``."""

import math
from typing import Any, Final, Literal, Self

from pydantic import ConfigDict, Field, JsonValue, ValidationInfo, field_validator, model_validator

from cosmos_curator.next.append.config import AppendExecutionConfig
from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.core.types import Location
from cosmos_curator.next.utils.uris import join_location

SchemaVersion = Literal[1]
CaptionJudgeKind = Literal["caption-judge"]
PresentationOrder = Literal["deterministic_swap", "baseline_first"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh"]

DEFAULT_MAX_OUTPUT_TOKENS: Final = 8_192
DEFAULT_REASONING_EFFORT: Final[ReasoningEffort] = "medium"
DEFAULT_PRESENTATION_ORDER: Final[PresentationOrder] = "deterministic_swap"
DEFAULT_MEDIA_MAX_BYTES: Final = 100 * 1024 * 1024

DEFAULT_JUDGE_PROMPT: Final = (
    "You are judging two captions for the attached video clip.\n"
    "Choose the better caption for the visible media, prioritizing factual accuracy, "
    "completeness of key visual actions/objects, and absence of hallucinations. "
    "Use tie when both captions are equivalently accurate and complete.\n"
    "Set confidence to a probability-style number from 0.0 (low) to 1.0 (high).\n"
    "Return only one JSON object with this exact shape:\n"
    '{"winner":"a|b|tie","confidence":0.9,"reason":"short explanation","a_errors":[],"b_errors":[]}'
)


def _validate_non_blank_column(value: str, *, label: str) -> str:
    if not value or value != value.strip():
        msg = f"{label} must be non-empty without surrounding whitespace"
        raise ValueError(msg)
    return value


class CaptionSideConfig(ConfigSection):
    """One side (baseline or candidate) of a pairwise clip caption comparison."""

    clips_lance_uri: Location = Field(
        min_length=1,
        examples=["s3://example-bucket/curated/video-transcode/lance"],
        description="Lance clip table URI (local path, file:// URI, or s3:// URI) containing clip_id and captions.",
    )
    caption_field: str = Field(
        min_length=1,
        examples=["caption_qwen3_8_27b_fp8_v1"],
        description="String or large_string column containing the caption text to compare.",
    )
    metadata_field: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional companion caption metadata struct column carrying status, model_id, and terminal error details. "
            "When null, discovery automatically reads <caption_field>_metadata if that column exists in the table."
        ),
    )

    @field_validator("caption_field")
    @classmethod
    def _validate_caption_field(cls, value: str) -> str:
        return _validate_non_blank_column(value, label="caption_field")

    @field_validator("metadata_field")
    @classmethod
    def _validate_metadata_field(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_non_blank_column(value, label="metadata_field")


class CandidateCaptionSideConfig(CaptionSideConfig):
    """The candidate can inherit its table from the baseline."""

    clips_lance_uri: Location = Field(
        default_factory=str, min_length=1, description="Candidate Lance clip table. Omit to use the baseline table."
    )


class CaptionJudgeInputConfig(ConfigSection):
    """Baseline and candidate clip caption inputs, either on one table or matched by ``clip_id`` across two tables."""

    baseline: CaptionSideConfig = Field(
        description="Baseline clip table and caption column.",
    )
    candidate: CandidateCaptionSideConfig = Field(
        description=(
            "Candidate clip table and caption column. Omit candidate.clips_lance_uri to compare two caption columns "
            "on the same baseline clip table."
        ),
    )

    @field_validator("candidate")
    @classmethod
    def _inherit_baseline_table(
        cls, value: CandidateCaptionSideConfig, info: ValidationInfo
    ) -> CandidateCaptionSideConfig:
        baseline = info.data.get("baseline")
        if not value.clips_lance_uri and isinstance(baseline, CaptionSideConfig):
            return value.model_copy(update={"clips_lance_uri": baseline.clips_lance_uri})
        return value

    @model_validator(mode="after")
    def _reject_identical_comparison(self) -> Self:
        if (
            self.baseline.clips_lance_uri == self.candidate.clips_lance_uri
            and self.baseline.caption_field == self.candidate.caption_field
        ):
            msg = (
                "input.baseline and input.candidate must compare either different caption_field columns "
                "or different clips_lance_uri tables"
            )
            raise ValueError(msg)
        return self


class JudgeSamplingConfig(ConfigSection):
    """OpenAI-compatible generation parameters included in the judge result contract."""

    model_config = ConfigDict(allow_inf_nan=False)

    max_tokens: int = Field(
        default=DEFAULT_MAX_OUTPUT_TOKENS,
        ge=1,
        description="Maximum output tokens (including thinking tokens) requested per judged clip.",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Optional sampling temperature; null omits it so the endpoint uses the model's default.",
    )
    top_p: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Optional nucleus sampling probability mass; null omits it.",
    )
    seed: int | None = Field(
        default=None,
        description="Optional best-effort sampling seed forwarded to the endpoint; null omits it.",
    )
    reasoning_effort: ReasoningEffort | None = Field(
        default=DEFAULT_REASONING_EFFORT,
        description=(
            "OpenAI-compatible reasoning_effort value (defaults to 'medium'); set to null to omit it from the request."
        ),
    )
    extra_body: dict[str, JsonValue] = Field(
        default_factory=dict,
        description=(
            "Optional JSON-serializable top-level request fields merged into the chat-completions body. "
            "Must not duplicate standard request fields (model, messages, stream, n, max_tokens, temperature, "
            "top_p, seed, reasoning_effort) or credentials (api_key, base_url). Enters the contract digest."
        ),
    )

    @field_validator("extra_body")
    @classmethod
    def _validate_extra_body(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        sampling_fields = cls.model_fields.keys() - {"extra_body"}
        reserved = sampling_fields | {"model", "messages", "stream", "n", "api_key", "base_url"}
        conflicts = sorted(reserved & value.keys())
        if conflicts:
            msg = f"judge.sampling.extra_body must not set reserved request field(s): {conflicts}"
            raise ValueError(msg)
        return value


class JudgeModelConfig(ConfigSection):
    """Result-defining pairwise judge model, prompt, presentation order, and sampling settings."""

    model: str = Field(
        min_length=1,
        examples=["example/judge-vlm"],
        description=(
            "Explicit judge model identifier sent in the OpenAI-compatible chat-completions request body. "
            "'auto' is forbidden so the result contract is deterministic."
        ),
    )
    prompt: str = Field(
        default=DEFAULT_JUDGE_PROMPT,
        description=(
            "Instruction prompt prepended before neutral Caption A / Caption B blocks; enters the contract digest."
        ),
    )
    presentation_order: PresentationOrder = Field(
        default=DEFAULT_PRESENTATION_ORDER,
        description=(
            "How baseline and candidate map to neutral Caption A / Caption B labels. 'deterministic_swap' (default) "
            "hashes clip_id to assign baseline to A or B evenly and neutralize position bias; 'baseline_first' "
            "always assigns baseline to Caption A and candidate to Caption B."
        ),
    )
    sampling: JudgeSamplingConfig = Field(
        default_factory=JudgeSamplingConfig,
        description="Generation parameters sent to the judge endpoint; every set value enters the contract digest.",
    )

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        if value != value.strip():
            msg = "judge.model cannot have surrounding whitespace"
            raise ValueError(msg)
        if value.lower() == "auto":
            msg = "judge.model must name an explicit model; 'auto' is forbidden so the result contract is deterministic"
            raise ValueError(msg)
        return value

    @field_validator("prompt")
    @classmethod
    def _validate_prompt(cls, value: str) -> str:
        if not value.strip():
            msg = "judge.prompt must contain at least one non-whitespace character"
            raise ValueError(msg)
        return value

    def normalized_sampling(self) -> dict[str, Any]:
        """Return the exact result-defining generation parameters sent to the endpoint."""
        sampling = self.sampling.model_dump(exclude_none=True)
        if not sampling["extra_body"]:
            del sampling["extra_body"]
        return sampling


class CaptionJudgeOutputConfig(ConfigSection):
    """Canonical judgment Lance dataset and separate recovery workspace under a common output root."""

    output_root: Location = Field(
        min_length=1,
        examples=["s3://example-bucket/curated/caption-judge"],
        description=(
            "Output root. judgments_lance_uri defaults to <output_root>/lance and staging_root_uri to "
            "<output_root>/staging/caption-judge; set either to override it."
        ),
    )
    judgments_lance_uri: Location = Field(
        default_factory=lambda data: join_location(data["output_root"], "lance"),
        validate_default=True,
        description="Defaults to <output_root>/lance.",
    )
    staging_root_uri: Location = Field(
        default_factory=lambda data: join_location(data["output_root"], "staging/caption-judge"),
        validate_default=True,
        description="Defaults to <output_root>/staging/caption-judge.",
    )

    @model_validator(mode="after")
    def _separate_locations(self) -> Self:
        judgments = self.judgments_lance_uri.rstrip("/")
        staging = self.staging_root_uri.rstrip("/")
        if judgments == staging or judgments.startswith(staging + "/") or staging.startswith(judgments + "/"):
            msg = "output.judgments_lance_uri and output.staging_root_uri must be separate directories"
            raise ValueError(msg)
        return self


class CaptionJudgeExecutionConfig(AppendExecutionConfig):
    """CPU-only media-fetch and hosted-judge execution tuning, excluded from result identity."""

    rows_per_checkpoint: int = Field(
        default=250,
        ge=1,
        description=(
            "Staged judgment rows per checkpoint file. Defaults lower than GPU recipes so slow hosted judge "
            "calls commit progress frequently and limit re-judging on interruption."
        ),
    )
    endpoint_profile: str = Field(
        default="default",
        min_length=1,
        description=(
            "Named endpoint profile under endpoints.<profile> in runtime cosmos-curator config "
            "(~/.config/cosmos_curator/config.yaml, /cosmos_curator/config/cosmos_curator.yaml, or "
            "COSMOS_CURATOR_CONFIG_FILE). Supplies base_url and optional api_key outside rendered configs "
            "and durable metadata."
        ),
    )
    media_concurrency: Concurrency = Field(
        default="auto",
        description="Maximum concurrent clip media-fetch actors, or auto to follow live curator_io slots.",
    )
    media_attempts: int = Field(
        default=3,
        ge=1,
        description="Total read attempts per clip for transient storage errors.",
    )
    media_max_bytes: int = Field(
        default=DEFAULT_MEDIA_MAX_BYTES,
        ge=1,
        description=(
            "Maximum clip MP4 byte size read for inline judging (defaults to 100 MiB). Exceeding it raises "
            "MediaSizeLimitError so the limit can be raised on resume."
        ),
    )
    judge_concurrency: Concurrency = Field(
        default=8,
        description=(
            "Maximum CPU judge actors (0 GPUs), or auto to scale with available cluster CPUs. Never exceeds one "
            "actor per judge_batch_size block of selected items. Total in-flight HTTP requests can reach "
            "judge_concurrency * max_concurrent_requests."
        ),
    )
    judge_batch_size: int = Field(
        default=16,
        ge=1,
        description="Work-item rows handed to one judge actor batch call.",
    )
    max_concurrent_requests: int = Field(
        default=8,
        ge=1,
        description="Maximum concurrent in-flight HTTP requests per judge actor.",
    )
    judge_cpus: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description="CPUs reserved by each judge worker actor (0 GPUs).",
    )
    request_timeout_s: float = Field(
        default=180.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Total per-attempt HTTP timeout in seconds.",
    )
    connect_timeout_s: float = Field(
        default=15.0,
        gt=0.0,
        allow_inf_nan=False,
        description="TCP/TLS connect timeout in seconds; must not exceed request_timeout_s.",
    )
    max_request_attempts: int = Field(
        default=5,
        ge=1,
        description=(
            "Maximum attempts per clip for transient endpoint faults (HTTP 408/429/5xx, timeouts, network errors). "
            "Exhausting retries fails the phase so checkpoint resume can retry remaining clips."
        ),
    )
    retry_initial_backoff_s: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Initial exponential backoff delay in seconds between transient judge retries.",
    )
    retry_max_backoff_s: float = Field(
        default=30.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Maximum backoff delay in seconds between transient judge retries (also caps Retry-After).",
    )

    no_progress_timeout_s: float | None = Field(
        default=None,
        ge=1.0,
        allow_inf_nan=False,
        description=(
            "Ray Data stall timeout in seconds. By default allow a full judge batch including retries and "
            "backoff, with a minimum of 30 minutes."
        ),
    )

    @property
    def ray_no_progress_timeout_s(self) -> float:
        """Allow the slowest batch to finish before Ray declares a stall."""
        if self.no_progress_timeout_s is not None:
            return self.no_progress_timeout_s
        waves = math.ceil(self.judge_batch_size / self.max_concurrent_requests)
        # aiohttp can round each deadline up to the next second. Leave a minute for processing overhead.
        per_clip = self.max_request_attempts * (self.request_timeout_s + 1)
        per_clip += (self.max_request_attempts - 1) * self.retry_max_backoff_s
        return max(1800.0, waves * per_clip + 60)

    @field_validator("endpoint_profile")
    @classmethod
    def _validate_endpoint_profile(cls, value: str) -> str:
        if value != value.strip():
            msg = "execution.endpoint_profile cannot have surrounding whitespace"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_timing_bounds(self) -> Self:
        if self.connect_timeout_s > self.request_timeout_s:
            msg = "execution.connect_timeout_s must not exceed execution.request_timeout_s"
            raise ValueError(msg)
        if self.retry_max_backoff_s < self.retry_initial_backoff_s:
            msg = "execution.retry_max_backoff_s must be at least execution.retry_initial_backoff_s"
            raise ValueError(msg)
        return self


class ResolvedCaptionJudgeConfig(RecipeConfig):
    """Canonical v1 execution config for Curator Next ``caption-judge``."""

    # Avoid echoing misplaced credentials if validation rejects a user config.
    model_config = ConfigDict(hide_input_in_errors=True)

    schema_version: SchemaVersion
    kind: CaptionJudgeKind
    input: CaptionJudgeInputConfig
    judge: JudgeModelConfig
    output: CaptionJudgeOutputConfig
    execution: CaptionJudgeExecutionConfig = Field(default_factory=CaptionJudgeExecutionConfig)

    @model_validator(mode="after")
    def _reject_input_output_overlap(self) -> Self:
        input_uris = {
            self.input.baseline.clips_lance_uri.rstrip("/"),
            self.input.candidate.clips_lance_uri.rstrip("/"),
        }
        for label, out_uri in (
            ("output.judgments_lance_uri", self.output.judgments_lance_uri.rstrip("/")),
            ("output.staging_root_uri", self.output.staging_root_uri.rstrip("/")),
        ):
            for in_uri in input_uris:
                if out_uri == in_uri or out_uri.startswith(in_uri + "/") or in_uri.startswith(out_uri + "/"):
                    msg = f"{label} must be separate from input clip tables ({in_uri})"
                    raise ValueError(msg)
        return self
