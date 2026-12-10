# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration and deterministic resolution for ``video-caption``."""

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal, Self
from urllib.parse import unquote, urlsplit

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.utils.uris import normalize_location

SchemaVersion = Literal[1]
VideoCaptionKind = Literal["video-caption"]
ModelVariant = Literal["qwen3_8_27b_fp8", "qwen3_8_27b"]
_GB300_FP8_EXECUTION_PRESET: Final[dict[str, object]] = {
    "max_concurrent_batches": 4,
    "max_num_batched_tokens": 16_384,
    "gpu_memory_utilization": 0.90,
}


def _normalize_location(location: str, *, label: str) -> str:
    """Normalize one local-or-S3 directory without changing an S3 object key."""
    if not location or location != location.strip():
        msg = f"{label} must be non-empty and cannot have surrounding whitespace"
        raise ValueError(msg)
    parsed = urlsplit(location)
    if parsed.scheme.lower() == "s3":
        return normalize_location(location)
    if parsed.scheme.lower() == "file":
        if parsed.netloc.lower() not in {"", "localhost"} or not parsed.path:
            msg = f"Unsupported local file URI for {label}: {location!r}"
            raise ValueError(msg)
        return str(Path(unquote(parsed.path)).expanduser().resolve())
    if parsed.scheme:
        msg = f"{label} must be a local path or s3:// URI, got {location!r}"
        raise ValueError(msg)
    return str(Path(location).expanduser().resolve())


def _join_location(root: str, *parts: str) -> str:
    if root.lower().startswith("s3://"):
        return "/".join((root.rstrip("/"), *parts))
    return str(Path(root).joinpath(*parts))


class VideoCaptionInputConfig(ConfigSection):
    """The canonical clip table produced by ``video-transcode``."""

    media_root: str = Field(
        min_length=1,
        examples=["s3://example-bucket/curated/video-transcode"],
        description=(
            "Video-transcode media root. input.clips_lance_uri defaults to <media_root>/lance and "
            "output.staging_root_uri to <media_root>/staging/video-caption; set either to override it."
        ),
    )
    clips_lance_uri: str = Field(default="", description="Defaults to <media_root>/lance.")

    @field_validator("media_root")
    @classmethod
    def _normalize_media_root(cls, location: str) -> str:
        return _normalize_location(location, label="input.media_root")

    @field_validator("clips_lance_uri")
    @classmethod
    def _normalize_lance_uri(cls, location: str) -> str:
        return _normalize_location(location, label="input.clips_lance_uri")


class VideoCaptionModelConfig(ConfigSection):
    """Pinned model choice; arbitrary model IDs and weights paths are forbidden."""

    variant: ModelVariant = Field(
        default="qwen3_8_27b_fp8",
        description=(
            "Pinned Qwen3.8-27B checkpoint: qwen3_8_27b_fp8 (FP8) or qwen3_8_27b (BF16). Each variant fills its own "
            "caption_<variant>_v1 fields."
        ),
    )


class VideoCaptionOutputConfig(ConfigSection):
    """Durable recovery workspace, derived from the media root by default."""

    staging_root_uri: str = Field(default="", description="Defaults to <media_root>/staging/video-caption.")

    @field_validator("staging_root_uri")
    @classmethod
    def _normalize_staging_uri(cls, location: str) -> str:
        return _normalize_location(location, label="output.staging_root_uri")


class VideoCaptionExecutionConfig(EnrichmentExecutionConfig):
    """Execution-only tuning excluded from caption identity, except a set ``max_model_len``."""

    preset: Literal["gb300_fp8"] | None = Field(
        default=None,
        exclude=True,
        description=(
            "Optional execution defaults measured for qwen3_8_27b_fp8 on GB300 "
            "(max_concurrent_batches=4, max_num_batched_tokens=16384, gpu_memory_utilization=0.90). "
            "Explicit execution fields win, and at least one preset field must be left unset; "
            "render writes the effective values instead of the preset name."
        ),
    )
    inference_concurrency: Concurrency = Field(
        default="auto",
        description=(
            "Maximum vLLM replicas, or auto. The pool starts with the replicas the GPUs free at startup can hold, "
            "grows as GPUs join, and never exceeds one replica per inference batch of selected clips."
        ),
    )
    inference_batch_size: int = Field(
        default=32,
        ge=1,
        description="Clip rows per Ray Data vLLM batch; 32 matches the benchmarked legacy captioning baseline.",
    )
    max_concurrent_batches: int = Field(
        default=8,
        ge=1,
        description="Concurrent Ray batch calls per vLLM replica; 8 gives Ray's default in-flight queue depth of 16.",
    )
    tensor_parallel_size: int = Field(default=1, ge=1, description="Tensor-parallel degree of each vLLM replica.")
    pipeline_parallel_size: int = Field(
        default=1,
        ge=1,
        description=(
            "Pipeline-parallel degree of each vLLM replica. Each replica uses tensor_parallel_size times "
            "pipeline_parallel_size GPUs."
        ),
    )
    max_num_batched_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Token budget per vLLM scheduler step. Raising it can speed up prefill for long video prompts "
            "at the cost of GPU memory. Null uses vLLM's default; this does not cap request length."
        ),
    )
    gpu_memory_utilization: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
        description=(
            "Fraction of GPU memory available to each vLLM replica. Lower it to leave headroom for "
            "peak multimodal activations beyond the startup profile. Null uses vLLM's default."
        ),
    )
    max_model_len: int | None = Field(
        default=None,
        ge=2,
        description=(
            "Longest request, prompt plus generated tokens, the vLLM engine accepts. Null preserves vLLM's own "
            "default, the model's maximum (262,144 tokens for Qwen3.8). vLLM refuses to start unless one request "
            "of this length fits in the KV cache, so lowering it lets the model load on GPUs with less memory "
            "left after the weights. A clip whose prompt exceeds it fails the run, and a caption cut short because "
            "prompt plus output reached it is still recorded as success, so a set limit is part of the caption "
            "contract: results written under different limits do not share a digest."
        ),
    )
    media_concurrency: Concurrency = Field(
        default="auto",
        description=(
            "Maximum concurrent media-fetch tasks, or auto to let Ray scale within each node's curator_io capacity."
        ),
    )
    media_batch_size: int = Field(default=4, ge=1, description="Clip rows per media-fetch call.")
    media_cpus: float = Field(
        default=0.25, gt=0.0, allow_inf_nan=False, description="CPUs reserved by each media-fetch task."
    )
    media_attempts: int = Field(default=3, ge=1, description="Attempts per clip read for transient storage faults.")
    lance_read_batch_size: int = Field(
        default=256,
        ge=1,
        description="Clip rows per Lance scanner batch and per media-fetch task.",
    )

    @model_validator(mode="before")
    @classmethod
    def _expand_preset(cls, value: object) -> object:
        if isinstance(value, Mapping) and value.get("preset") == "gb300_fp8":
            if _GB300_FP8_EXECUTION_PRESET.keys() <= value.keys():
                msg = (
                    "execution.preset gb300_fp8 has no effect when all of its fields are already set "
                    "(such as in a saved render)"
                )
                raise ValueError(msg)
            return {**_GB300_FP8_EXECUTION_PRESET, **value}
        return value


class ResolvedVideoCaptionConfig(RecipeConfig):
    """Canonical v1 execution config for Curator Next ``video-caption``."""

    schema_version: SchemaVersion
    kind: VideoCaptionKind
    input: VideoCaptionInputConfig
    model: VideoCaptionModelConfig = Field(
        description=(
            "Pinned caption model. Weights must already exist under /config/models on every inference worker; the "
            "runtime does not download them."
        )
    )
    output: VideoCaptionOutputConfig = Field(default_factory=VideoCaptionOutputConfig)
    execution: VideoCaptionExecutionConfig = Field(default_factory=VideoCaptionExecutionConfig)

    @model_validator(mode="after")
    def _check_preset_variant(self) -> Self:
        if self.execution.preset == "gb300_fp8":
            if self.model.variant != "qwen3_8_27b_fp8":
                msg = "execution.preset gb300_fp8 requires model.variant qwen3_8_27b_fp8"
                raise ValueError(msg)
            return self.model_copy(update={"execution": self.execution.model_copy(update={"preset": None})})
        return self

    @model_validator(mode="before")
    @classmethod
    def _derive_locations(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        resolved = copy.deepcopy(dict(value))
        raw_input = resolved.get("input")
        if not isinstance(raw_input, Mapping):
            return resolved
        input_config = dict(raw_input)
        media_root = input_config.get("media_root")
        if not isinstance(media_root, str):
            return resolved
        input_config.setdefault("clips_lance_uri", _join_location(media_root, "lance"))
        resolved["input"] = input_config
        raw_output = resolved.get("output", {})
        if not isinstance(raw_output, Mapping):
            return resolved
        output_config = dict(raw_output)
        output_config.setdefault("staging_root_uri", _join_location(media_root, "staging", "video-caption"))
        resolved["output"] = output_config
        return resolved
