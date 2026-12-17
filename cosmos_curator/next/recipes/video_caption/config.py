# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration and deterministic resolution for ``video-caption``."""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal, Self
from urllib.parse import unquote, urlsplit

from pydantic import (
    ConfigDict,
    Field,
    GetJsonSchemaHandler,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.utils.uris import normalize_location

SchemaVersion = Literal[1]
VideoCaptionKind = Literal["video-caption"]
VideoCaptionBackend = Literal["vllm", "endpoint"]
ModelVariant = Literal["qwen3_8_27b_fp8", "qwen3_8_27b"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high"]

DEFAULT_PROMPT: Final = "Elaborate on the visual and narrative elements of the video in detail."
MAX_OUTPUT_TOKENS: Final = 2_048
ENDPOINT_DEFAULT_MAX_OUTPUT_TOKENS: Final = 8_192
ENDPOINT_DEFAULT_REASONING_EFFORT: Final[ReasoningEffort] = "none"

_GB300_FP8_EXECUTION_PRESET: Final[dict[str, object]] = {
    "max_concurrent_batches": 4,
    "max_num_batched_tokens": 16_384,
    "gpu_memory_utilization": 0.90,
}


def endpoint_model_slug(model_name: str) -> str:
    """Derive a deterministic Lance column slug from an endpoint model name after stripping '/' prefixes."""
    tail = model_name.rsplit("/", maxsplit=1)[-1].lower()
    slug = re.sub(r"[^a-z0-9]+", "_", tail).strip("_")
    if not slug:
        msg = (
            f"model.name {model_name!r} has no alphanumeric characters after stripping '/' prefixes "
            "to derive an output column name"
        )
        raise ValueError(msg)
    return slug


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
    """Pinned local vLLM model choice; arbitrary model IDs and weights paths are forbidden."""

    name: ModelVariant = Field(
        default="qwen3_8_27b_fp8",
        description=(
            "Pinned Qwen3.8-27B checkpoint: qwen3_8_27b_fp8 (FP8) or qwen3_8_27b (BF16). Each model fills its own "
            "caption_<name>_v1 fields."
        ),
    )


class EndpointSamplingConfig(ConfigSection):
    """OpenAI-compatible generation parameters included in the endpoint caption contract."""

    model_config = ConfigDict(allow_inf_nan=False)

    max_tokens: int = Field(
        default=ENDPOINT_DEFAULT_MAX_OUTPUT_TOKENS,
        ge=1,
        description="Maximum generated tokens requested per clip (sent as max_tokens; defaults to 8192).",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Optional sampling temperature; null omits it so the endpoint uses its default.",
    )
    top_p: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Optional nucleus sampling probability mass; null omits it.",
    )
    presence_penalty: float | None = Field(
        default=None,
        ge=-2.0,
        le=2.0,
        description="Optional presence penalty; null omits it.",
    )
    seed: int | None = Field(
        default=None,
        description="Optional best-effort sampling seed forwarded to the endpoint; null omits it.",
    )
    reasoning_effort: ReasoningEffort | None = Field(
        default=ENDPOINT_DEFAULT_REASONING_EFFORT,
        description=(
            "OpenAI-compatible reasoning_effort value (defaults to 'none' to disable thinking on reasoning VLMs); "
            "set to null to omit it from the request."
        ),
    )
    extra_body: dict[str, JsonValue] = Field(
        default_factory=dict,
        description=(
            "Optional JSON-serializable top-level request fields merged into the chat-completions body "
            "(for example {'chat_template_kwargs': {'enable_thinking': False}} for NIM or vLLM servers). "
            "Must not duplicate standard request fields (model, messages, stream, n, max_tokens, temperature, "
            "top_p, presence_penalty, seed, reasoning_effort). Set api_key and base_url only in the runtime "
            "endpoint profile. All extra_body fields enter the result contract digest."
        ),
    )

    @field_validator("extra_body")
    @classmethod
    def _validate_extra_body(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        sampling_fields = cls.model_fields.keys() - {"extra_body"}
        reserved = sampling_fields | {"model", "messages", "stream", "n", "api_key", "base_url"}
        conflicts = sorted(reserved & value.keys())
        if conflicts:
            msg = f"model.sampling.extra_body must not set reserved request field(s): {conflicts}"
            raise ValueError(msg)
        return value


class EndpointCaptionModelConfig(ConfigSection):
    """Remote OpenAI-compatible multimodal chat-completions model contract."""

    name: str = Field(
        min_length=1,
        description=(
            "Explicit model name sent in the chat-completions request body. 'auto' is forbidden so the result "
            "contract and recovery digest stay deterministic without querying a live server. Writes "
            "caption_endpoint_<slug>_v1 and caption_endpoint_<slug>_v1_metadata, where <slug> is the lowercased "
            "snake_case model name after stripping '/' prefixes."
        ),
    )
    prompt: str = Field(
        default=DEFAULT_PROMPT,
        description="Exact user prompt text sent alongside each clip's video_url; included in the contract digest.",
    )
    sampling: EndpointSamplingConfig = Field(
        default_factory=EndpointSamplingConfig,
        description="Generation parameters sent to the endpoint; every set value enters the contract digest.",
    )

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if value != value.strip():
            msg = "model.name cannot have surrounding whitespace"
            raise ValueError(msg)
        if value.lower() == "auto":
            msg = "model.name must name an explicit model; 'auto' is forbidden so the result contract is deterministic"
            raise ValueError(msg)
        endpoint_model_slug(value)
        return value

    @field_validator("prompt")
    @classmethod
    def _validate_prompt(cls, value: str) -> str:
        if not value.strip():
            msg = "model.prompt must contain at least one non-whitespace character"
            raise ValueError(msg)
        return value


VideoCaptionModelSelection = VideoCaptionModelConfig | EndpointCaptionModelConfig


class VideoCaptionOutputConfig(ConfigSection):
    """Durable recovery workspace, derived from the media root by default."""

    staging_root_uri: str = Field(default="", description="Defaults to <media_root>/staging/video-caption.")

    @field_validator("staging_root_uri")
    @classmethod
    def _normalize_staging_uri(cls, location: str) -> str:
        return _normalize_location(location, label="output.staging_root_uri")


class _VideoCaptionMediaExecutionConfig(EnrichmentExecutionConfig):
    """Media-fetch and Lance scanner settings shared by vLLM and endpoint caption runs."""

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


class VideoCaptionExecutionConfig(_VideoCaptionMediaExecutionConfig):
    """Local vLLM execution tuning excluded from caption identity, except a set ``max_model_len``."""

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


class EndpointVideoCaptionExecutionConfig(_VideoCaptionMediaExecutionConfig):
    """CPU-only remote-endpoint execution tuning, excluded from caption identity and durable metadata."""

    endpoint_profile: str = Field(
        default="default",
        min_length=1,
        description=(
            "Named endpoint profile under endpoints.<profile> in runtime cosmos-curator config "
            "(~/.config/cosmos_curator/config.yaml, /cosmos_curator/config/cosmos_curator.yaml, or "
            "COSMOS_CURATOR_CONFIG_FILE). The profile supplies base_url and optional api_key "
            "so neither endpoint topology nor credentials enter rendered configs or result digests."
        ),
    )
    inference_concurrency: Concurrency = Field(
        default=4,
        description=(
            "Maximum CPU endpoint-client actors (0 GPUs), or auto to scale with available cluster CPUs. "
            "Never exceeds one actor per inference batch of selected clips. Total in-flight HTTP requests can "
            "reach inference_concurrency * max_concurrent_requests, so defaults cap the pool at 4 actors."
        ),
    )
    inference_batch_size: int = Field(
        default=16,
        ge=1,
        description="Clip rows handed to one endpoint worker batch call.",
    )
    max_concurrent_requests: int = Field(
        default=8,
        ge=1,
        description="Maximum concurrent in-flight HTTP requests per endpoint worker actor.",
    )
    inference_cpus: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description="CPUs reserved by each endpoint worker actor (0 GPUs).",
    )
    request_timeout_s: float = Field(
        default=120.0,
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
            "Maximum attempts per clip for transient endpoint failures (HTTP 408/429/5xx, timeouts, network errors). "
            "Exhausting retries fails the phase so checkpoint resume can retry remaining clips."
        ),
    )
    retry_initial_backoff_s: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Initial exponential backoff delay in seconds between transient endpoint retries.",
    )
    retry_max_backoff_s: float = Field(
        default=30.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Maximum backoff delay in seconds between transient endpoint retries (also caps Retry-After).",
    )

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


VideoCaptionExecutionSelection = VideoCaptionExecutionConfig | EndpointVideoCaptionExecutionConfig


class ResolvedVideoCaptionConfig(RecipeConfig):
    """Canonical v1 execution config for Curator Next ``video-caption``."""

    # The CLI prints validation errors, which could otherwise echo misplaced endpoint credentials.
    model_config = ConfigDict(hide_input_in_errors=True)

    schema_version: SchemaVersion
    kind: VideoCaptionKind
    backend: VideoCaptionBackend = Field(
        default="vllm",
        description=(
            "Caption execution backend. 'vllm' (default) runs in-process vLLM on GPU workers using pinned weights "
            "pre-staged under /config/models and writes caption_<name>_v1 columns. 'endpoint' runs on CPU workers "
            "(0 GPUs) against an OpenAI-compatible multimodal /chat/completions server configured under "
            "endpoints.<profile> in ~/.config/cosmos_curator/config.yaml and writes caption_endpoint_<slug>_v1 columns."
        ),
    )
    input: VideoCaptionInputConfig
    model: VideoCaptionModelSelection = Field(
        description=(
            "Caption model contract for the selected backend. For backend: vllm, select a pinned checkpoint via "
            "model.name. For backend: endpoint, supply an explicit remote model.name, optional prompt, and sampling."
        )
    )
    output: VideoCaptionOutputConfig = Field(default_factory=VideoCaptionOutputConfig)
    execution: VideoCaptionExecutionSelection = Field(
        default_factory=dict,
        validate_default=True,
        description=(
            "Execution tuning for the selected backend, excluded from caption identity (except vLLM max_model_len)."
        ),
    )

    @field_validator("model", mode="before")
    @classmethod
    def _select_model(cls, value: object, info: ValidationInfo) -> VideoCaptionModelSelection:
        if info.data.get("backend") == "endpoint":
            return EndpointCaptionModelConfig.model_validate(value)
        return VideoCaptionModelConfig.model_validate(value)

    @field_validator("execution", mode="before")
    @classmethod
    def _select_execution(cls, value: object, info: ValidationInfo) -> VideoCaptionExecutionSelection:
        # Settings shared by both backends (including an empty mapping) need the selected backend's defaults.
        if info.data.get("backend") == "endpoint":
            return EndpointVideoCaptionExecutionConfig.model_validate(value)
        return VideoCaptionExecutionConfig.model_validate(value)

    @model_validator(mode="after")
    def _check_preset(self) -> Self:
        if isinstance(self.execution, VideoCaptionExecutionConfig) and self.execution.preset == "gb300_fp8":
            if self.model.name != "qwen3_8_27b_fp8":
                msg = "execution.preset gb300_fp8 requires model.name qwen3_8_27b_fp8"
                raise ValueError(msg)
            return self.model_copy(update={"execution": self.execution.model_copy(update={"preset": None})})
        return self

    @model_validator(mode="before")
    @classmethod
    def _derive_locations(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        resolved = dict(value)
        _apply_default_locations(resolved)
        return resolved

    @classmethod
    def __get_pydantic_json_schema__(
        cls,
        core_schema: CoreSchema,
        handler: GetJsonSchemaHandler,
    ) -> JsonSchemaValue:
        """Bind ``model`` and ``execution`` subschemas to ``backend`` in the published JSON Schema."""
        json_schema = super().__get_pydantic_json_schema__(core_schema, handler)
        resolved = handler.resolve_ref_schema(json_schema)
        resolved["if"] = {
            "properties": {"backend": {"const": "endpoint"}},
            "required": ["backend"],
        }
        resolved["then"] = {
            "properties": {
                "model": _union_branch_ref(handler, resolved, "model", EndpointCaptionModelConfig),
                "execution": _union_branch_ref(handler, resolved, "execution", EndpointVideoCaptionExecutionConfig),
            },
        }
        resolved["else"] = {
            "properties": {
                "model": _union_branch_ref(handler, resolved, "model", VideoCaptionModelConfig),
                "execution": _union_branch_ref(handler, resolved, "execution", VideoCaptionExecutionConfig),
            },
        }
        return json_schema


def _union_branch_ref(
    handler: GetJsonSchemaHandler,
    resolved_schema: JsonSchemaValue,
    field_name: str,
    model_cls: type[ConfigSection],
) -> JsonSchemaValue:
    for option in resolved_schema["properties"][field_name]["anyOf"]:
        if handler.resolve_ref_schema(option).get("title") == model_cls.__name__:
            return dict(option)
    msg = f"Expected {model_cls.__name__} branch in {field_name} schema"
    raise ValueError(msg)


def _apply_default_locations(resolved: dict[str, Any]) -> None:
    raw_input = resolved.get("input")
    if not isinstance(raw_input, Mapping):
        return
    media_root = raw_input.get("media_root")
    if not isinstance(media_root, str):
        return
    input_config = dict(raw_input)
    input_config.setdefault("clips_lance_uri", _join_location(media_root, "lance"))
    resolved["input"] = input_config
    raw_output = resolved.get("output", {})
    if isinstance(raw_output, Mapping):
        output_config = dict(raw_output)
        output_config.setdefault("staging_root_uri", _join_location(media_root, "staging", "video-caption"))
        resolved["output"] = output_config
