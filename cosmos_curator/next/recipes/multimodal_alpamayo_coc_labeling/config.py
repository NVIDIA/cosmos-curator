# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict operator configuration for indexed episode CoC labeling."""

from typing import Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.recipes.multimodal_alignment import ToleranceSeconds, seconds_to_ns
from cosmos_curator.next.recipes.multimodal_caption.config import RelativeEgoContextConfig
from cosmos_curator.next.recipes.result_keys import is_valid_result_key
from cosmos_curator.next.utils.uris import normalize_location
from cosmos_curator.sensors.clock_config import (
    ClockMappingConfig,
    validate_clock_mappings,
    validate_sensor_clock_mapping,
)


class InputConfig(ConfigSection):
    """Canonical indexed episode table."""

    episodes_lance_uri: str = Field(
        min_length=1, description="Local or S3 unaligned episodes.lance with standalone media indexes."
    )

    @field_validator("episodes_lance_uri")
    @classmethod
    def normalize_uri(cls, value: str) -> str:
        """Normalize a table URI."""
        normalized = normalize_location(value)
        if normalized.startswith("s3://") and not urlsplit(normalized).path.strip("/"):
            msg = "episodes_lance_uri requires an S3 object path, not a bucket root"
            raise ValueError(msg)
        return normalized


class ContextConfig(ConfigSection):
    """Operator declarations for the qualified camera and pose convention."""

    camera_key: str = Field(min_length=1, description="Exactly one forward-facing camera descriptor per episode.")
    camera_clock_mapping: str | None = Field(
        default=None, min_length=1, description="Named camera-index to episode clock mapping."
    )
    camera_max_delta_s: ToleranceSeconds = Field(
        default=0.017, description="Inclusive event frame tolerance in seconds."
    )
    ego: RelativeEgoContextConfig = Field(description="Qualified RFU body to local ENU trajectory source.")

    @field_validator("camera_key")
    @classmethod
    def camera_key_whitespace(cls, value: str) -> str:
        """Reject ambiguous whitespace."""
        if value != value.strip():
            msg = "camera_key cannot have surrounding whitespace"
            raise ValueError(msg)
        return value


class SelectionConfig(ConfigSection):
    """Component selection; action names are checked against the installed planner at runtime."""

    selected_actions: list[str] | None = Field(
        default=None, description="Null selects all component ego actions; [] none."
    )
    min_duration_ticks: int = Field(default=10, ge=1, description="Minimum action duration on the 10 Hz grid.")
    min_start_tick: int = Field(default=0, ge=0, description="Inclusive lower action anchor bound.")
    max_start_tick: int | None = Field(
        default=None, ge=0, description="Inclusive upper bound; null resolves to max(min_start_tick, num_ticks - 1)."
    )

    @field_validator("selected_actions")
    @classmethod
    def canonical_actions(cls, value: list[str] | None) -> list[str] | None:
        """Bind equivalent action selections identically while preserving null and empty."""
        return None if value is None else sorted(set(value))

    @model_validator(mode="after")
    def ordered_bounds(self) -> Self:
        """Reject reversed explicit selection bounds."""
        if self.max_start_tick is not None and self.max_start_tick < self.min_start_tick:
            msg = "max_start_tick must be >= min_start_tick"
            raise ValueError(msg)
        return self


class OutputConfig(ConfigSection):
    """Result namespace and recovery location."""

    staging_root_uri: str = Field(
        default="", description="Defaults to staging/multimodal-alpamayo-coc beside the table."
    )
    result_key: str = Field(default="default", description="Result namespace; changed contracts require a new key.")
    tag_camera_key: bool = Field(default=False, description="Append the camera key verbatim to result_key.")

    @field_validator("result_key")
    @classmethod
    def valid_key(cls, value: str) -> str:
        """Reject invalid result namespaces."""
        if not is_valid_result_key(value):
            msg = "invalid CoC result key"
            raise ValueError(msg)
        return value


class ModelConfig(ConfigSection):
    """Versioned, pinned model profile."""

    variant: Literal["qwen3_8_27b_fp8", "qwen3_8_27b", "cosmos3_nano"] = Field(
        default="qwen3_8_27b_fp8", description="Pinned Qwen FP8 (default), Qwen BF16, or Cosmos3-Nano BF16 profile."
    )


class LabelingConfig(ConfigSection):
    """Task and response contract, independent of event selection and model binding."""

    mode: Literal["upstream", "custom"] = Field(
        default="upstream", description="Upstream-defined CoC explanation or Curator-defined custom annotation."
    )
    system_prompt: str | None = Field(
        default=None, description="Custom mode only: replace the system instructions, retaining the four-field schema."
    )

    @model_validator(mode="after")
    def validate_system_prompt(self) -> Self:
        """Allow nonblank inline instructions only for custom labeling."""
        if self.system_prompt is not None:
            if self.mode != "custom":
                msg = "system_prompt requires labeling.mode=custom"
                raise ValueError(msg)
            if not self.system_prompt.strip():
                msg = "system_prompt must be nonblank"
                raise ValueError(msg)
        return self


class ExecutionConfig(EnrichmentExecutionConfig):
    """Tunable limits fail the attempt without silently truncating events."""

    max_fragments: int | None = Field(
        default=1,
        ge=1,
        description=(
            "Maximum fragments in a new publication selection; defaults to one to bound replay. "
            "Null selects all pending fragments. Saved selections resume unchanged."
        ),
    )
    inference_concurrency: Concurrency = Field(default="auto", description="Maximum shared vLLM replicas.")
    inference_batch_size: int = Field(default=1, ge=1, description="Event requests per inference batch.")
    max_concurrent_batches: int = Field(default=1, ge=1, description="In-flight batches per replica.")
    max_events_per_episode: int = Field(default=64, ge=1, description="Preparation guard; raise on resume if exceeded.")
    max_event_video_bytes: int = Field(
        default=16 * 1024**2, ge=1, description="Encoded bytes per event; exceeding this aborts the attempt."
    )
    max_media_bytes: int = Field(default=2 * 1024**3, ge=1, description="Maximum consumed artifact bytes.")
    max_decoded_bytes: int = Field(
        default=1024**3, ge=1, description="Maximum retained capped RGB frame bytes per episode."
    )
    # Reserve the larger phase, plus native decoder/encoder, copies and allocator headroom:
    # decode: ~1.12 GiB warm process + 2 GiB source + 1 GiB retained frames = ~4.12 GiB;
    # count/encode: ~1.12 + 1 GiB frames + 64 * 16 MiB * 4/3 base64 + ~0.3 GiB vision = ~3.75 GiB.
    # Raise this together with the byte/event limits; Ray reservations guide placement, not heap limits.
    preparation_memory_bytes: int = Field(
        default=5 * 1024**3, ge=1, description="Ray preparation heap reservation; raise with byte/event limits."
    )
    regroup_memory_bytes: int = Field(default=3 * 1024**3, ge=1, description="Ray assembly task heap reservation.")
    tensor_parallel_size: int = Field(default=1, ge=1, description="Tensor parallel degree per replica.")
    pipeline_parallel_size: int = Field(default=1, ge=1, description="Pipeline parallel degree per replica.")
    media_attempts: int = Field(default=3, ge=1, description="Bounded transport read attempts.")


class ResolvedConfig(RecipeConfig):
    """Public v1 recipe configuration, independent of optional runtime imports."""

    schema_version: Literal[1]
    kind: Literal["multimodal-alpamayo-coc"]
    input: InputConfig
    context: ContextConfig
    clock_mappings: dict[str, ClockMappingConfig] = Field(
        default_factory=dict, description="Named measured clock correspondences and chains."
    )
    selection: SelectionConfig = Field(default_factory=SelectionConfig, description="Component event selection.")
    output: OutputConfig = Field(default_factory=OutputConfig, description="Output and staging namespace.")
    model: ModelConfig = Field(default_factory=ModelConfig, description="Pinned model profile.")
    labeling: LabelingConfig = Field(
        default_factory=LabelingConfig, description="Labeling task and accepted annotation."
    )
    execution: ExecutionConfig = Field(
        default_factory=ExecutionConfig,
        description="Execution tuning excluded from result identity.",
    )

    @model_validator(mode="after")
    def resolve_output(self) -> Self:
        """Resolve and validate the effective key and staging location."""
        validate_clock_mappings(self.clock_mappings, supported_kinds={"paired_values", "chain"})
        camera_clock = validate_sensor_clock_mapping(
            self.clock_mappings, self.context.camera_clock_mapping, sensor_id=self.context.camera_key
        )
        validate_sensor_clock_mapping(
            self.clock_mappings,
            self.context.ego.clock_mapping,
            sensor_clock=self.context.ego.clock,
            target_clock=camera_clock,
            sensor_id=self.context.ego.sensor_key,
        )
        if self.labeling.system_prompt is not None and self.output.result_key.startswith("default"):
            msg = "system_prompt requires an output.result_key that does not start with 'default'"
            raise ValueError(msg)
        if not is_valid_result_key(self.effective_result_key):
            msg = "invalid effective CoC result key"
            raise ValueError(msg)
        uri = self.output.staging_root_uri
        if not uri:
            parent = self.input.episodes_lance_uri.rsplit("/", 1)[0]
            uri = parent + "/staging/multimodal-alpamayo-coc"
        normalized = normalize_location(uri)
        object.__setattr__(self, "output", self.output.model_copy(update={"staging_root_uri": normalized}))
        return self

    @property
    def effective_result_key(self) -> str:
        """Compute the validated result namespace."""
        suffix = "_" + self.context.camera_key if self.output.tag_camera_key else ""
        return self.output.result_key + suffix

    def runtime_dict(self) -> dict[str, Any]:
        """Derive worker configuration from one resolved operator model."""
        from cosmos_curator.models.registry import resolve_registered_model  # noqa: PLC0415

        from .model_profiles import resolve_model_profile  # noqa: PLC0415

        model = resolve_registered_model(self.model.variant)

        return {
            "inputs": {
                "camera_key": self.context.camera_key,
                "ego_sensor_key": self.context.ego.sensor_key,
                "clock_policy": "indexed_measurement_time_v1",
                "clock_mappings": {name: spec.model_dump(mode="json") for name, spec in self.clock_mappings.items()},
                "camera_clock_mapping": self.context.camera_clock_mapping,
                "max_pose_delta_ns": seconds_to_ns(self.context.ego.max_delta_s),
                "max_frame_delta_ns": seconds_to_ns(self.context.camera_max_delta_s),
                "selection": self.selection.model_dump(),
                "media_execution": {
                    key: getattr(self.execution, key)
                    for key in ("storage_profile", "media_attempts", "max_media_bytes", "max_decoded_bytes")
                },
                "ego_config": {
                    "topic": self.context.ego.topic,
                    "schema_name": self.context.ego.expected_schema_name,
                    "clock": self.context.ego.clock,
                    "clock_mapping": self.context.ego.clock_mapping,
                    "frame": self.context.ego.frame,
                    "protobuf_mapping": self.context.ego.resolved_mapping(),
                    "body_forward_xyz": [0.0, 1.0, 0.0],
                },
            },
            "result_key": self.effective_result_key,
            "labeling_mode": self.labeling.mode,
            "model": {"key": model.key, "id": model.model_id, "revision": model.revision, "precision": model.precision},
            "model_profile": resolve_model_profile(model.key),
            "execution": self.execution.model_dump(),
        }
