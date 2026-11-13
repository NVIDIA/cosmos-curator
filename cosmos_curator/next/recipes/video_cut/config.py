# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-light config for fixed-stride and TransNetV2 source video cutting."""

import copy
import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cosmos_curator.models.registry import resolve_registered_model
from cosmos_curator.next.append.config import AppendExecutionConfig
from cosmos_curator.next.core.config import apply_dotted_overrides
from cosmos_curator.next.media.spans import seconds_to_nanoseconds
from cosmos_curator.next.utils.local_uri import uri_scheme
from cosmos_curator.next.utils.uris import normalize_location, normalize_s3_uri


class _Config(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class InputConfig(_Config):
    """Exactly one explicit immutable source set or recursive S3/local root."""

    uris: tuple[str, ...] | None = Field(
        default=None, min_length=1, description="Explicit MP4 sources: S3 URIs, local paths, or file:// URIs."
    )
    root_uri: str | None = Field(
        default=None,
        min_length=1,
        description="S3 prefix or local directory (path or file:// URI) searched recursively for MP4 files.",
    )

    @field_validator("uris", mode="before")
    @classmethod
    def _tuple(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @field_validator("uris")
    @classmethod
    def _sources(cls, values: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if values is None:
            return None
        normalized = {
            normalize_s3_uri(value) if uri_scheme(value) == "s3" else normalize_location(value) for value in values
        }
        if any(not value.lower().endswith(".mp4") for value in normalized):
            msg = "video-cut inputs must be MP4 sources (S3 URIs, local paths, or file:// URIs)"
            raise ValueError(msg)
        return tuple(sorted(normalized))

    @field_validator("root_uri")
    @classmethod
    def _root(cls, value: str | None) -> str | None:
        return None if value is None else normalize_location(value)

    @model_validator(mode="after")
    def _exactly_one_input(self) -> Self:
        if (self.uris is None) == (self.root_uri is None):
            msg = "input must set exactly one of 'uris' or 'root_uri'"
            raise ValueError(msg)
        return self


class FixedStrideConfig(_Config):
    """Result-defining cutting settings; timestamps use integer nanoseconds."""

    method: Literal["fixed-stride"] = "fixed-stride"
    duration_s: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    stride_s: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    min_duration_s: float = Field(default=2.0, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _intervals(self) -> Self:
        values = [seconds_to_nanoseconds(value) for value in (self.duration_s, self.stride_s, self.min_duration_s)]
        if min(values) < 1 or self.min_duration_s > self.duration_s:
            msg = "Cutting intervals must be at least 1 ns and min_duration_s must not exceed duration_s"
            raise ValueError(msg)
        return self

    @property
    def cutting_contract(self) -> dict[str, object]:
        """Describe output semantics independently of execution and destinations."""
        return {
            # Video-cut owns this version. Bump when implementation changes alter
            # source plans for identical inputs and settings, including changes to
            # shared rounding, interval boundaries, tail retention, or duration
            # interpretation. Execution tuning and behavior-preserving refactors
            # do not require a bump.
            "behavior_version": 1,
            "method": self.method,
            "stream_index": 0,
            "duration_ns": seconds_to_nanoseconds(self.duration_s),
            "stride_ns": seconds_to_nanoseconds(self.stride_s),
            "min_duration_ns": seconds_to_nanoseconds(self.min_duration_s),
        }


@lru_cache(maxsize=1)
def transnetv2_model_contract() -> dict[str, str]:
    """Resolve the single supported checkpoint without importing model/runtime code."""
    model = resolve_registered_model("transnetv2")
    return {
        "model_id": model.model_id,
        "revision": model.revision,
        "precision": model.precision,
    }


class TransNetV2Config(_Config):
    """Detect scenes, omit transition frames, and tile long scenes into spans."""

    method: Literal["transnetv2"] = "transnetv2"
    decoder: Literal["pyav", "nvdec"] = Field(
        default="pyav",
        description="Preprocessing backend. PyAV uses CPU decoding; opt into NVDEC for GPU decoding and resizing.",
    )
    threshold: float = Field(default=0.4, ge=0, le=1, allow_inf_nan=False)
    min_duration_s: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    max_duration_s: float = Field(default=60.0, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _intervals(self) -> Self:
        if seconds_to_nanoseconds(self.min_duration_s) < 1 or self.min_duration_s > self.max_duration_s:
            msg = "TransNetV2 durations must be at least 1 ns and min_duration_s must not exceed max_duration_s"
            raise ValueError(msg)
        return self

    @property
    def cutting_contract(self) -> dict[str, object]:
        """Bind scene semantics, preprocessing, and immutable weights to the output."""
        return {
            "behavior_version": 1,
            "method": self.method,
            "stream_index": 0,
            "model": transnetv2_model_contract(),
            "threshold": self.threshold,
            "min_duration_ns": seconds_to_nanoseconds(self.min_duration_s),
            "max_duration_ns": seconds_to_nanoseconds(self.max_duration_s),
            "decode": (
                "pyav-rgb24-48x27-presentation-timestamps-v1"
                if self.decoder == "pyav"
                else "nvdec-rgb24-cvcuda-linear-antialias-48x27-presentation-timestamps-v1"
            ),
            "window_frames": 100,
            "window_stride": 50,
            "scene_policy": "exclude-transitions-tile-long-drop-short-v1",
        }


type SplitConfig = Annotated[FixedStrideConfig | TransNetV2Config, Field(discriminator="method")]


class TransNetV2ExecutionConfig(_Config):
    """Source-local decode and inference tuning; weights use the registered runtime directory."""

    cpus: int = Field(default=3, ge=1, description="CPU reservation and decoder thread count per PyAV decode task.")
    memory_gib: float = Field(
        default=2.0,
        gt=0,
        allow_inf_nan=False,
        description="Host memory reservation for decoding; added to inference_memory_gib in NVDEC actors.",
    )
    gpus: float = Field(default=0.25, gt=0, le=1, allow_inf_nan=False)
    inference_cpus: float = Field(default=1.0, gt=0, allow_inf_nan=False, description="CPU reservation per GPU actor.")
    inference_memory_gib: float = Field(
        default=2.0, gt=0, allow_inf_nan=False, description="Host memory reservation per GPU actor."
    )
    window_batch_size: int = Field(default=1, ge=1, description="Number of 100-frame windows per model call.")


class OutputConfig(_Config):
    """Canonical table and temporary recovery workspace beneath a common root."""

    media_root: str = Field(min_length=1)
    spans_lance_uri: str = Field(default="", min_length=1, description="Defaults to <media_root>/lance.")
    staging_root_uri: str = Field(default="", min_length=1, description="Defaults to <media_root>/staging/video-cut.")

    @model_validator(mode="before")
    @classmethod
    def _derive_locations(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        resolved = dict(value)
        media_root = resolved.get("media_root")
        if isinstance(media_root, str):
            root = media_root.rstrip("/")
            resolved.setdefault("spans_lance_uri", f"{root}/lance")
            resolved.setdefault("staging_root_uri", f"{root}/staging/video-cut")
        return resolved

    @field_validator("media_root", "spans_lance_uri", "staging_root_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        if value != value.strip():
            msg = "Output locations cannot contain surrounding whitespace"
            raise ValueError(msg)
        return normalize_s3_uri(value).rstrip("/") if "://" in value else str(Path(value).expanduser().resolve())

    @model_validator(mode="after")
    def _separate(self) -> Self:
        a, b = self.spans_lance_uri, self.staging_root_uri
        if a == b or a.startswith(b + "/") or b.startswith(a + "/"):
            msg = "Lance and staging locations must be separate directories"
            raise ValueError(msg)
        return self


class FixedStrideExecutionConfig(_Config):
    """CPU reservation for fixed-stride probing, local fallback, and planning."""

    probe_cpus: float = Field(
        default=0.25,
        gt=0,
        allow_inf_nan=False,
        description="CPUs per source task, including remote probing, any local download/probe, and planning.",
    )


class ExecutionConfig(AppendExecutionConfig):
    """Tuning excluded from cutting identity and workspace compatibility.

    ``rows_per_checkpoint`` counts source plans per checkpoint group, and
    ``rows_per_fragment`` counts spans per appended Lance fragment.
    """

    probe_timeout_s: int = Field(default=120, ge=1)
    media_attempts: int = Field(
        default=3, ge=1, description="Attempts per source download for transient storage faults."
    )
    source_max_bytes: int = Field(
        default=8 * 1024**3,
        ge=1,
        description="Maximum full source read/download size (8 GiB). Exceeding it fails the attempt; raise to resume.",
    )
    fixed_stride: FixedStrideExecutionConfig = Field(default_factory=FixedStrideExecutionConfig)
    transnetv2: TransNetV2ExecutionConfig = Field(default_factory=TransNetV2ExecutionConfig)


class ResolvedVideoCutConfig(_Config):
    """Canonical v1 recipe configuration."""

    schema_version: Literal[1]
    kind: Literal["video-cut"]
    input: InputConfig
    split: SplitConfig = Field(default_factory=FixedStrideConfig)
    output: OutputConfig
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    @model_validator(mode="before")
    @classmethod
    def _split_defaults(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        resolved = dict(value)
        split = resolved.get("split", {})
        if isinstance(split, Mapping):
            resolved["split"] = {"method": "fixed-stride", **split}
        return resolved


def resolve_config_data(raw: Mapping[str, Any], *, overrides: Sequence[str] = ()) -> ResolvedVideoCutConfig:
    """Apply overrides and validate config without importing runtime dependencies."""
    data = copy.deepcopy(dict(raw))
    apply_dotted_overrides(data, overrides)
    return ResolvedVideoCutConfig.model_validate(data)


def resolve_config(path: str | Path, *, overrides: Sequence[str] = ()) -> ResolvedVideoCutConfig:
    """Read a YAML or JSON recipe config."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = "video-cut config must be a mapping"
        raise TypeError(msg)
    return resolve_config_data(data, overrides=overrides)


def resolved_config_to_json(config: ResolvedVideoCutConfig) -> str:
    """Render canonical JSON."""
    return config.model_dump_json(indent=2) + "\n"


def config_schema_json() -> str:
    """Render the public config schema."""
    return json.dumps(ResolvedVideoCutConfig.model_json_schema(), indent=2) + "\n"


def config_template() -> dict[str, Any]:
    """Show defaults while leaving output locations to be derived from their root."""
    return resolve_config_data(
        {
            "schema_version": 1,
            "kind": "video-cut",
            "input": {"uris": ["s3://example-bucket/raw/example.mp4"]},
            "output": {"media_root": "s3://example-bucket/curated/video-cut"},
        }
    ).model_dump(
        mode="json",
        exclude_none=True,
        exclude={"output": {"spans_lance_uri", "staging_root_uri"}},
    )


def config_template_yaml() -> str:
    """Render all supported settings and defaults with input/output guidance."""
    preamble = (
        "# Default cutting and execution settings are shown. Unchanged settings may be removed.\n"
        "# To discover a prefix recursively, replace `uris` with `root_uri: s3://example-bucket/raw/`.\n"
        "# Local inputs also accept paths or file:// URIs: `uris: [/data/video.mp4]` or `root_uri: /data/videos`.\n"
        "# Local paths resolve from the working directory and must be accessible at the same path on all workers.\n"
        "# Optional output overrides are derived from `media_root` when omitted:\n"
        "#   spans_lance_uri: <media_root>/lance\n"
        "#   staging_root_uri: <media_root>/staging/video-cut\n"
        "# For scene cuts, replace `split` with: {method: transnetv2, decoder: pyav, threshold: 0.4,\n"
        "#   min_duration_s: 2.0, max_duration_s: 60.0}. Stage the registered checkpoint under\n"
        "# /config/models/Sn4kehead/TransNetV2 in the runtime container, using a host mount as needed.\n"
        "# Opt into GPU decoding with split.decoder: nvdec; use separate output roots when comparing decoders.\n"
        "# execution.fixed_stride settings apply only to fixed-stride; execution.transnetv2 only to scene cuts.\n"
        "# Set execution.max_items to cap each new publication. Rerun while remaining_items is nonzero or null.\n"
    )
    return preamble + yaml.safe_dump(config_template(), sort_keys=False)


def config_template_payload() -> dict[str, Any]:
    """Describe the editable template for CLI consumers."""
    return {
        "kind": "video-cut",
        "description": "Plan fixed-stride or TransNetV2 spans with source-level Ray checkpoints.",
        "required_fields": [
            {"path": "schema_version", "example": 1},
            {"path": "kind", "example": "video-cut"},
            {"path": "input.uris|input.root_uri", "example": ["s3://example-bucket/raw/example.mp4"]},
            {"path": "output.media_root", "example": "s3://example-bucket/curated/video-cut"},
        ],
        "config": config_template(),
    }
