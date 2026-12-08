# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-light config for fixed-stride and TransNetV2 source video cutting."""

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from cosmos_curator.models.registry import resolve_registered_model
from cosmos_curator.next.append.config import AppendExecutionConfig
from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.filters.config import FilterBlockConfig, gpu_filter_names
from cosmos_curator.next.filters.gates import SourceGatesConfig
from cosmos_curator.next.media.spans import seconds_to_nanoseconds
from cosmos_curator.next.utils.local_uri import uri_scheme
from cosmos_curator.next.utils.uris import normalize_location, normalize_s3_uri


class InputConfig(ConfigSection):
    """Exactly one explicit immutable source set or recursive S3/local root."""

    uris: tuple[str, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Explicit MP4 sources: S3 URIs, local paths, or file:// URIs. Set exactly one of uris or root_uri. "
            "Local paths resolve from the working directory and must be readable at the same path on every worker."
        ),
    )
    root_uri: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "S3 prefix or local directory (path or file:// URI) searched recursively for MP4 files, in place of uris."
        ),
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


class FixedStrideConfig(ConfigSection):
    """Result-defining cutting settings; timestamps use integer nanoseconds."""

    method: Literal["fixed-stride"] = "fixed-stride"
    duration_s: float = Field(default=10.0, gt=0, allow_inf_nan=False, description="Span length in seconds.")
    stride_s: float = Field(default=10.0, gt=0, allow_inf_nan=False, description="Seconds between span starts.")
    min_duration_s: float = Field(
        default=2.0,
        gt=0,
        allow_inf_nan=False,
        description="Spans cut short by the end of the source are kept only if at least this long.",
    )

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
            "behavior_version": 2,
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


class TransNetV2Config(ConfigSection):
    """Detect scenes, omit transition frames, and tile long scenes into spans."""

    method: Literal["transnetv2"] = "transnetv2"
    decoder: Literal["pyav", "nvdec"] = Field(
        default="pyav",
        description="Preprocessing backend. PyAV uses CPU decoding; opt into NVDEC for GPU decoding and resizing.",
    )
    threshold: float = Field(
        default=0.4,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Frames whose predicted transition probability exceeds this are left out of spans.",
    )
    min_duration_s: float = Field(
        default=2.0, gt=0, allow_inf_nan=False, description="Scenes and tiles shorter than this are dropped."
    )
    max_duration_s: float = Field(
        default=60.0, gt=0, allow_inf_nan=False, description="Longer scenes are tiled into spans of at most this."
    )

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
            # TransNet timestamps are relative to the first decoded frame, so v2
            # interprets the final-scene end on that timeline. Bump this version
            # when identical settings produce different spans: which frames a
            # span contains, the timeline those frames use, or how source
            # measurements decide the gates.
            "behavior_version": 2,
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


class TransNetV2ExecutionConfig(ConfigSection):
    """Source-local decode and inference tuning; weights use the registered runtime directory."""

    cpus: int = Field(
        default=1,
        ge=1,
        description=(
            "CPU reservation and decoder thread count per PyAV decode task. A source longer than 20,000 frames "
            "per thread decodes on more threads, up to 8, beyond this reservation."
        ),
    )
    memory_gib: float = Field(
        default=2.0,
        gt=0,
        allow_inf_nan=False,
        description="Host memory reservation for decoding; added to inference_memory_gib in NVDEC actors.",
    )
    gpus: float = Field(default=0.25, gt=0, le=1, allow_inf_nan=False, description="GPU share per inference actor.")
    inference_concurrency: Concurrency = Field(
        default="auto",
        description="Maximum inference actors. Auto caps the pool at one actor per selected source.",
    )
    inference_cpus: float = Field(default=1.0, gt=0, allow_inf_nan=False, description="CPU reservation per GPU actor.")
    inference_memory_gib: float = Field(
        default=2.0, gt=0, allow_inf_nan=False, description="Host memory reservation per GPU actor."
    )
    window_batch_size: int = Field(default=16, ge=1, description="Number of 100-frame windows per model call.")


class OutputConfig(ConfigSection):
    """Canonical table and temporary recovery workspace beneath a common root."""

    media_root: str = Field(
        min_length=1,
        description=(
            "Output root. spans_lance_uri defaults to <media_root>/lance and staging_root_uri to "
            "<media_root>/staging/video-cut; set either to override it."
        ),
    )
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


class FixedStrideExecutionConfig(ConfigSection):
    """CPU reservation for fixed-stride probing, local fallback, and planning."""

    probe_cpus: float = Field(
        default=0.25,
        gt=0,
        allow_inf_nan=False,
        description="CPUs per source task, including remote probing, any local download/probe, and planning.",
    )


class FrameFilterStageExecutionConfig(ConfigSection):
    """Tune one configured GPU filter's Ray Data actor stage."""

    gpus: float = Field(default=0.25, gt=0, le=1, allow_inf_nan=False)
    concurrency: Concurrency = Field(
        default="auto",
        description="Maximum actors for this filter. Auto caps the pool at one actor per selected source.",
    )
    cpus: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    # This is the actor's whole host-memory reservation. Prepared frames remain
    # object-store views; video-cut charges their payload to the decode task.
    memory_gib: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    batch_size: int = Field(
        default=8,
        ge=1,
        description=(
            "Prepared frames per model call; execution tuning outside the cutting contract. All frames have the "
            "same padded shape, so changing it can move results only through floating-point round-off."
        ),
    )


class ExecutionConfig(AppendExecutionConfig):
    """Tuning excluded from cutting identity and workspace compatibility.

    ``rows_per_checkpoint`` counts source plans per checkpoint group, and
    ``rows_per_fragment`` counts spans per appended Lance fragment.
    """

    probe_timeout_s: int = Field(default=120, ge=1, description="Seconds allowed for each source probe.")
    media_concurrency: Concurrency = Field(
        default="auto",
        description="Job-wide cap on TransNetV2 download actors. Auto follows live curator_io slots.",
    )
    media_attempts: int = Field(
        default=3, ge=1, description="Attempts per source download for transient storage faults."
    )
    source_max_bytes: int = Field(
        default=8 * 1024**3,
        ge=1,
        description="Maximum full source read/download size (8 GiB). Exceeding it fails the attempt; raise to resume.",
    )
    fixed_stride: FixedStrideExecutionConfig = Field(
        default_factory=FixedStrideExecutionConfig, description="Applies only to split.method fixed-stride."
    )
    transnetv2: TransNetV2ExecutionConfig = Field(
        default_factory=TransNetV2ExecutionConfig, description="Applies only to split.method transnetv2."
    )
    source_filters: dict[str, FrameFilterStageExecutionConfig] = Field(
        default_factory=dict,
        description=(
            "Ray Data actor settings for each GPU filter, keyed by that filter's name in source_filters. "
            "A GPU filter without an entry uses the defaults; a key naming no GPU filter is rejected."
        ),
    )


class ResolvedVideoCutConfig(RecipeConfig):
    """Canonical v1 recipe configuration."""

    schema_version: Literal[1]
    kind: Literal["video-cut"]
    input: InputConfig
    split: SplitConfig = Field(
        default_factory=FixedStrideConfig,
        description=(
            "Cutting method. For scene cuts, set method: transnetv2 (decoder, threshold, min_duration_s, and "
            "max_duration_s then apply) and stage the registered checkpoint under /config/models/Sn4kehead/TransNetV2 "
            "in the runtime container, using a host mount as needed. Use decoder: nvdec for GPU decoding, with "
            "separate output roots when comparing decoders."
        ),
    )
    output: OutputConfig
    source_gates: SourceGatesConfig | None = Field(
        default=None,
        description=(
            "Optional probe-metadata gates; a rejected source publishes one outcome row and is never decoded. "
            "Requires split.method transnetv2 with decoder pyav, and the gates are part of the cutting contract."
        ),
    )
    source_filters: FilterBlockConfig | None = Field(
        default=None,
        description=(
            "Optional ordered frame filters prepared in the existing PyAV decode pass. CPU filters evaluate there; "
            "each GPU filter evaluates in its own actor stage. Requires split.method transnetv2 with decoder pyav, "
            "and the filter block is part of the cutting contract. With a GPU filter, source_gates.max_duration_s "
            "is required; it rejects longer sources and bounds the prepared-frame payload added to each PyAV decode "
            "task's memory request. A generous value raises every decode task's reservation, and a request larger "
            "than every node's memory cannot be scheduled."
        ),
    )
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

    @model_validator(mode="after")
    def _decode_features_fit_the_split(self) -> Self:
        # The gates run in the PyAV decode task right after its probe, and frame
        # filters use that task's native-resolution decode. Fixed-stride and NVDEC
        # do not provide those host points.
        if self.source_filters is not None and not (
            isinstance(self.split, TransNetV2Config) and self.split.decoder == "pyav"
        ):
            msg = "source_filters requires split.method transnetv2 with decoder pyav"
            raise ValueError(msg)
        if self.source_gates is not None and not (
            isinstance(self.split, TransNetV2Config) and self.split.decoder == "pyav"
        ):
            msg = "source_gates requires split.method transnetv2 with decoder pyav"
            raise ValueError(msg)
        gpu_names = set(gpu_filter_names(self.source_filters))
        if gpu_names and (self.source_gates is None or self.source_gates.max_duration_s is None):
            msg = (
                f"GPU filters {sorted(gpu_names)} require source_gates.max_duration_s; "
                "set source_gates.max_duration_s explicitly"
            )
            raise ValueError(msg)
        if unknown := sorted(set(self.execution.source_filters) - gpu_names):
            msg = f"execution.source_filters names no GPU filter: {unknown}; GPU filters: {sorted(gpu_names)}"
            raise ValueError(msg)
        return self

    @property
    def cutting_contract(self) -> dict[str, object]:
        """Return the split contract plus settings that decide which sources survive.

        With neither gates nor filters, this is ``split.cutting_contract``
        itself, preserving existing identities.
        """
        if self.source_gates is None and self.source_filters is None:
            return self.split.cutting_contract
        contract = dict(self.split.cutting_contract)
        if self.source_gates is not None:
            contract["source_gates"] = self.source_gates.contract
        if self.source_filters is not None:
            contract["source_filters"] = self.source_filters.contract
        return contract
