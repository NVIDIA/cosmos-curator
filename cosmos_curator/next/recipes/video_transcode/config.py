# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration for encoding pending fragments of an append-only video-cut table."""

import copy
from collections.abc import Mapping
from decimal import Decimal
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.next.utils.uris import normalize_location


class InputConfig(ConfigSection):
    """Latest span table, enriched one full fragment at a time."""

    media_root: str = Field(
        min_length=1,
        description=(
            "Video-cut media root; clips are written under <media_root>/clips. input.spans_lance_uri defaults to "
            "<media_root>/lance and output.staging_root_uri to <media_root>/staging/video-transcode; set either to "
            "override it."
        ),
    )
    spans_lance_uri: str = Field(default="", description="Defaults to <media_root>/lance.")

    @field_validator("media_root", "spans_lance_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return normalize_location(value)


class OutputConfig(ConfigSection):
    """Temporary checkpoint storage, derived from the input media root by default."""

    staging_root_uri: str = Field(default="", description="Defaults to <input.media_root>/staging/video-transcode.")

    @field_validator("staging_root_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return normalize_location(value)


class TranscodeConfig(ConfigSection):
    """Result-defining encoding choices, independent of cutting and scheduling."""

    video_encoder: Literal["libopenh264", "libx264"] = Field(default="libopenh264", description="FFmpeg H.264 encoder.")
    video_bitrate: str = Field(
        default="4M",
        pattern=r"^[1-9][0-9]*(?:\.[0-9]+)?[KkMm]$",
        description="Target video bitrate with a K or M suffix, such as 4M.",
    )
    audio_mode: Literal["copy", "aac"] = Field(
        default="copy", description="copy keeps the source's first audio stream, if any, unchanged; aac re-encodes it."
    )

    @field_validator("video_bitrate", mode="before")
    @classmethod
    def _bitrate(cls, value: object) -> object:
        if not isinstance(value, str) or not value[:-1]:
            return value
        try:
            number = Decimal(value[:-1])
        except ArithmeticError:
            return value
        return f"{format(number.normalize(), 'f')}{value[-1].upper()}"

    @property
    def contract_id(self) -> str:
        """Identify compatible clip bytes and metadata."""
        return canonical_digest({"behavior_version": 1, "encoding": self.model_dump(mode="json")})


class ExecutionConfig(EnrichmentExecutionConfig):
    """Resource and checkpoint tuning excluded from clip identity."""

    transcode_cpus: float = Field(
        default=5.0,
        gt=0,
        allow_inf_nan=False,
        description="Ray CPU reservation per transcode task, not an FFmpeg thread limit.",
    )
    transcode_memory_gib: float = Field(
        default=4.0,
        gt=0,
        allow_inf_nan=False,
        description="Memory reserved per transcode task in GiB, including the Python worker and FFmpeg subprocess.",
    )
    ffmpeg_batch_size: int = Field(default=16, ge=1, description="Clips encoded per FFmpeg invocation.")
    encoder_threads: int = Field(default=1, ge=1, description="Threads per output encoder.")
    transcode_timeout_s: int = Field(
        default=600, ge=1, description="Seconds allowed for each FFmpeg invocation, which may encode a batch of clips."
    )
    probe_timeout_s: int = Field(default=120, ge=1, description="Seconds allowed for each encoded clip's probe.")
    media_concurrency: Concurrency = Field(
        default="auto",
        description="Maximum concurrent source download actors across the job. Auto follows live curator_io slots.",
    )
    storage_attempts: int = Field(
        default=3, ge=1, description="Attempts per source download and per clip upload for transient storage faults."
    )
    transcode_attempts: int = Field(
        default=3,
        ge=1,
        description=(
            "Attempts per FFmpeg invocation. When a multi-clip invocation exhausts them, each of its clips is "
            "encoded alone with the same number of attempts."
        ),
    )
    probe_attempts: int = Field(default=3, ge=1, description="Attempts per encoded clip's probe.")
    source_partitions: int = Field(
        default=256,
        ge=1,
        description=(
            "Target read block count for span metadata, which sets the partitions for grouping spans by source "
            "and sorting sources by size."
        ),
    )


class ResolvedVideoTranscodeConfig(RecipeConfig):
    """One encoding contract applied to pending fragments of a growing cut table."""

    schema_version: Literal[1]
    kind: Literal["video-transcode"]
    input: InputConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    transcode: TranscodeConfig = Field(
        default_factory=TranscodeConfig,
        description="Encoding settings, which define each clip's transcode_contract_id and clip_id.",
    )
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    @model_validator(mode="before")
    @classmethod
    def _locations(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        result = copy.deepcopy(dict(value))
        source = result.get("input")
        if not isinstance(source, Mapping) or not isinstance(source.get("media_root"), str):
            return result
        source = dict(source)
        root = source["media_root"].rstrip("/")
        source.setdefault("spans_lance_uri", f"{root}/lance")
        result["input"] = source
        output = result.get("output", {})
        if isinstance(output, Mapping):
            output = dict(output)
            output.setdefault("staging_root_uri", f"{root}/staging/video-transcode")
            result["output"] = output
        return result

    @model_validator(mode="after")
    def _separate(self) -> Self:
        locations = [self.input.spans_lance_uri, self.output.staging_root_uri, f"{self.input.media_root}/clips"]
        for index, left in enumerate(locations):
            for right in locations[index + 1 :]:
                if left == right or left.startswith(right + "/") or right.startswith(left + "/"):
                    msg = "Lance, staging, and clip locations must be separate directories"
                    raise ValueError(msg)
        return self
