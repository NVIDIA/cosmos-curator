# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure score-only frame plugins and an existing video-transcode clip table."""

from collections.abc import Mapping
from itertools import combinations
from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, Field, field_validator, model_validator

from cosmos_curator.next.core.config import ConfigSection, RecipeConfig
from cosmos_curator.next.core.types import Location
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.filters.config import FrameFilterConfig
from cosmos_curator.next.filters.config_base import list_to_tuple
from cosmos_curator.next.utils.uris import join_location


class InputConfig(ConfigSection):
    """Read the video-transcode clip table after transcode has reached every span."""

    media_root: Location = Field(
        examples=["s3://example-bucket/curated/video-transcode"],
        description="Video-transcode media root (a local path, file:// URI or s3:// URI). input.clips_lance_uri "
        "defaults to <media_root>/lance and output.staging_root_uri to <media_root>/staging/clip-scores; set either "
        "to override it.",
    )
    clips_lance_uri: Location = Field(
        default="",
        description="Existing Lance clip table (a local path, file:// URI or s3:// URI) enriched with clip scores in "
        "place; it must not be, contain, or lie inside <media_root>/clips. Defaults to <media_root>/lance.",
    )


class OutputConfig(ConfigSection):
    """Store durable results before publishing their columns."""

    staging_root_uri: Location = Field(
        default="",
        description="Durable staging root (a local path, file:// URI or s3:// URI) readable by every worker and "
        "replacement driver; it must not be, contain, or lie inside the clip table or <media_root>/clips. Defaults "
        "to <media_root>/staging/clip-scores.",
    )


class ClipScoresExecutionConfig(EnrichmentExecutionConfig):
    """Tune clip scoring without changing result identity."""

    rows_per_media_task: int = Field(
        default=16,
        ge=1,
        description=(
            "Clips each decode task reads and decodes in turn, at least 1; the last task may hold fewer. A retry "
            "repeats all of a task's clips, and Ray Data fails the run when nothing progresses for its no-progress "
            "timeout, so keep the slowest task well inside it."
        ),
    )
    media_attempts: int = Field(default=3, ge=1, description="Attempts per clip read for transient storage faults.")
    decode_memory_max_duration_s: float = Field(
        default=60.0,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Upper bound on clip duration used only to size decode memory= when GPU scorers prepare frames; "
            "does not reject longer clips. Set to the longest clip duration the run is expected to score."
        ),
    )


class ResolvedClipScoresConfig(RecipeConfig):
    """Configure clip scoring without thresholds or source-level decisions."""

    schema_version: Literal[1]
    kind: Literal["clip-scores"]
    input: InputConfig
    output: OutputConfig = Field(default=OutputConfig())
    scorers: Annotated[tuple[FrameFilterConfig, ...], BeforeValidator(list_to_tuple)] = Field(
        json_schema_extra={"minItems": 1},
        description="Score-only frame plugins with unique names and no decision threshold set; "
        "each name owns one clip_score_<name> column.",
    )
    execution: ClipScoresExecutionConfig = Field(default=ClipScoresExecutionConfig())

    @field_validator("scorers")
    @classmethod
    def _validate_unique_score_only_filters(
        cls, scorers: tuple[FrameFilterConfig, ...]
    ) -> tuple[FrameFilterConfig, ...]:
        if not scorers:
            msg = "Set at least one clip scorer"
            raise ValueError(msg)
        if len({scorer.name for scorer in scorers}) != len(scorers):
            msg = "Clip scorer names must be unique"
            raise ValueError(msg)
        if any(scorer.deciding for scorer in scorers):
            msg = "Clip scorers must be score-only; leave decision thresholds unset"
            raise ValueError(msg)
        return tuple(sorted(scorers, key=lambda scorer: scorer.name))

    @model_validator(mode="before")
    @classmethod
    def _derive_locations(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        resolved = dict(value)
        raw_input = resolved.get("input")
        if not isinstance(raw_input, Mapping) or not isinstance(media_root := raw_input.get("media_root"), str):
            return resolved
        resolved["input"] = {"clips_lance_uri": join_location(media_root, "lance"), **raw_input}
        raw_output = resolved.get("output", {})
        if isinstance(raw_output, Mapping):
            resolved["output"] = {"staging_root_uri": join_location(media_root, "staging/clip-scores"), **raw_output}
        return resolved

    @model_validator(mode="after")
    def _separate(self) -> Self:
        # Compare as directories: strip before appending, since the filesystem root already ends in "/".
        locations = [
            location.rstrip("/") + "/"
            for location in (
                self.input.clips_lance_uri,
                self.output.staging_root_uri,
                join_location(self.input.media_root, "clips"),
            )
        ]
        if any(left.startswith(right) or right.startswith(left) for left, right in combinations(locations, 2)):
            msg = "The clip table, the staging root and <media_root>/clips must be separate directories"
            raise ValueError(msg)
        return self
