# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Versioned configuration for channel-selected MCAP indexing."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.append.config import AppendExecutionConfig
from cosmos_curator.next.core.config import ConfigSection, RecipeConfig
from cosmos_curator.next.utils.uris import normalize_location


class InputConfig(ConfigSection):
    """Explicit MCAPs or a discovered prefix with relative-path globs."""

    uris: tuple[str, ...] | None = Field(
        default=None, min_length=1, description="Explicit MCAP source locations; excludes prefix discovery settings."
    )
    path_prefix: str | None = Field(default=None, min_length=1, description="Source prefix to search using globs.")
    globs: tuple[str, ...] = Field(
        default=(), description="Include patterns matched against paths relative to path_prefix."
    )
    exclude_globs: tuple[str, ...] | None = Field(
        default=None, description="Relative-path patterns excluded from discovery."
    )
    limit: int | None = Field(default=None, ge=1, description="Maximum discovered source files after sorting.")

    @field_validator("uris", "globs", "exclude_globs", mode="before")
    @classmethod
    def _tuples(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @field_validator("uris")
    @classmethod
    def _uris(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        if any(not uri.lower().endswith(".mcap") for uri in value):
            msg = "mcap-index inputs must be MCAP files"
            raise ValueError(msg)
        return tuple(sorted({normalize_location(uri) for uri in value}))

    @field_validator("path_prefix")
    @classmethod
    def _prefix(cls, value: str | None) -> str | None:
        return normalize_location(value) if value is not None else None

    @model_validator(mode="after")
    def _selection(self) -> Self:
        if (self.uris is None) == (self.path_prefix is None):
            msg = "input must set exactly one of 'uris' or 'path_prefix'"
            raise ValueError(msg)
        if self.path_prefix is not None and not self.globs:
            msg = "input.globs is required when path_prefix is set"
            raise ValueError(msg)
        if self.uris is not None and (self.globs or self.exclude_globs is not None or self.limit is not None):
            msg = "input.globs/exclude_globs/limit are only meaningful with path_prefix, not uris"
            raise ValueError(msg)
        if any(not pattern for pattern in (*self.globs, *(self.exclude_globs or ()))):
            msg = "discovery globs must be nonempty"
            raise ValueError(msg)
        return self


class ChannelConfig(ConfigSection):
    """Match a schema/topic and configure its sensor-library decoder and timestamp clocks."""

    schema_name: str = Field(
        min_length=1, description="Fully qualified protobuf message name in the embedded MCAP schema."
    )
    topic: str | None = Field(default=None, min_length=1, description="Restrict this schema rule to one MCAP topic.")
    decoder: Literal["gps", "imu", "egotrajectory"] = Field(
        description="Typed measurement batch used to extract timestamps."
    )
    mapping: dict[str, Any] = Field(
        default_factory=dict,
        min_length=1,
        description="Protobuf-to-data mapping; defaults to the packaged mapping for this decoder.",
    )
    time_axes: dict[str, str] = Field(
        min_length=1,
        description="Timestamp fields mapped to declared source clock domains; no clock conversion is performed.",
    )

    @model_validator(mode="before")
    @classmethod
    def _mapping_default(cls, value: object) -> object:
        if (
            not isinstance(value, Mapping)
            or "mapping" in value
            or value.get("decoder") not in {"gps", "imu", "egotrajectory"}
        ):
            return value
        result = dict(value)
        path = Path(__file__).parents[3] / "sensors/examples" / f"{result['decoder']}_protobuf_mapping.yaml"
        result["mapping"] = yaml.safe_load(path.read_text())
        return result

    @field_validator("time_axes")
    @classmethod
    def _clocks(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not field or not clock for field, clock in value.items()):
            msg = "time axes require nonempty field and clock names"
            raise ValueError(msg)
        return value


class IndexConfig(ConfigSection):
    """Result-defining channel rules and semantic index version."""

    channels: tuple[ChannelConfig, ...] = Field(
        min_length=1, description="Schema and optional topic rules selecting channels to index."
    )
    indexing_version: int = Field(
        default=1, ge=1, description="Semantic index generation; changing it invalidates reuse."
    )

    @field_validator("channels", mode="before")
    @classmethod
    def _tuple(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def _unique_rules(self) -> Self:
        selectors = [(rule.schema_name, rule.topic) for rule in self.channels]
        if len(selectors) != len(set(selectors)):
            msg = "channel schema/topic selectors must be unique"
            raise ValueError(msg)
        json.dumps(self.model_dump(mode="python"), allow_nan=False)
        return self


class IndexPlacementConfig(ConfigSection):
    """Artifact placement relative to the source session, matching mp4-index."""

    mode: Literal["separate_root", "beside_source"] = Field(
        default="separate_root", description="Place artifacts beneath a separate root or beside each source session."
    )
    root: str | None = Field(
        default=None, min_length=1, description="Separate artifact root; defaults to <output.path>/index."
    )
    optional_path: str | None = Field(
        default=None, min_length=1, description="Relative subdirectory inserted beneath the artifact placement root."
    )

    @field_validator("root")
    @classmethod
    def _root(cls, value: str | None) -> str | None:
        return normalize_location(value) if value is not None else None

    @field_validator("optional_path")
    @classmethod
    def _relative(cls, value: str | None) -> str | None:
        if value is not None and (any(part in ("", ".", "..") for part in value.split("/")) or "://" in value):
            msg = "optional_path must be a relative path of non-empty segments, without '.', '..', or a scheme"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _placement(self) -> Self:
        if self.mode == "beside_source" and self.root is not None:
            msg = "output.index_placement.root is only meaningful with mode separate_root"
            raise ValueError(msg)
        return self


class OutputConfig(ConfigSection):
    """Canonical catalog/recovery root and independently placed index artifacts."""

    path: str = Field(min_length=1, description="Root for manifest.lance and durable recovery state.")
    index_placement: IndexPlacementConfig = Field(
        default_factory=IndexPlacementConfig,
        description="Index artifact placement, independent of catalog and checkpoint storage.",
    )

    @field_validator("path")
    @classmethod
    def _root(cls, value: str) -> str:
        return normalize_location(value)

    @property
    def manifest_lance_uri(self) -> str:
        """Canonical outcome table."""
        return f"{self.path.rstrip('/')}/manifest.lance"

    @property
    def staging_uri(self) -> str:
        """Durable append workspace."""
        return f"{self.path.rstrip('/')}/.recovery"

    @property
    def index_root(self) -> str | None:
        """Separate artifact root, or None for artifacts in each source session."""
        return (
            None
            if self.index_placement.mode == "beside_source"
            else self.index_placement.root or f"{self.path.rstrip('/')}/index"
        )


class ExecutionConfig(AppendExecutionConfig):
    """Actor/transport controls and the session path depth used for placement."""

    min_actors: int = Field(default=2, ge=1, description="Minimum MCAP indexing actors.")
    max_actors: int | None = Field(
        default=None, ge=1, description="Maximum indexing actors; null leaves growth to Ray."
    )
    session_id_path_depth: int = Field(
        default=2, ge=1, description="Source path depth identifying the session root for artifact placement."
    )
    num_cpus: float = Field(default=1.0, gt=0, allow_inf_nan=False, description="CPU reservation per indexing actor.")
    actor_memory_gb: float | None = Field(
        default=0.5,
        gt=0,
        allow_inf_nan=False,
        description="Heap reservation per actor in GiB; null disables the reservation.",
    )
    no_progress_timeout_s: float = Field(
        default=3600.0, ge=1, allow_inf_nan=False, description="Ray Data stall timeout in seconds."
    )
    source_max_bytes: int = Field(default=1024**3, ge=1, description="Maximum source size to stage in bytes.")
    media_attempts: int = Field(default=3, ge=1, description="Attempts for transient media transport failures.")
    # A file can take seconds to index; make each completed file recoverable promptly.
    rows_per_checkpoint: int = Field(default=1, ge=1, description="Completed files staged per checkpoint group.")


class ResolvedMcapIndexConfig(RecipeConfig):
    """Canonical mcap-index v2 configuration."""

    schema_version: Literal[2]
    kind: Literal["mcap-index"]
    input: InputConfig = Field(description="Explicit sources or prefix discovery.")
    index: IndexConfig = Field(description="Channel selection, mappings, and indexed time axes.")
    output: OutputConfig = Field(description="Catalog, recovery state, and artifact locations.")
    execution: ExecutionConfig = Field(
        default_factory=ExecutionConfig, description="Resource and retry tuning; excluded from artifact identity."
    )

    @property
    def artifact_contract(self) -> dict[str, Any]:
        """Content-defining settings, independent of placement and execution tuning."""
        return {"recipe_version": 1, "artifact_format_version": 1, "index": self.index.model_dump(mode="json")}

    @property
    def result_contract(self) -> dict[str, Any]:
        """Bind artifact contents and destinations to saved results and recovery."""
        return {
            "recipe_version": 2,
            "artifact_contract": self.artifact_contract,
            "index_root": self.output.index_root,
            "index_placement": self.output.index_placement.model_dump(mode="json"),
            "session_id_path_depth": self.execution.session_id_path_depth,
        }

    @model_validator(mode="after")
    def _actor_bounds(self) -> Self:
        if self.execution.max_actors is not None and self.execution.max_actors < self.execution.min_actors:
            msg = "execution.max_actors must be greater than or equal to execution.min_actors"
            raise ValueError(msg)
        return self
