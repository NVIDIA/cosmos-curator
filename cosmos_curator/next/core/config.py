# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared config resolution helpers and execution settings for Curator Next recipes."""

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, Self, cast

import yaml
from pydantic import BaseModel, Field

from cosmos_curator.core.utils.config.pydantic_config import STRICT_CONFIG_MODEL_CONFIG

Concurrency = Annotated[int, Field(ge=1)] | Literal["auto"]

_YAML_SUFFIXES = frozenset({".yaml", ".yml"})


def load_config_mapping(config_path: str | Path) -> dict[str, Any]:
    """Load a JSON or YAML config file whose top level is a mapping; an empty file is an empty mapping."""
    path = Path(config_path)
    if not path.exists():
        msg = f"Pipeline config file not found: {path}"
        raise FileNotFoundError(msg)
    try:
        with path.open(encoding="utf-8") as config_file:
            loaded = yaml.safe_load(config_file) if path.suffix.lower() in _YAML_SUFFIXES else json.load(config_file)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        msg = f"Failed to parse config {path}: {exc}"
        raise ValueError(msg) from exc
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        msg = f"Config file must contain a mapping at the top level, got {type(loaded).__name__}: {path}"
        raise TypeError(msg)
    return cast("dict[str, Any]", loaded)


def apply_dotted_overrides(data: dict[str, Any], overrides: Sequence[str]) -> None:
    """Apply YAML-valued ``PATH=VALUE`` assignments to a config mapping."""
    for raw_override in overrides:
        if "=" not in raw_override:
            msg = f"--set override must be PATH=VALUE, got {raw_override!r}"
            raise ValueError(msg)
        raw_path, raw_value = raw_override.split("=", maxsplit=1)
        path = raw_path.split(".")
        if any(not part for part in path):
            msg = f"--set override path must contain non-empty keys, got {raw_path!r}"
            raise ValueError(msg)
        try:
            # An empty assignment means the empty string. Null remains available
            # explicitly through YAML's ``null`` or ``~`` spellings.
            value = yaml.safe_load(raw_value) if raw_value else ""
        except yaml.YAMLError as exc:
            msg = f"Failed to parse --set value for {raw_path}: {exc}"
            raise ValueError(msg) from exc

        target = data
        for key in path[:-1]:
            child = target.get(key)
            if child is None:
                # A null section, as a saved ``render`` writes one, takes an
                # override the same way an omitted section does.
                child = target[key] = {}
            elif not isinstance(child, dict):
                msg = f"--set path {raw_path!r} passes through non-object key {key!r}"
                raise TypeError(msg)
            target = child
        target[path[-1]] = value


class ConfigSection(BaseModel):
    """Base for every model in a recipe config: frozen, strict, and rejecting unknown fields.

    Subclass it for each nested section, and ``RecipeConfig`` for the top level.
    """

    model_config = STRICT_CONFIG_MODEL_CONFIG


class RecipeConfig(ConfigSection):
    """Base for a recipe's resolved config model, the one contract behind every config operation.

    A concrete recipe model declares ``schema_version`` and ``kind`` as required
    ``Literal`` fields with no default; ``ConfigPipelineKind`` checks both. Field
    descriptions document settings in the generated schema.
    """

    @classmethod
    def resolve(cls, config_path: str | Path, *, overrides: Sequence[str] = ()) -> Self:
        """Load a JSON or YAML config file, apply ``--set`` overrides, and validate it."""
        return cls.resolve_data(load_config_mapping(config_path), overrides=overrides)

    @classmethod
    def resolve_data(cls, data: Mapping[str, Any], *, overrides: Sequence[str] = ()) -> Self:
        """Apply ``--set`` overrides to a copy of an in-memory config mapping, then validate it.

        Overrides apply before validation, so an overridden value meets the same
        field and cross-field rules as a written one.
        """
        values = copy.deepcopy(dict(data))
        apply_dotted_overrides(values, overrides)
        return cls.model_validate(values)


class CheckpointedExecutionConfig(ConfigSection):
    """Storage, checkpoint, and publication tuning shared by checkpointed recipes, excluded from result identity.

    ``EnrichmentExecutionConfig`` and ``AppendExecutionConfig`` add their
    selection limits and publication settings; recipes subclass those for their
    ``execution`` section. Override a default only for a recipe-specific reason.
    """

    storage_profile: str = Field(
        default="default",
        min_length=1,
        description=(
            "Credential profile for the output table and the staging root, and for source media unless the recipe "
            "sets a separate input profile."
        ),
    )
    rows_per_checkpoint: int = Field(
        default=1_000, ge=1, description="Staged results per checkpoint group, each written as one staged file."
    )
    commit_attempts: int = Field(
        default=5, ge=1, description="Attempts for preparing the output table and for publication."
    )
    progress: bool = Field(default=False, description="Show Ray Data progress bars.")
