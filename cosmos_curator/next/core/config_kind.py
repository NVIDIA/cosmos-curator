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

"""Derive a pipeline kind from a recipe config model, an example and a run function.

The template contains the validated example in its original input form. The
schema documents all fields, and rendering a config expands its defaults.
Only the run function imports the recipe runtime.
"""

import copy
import functools
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAliasType, get_args, get_origin

import yaml
from pydantic import BaseModel

from cosmos_curator.next.core.config import RecipeConfig
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput, PreparedPipelineRun


@dataclass(frozen=True)
class ConfigTemplate:
    """The user inputs from which a recipe's runnable template is derived.

    Attributes:
        description: One sentence describing what the recipe does.
        example: Inputs for a first run beyond the schema version and kind.
        required: Additional required-input hints that the model's field types
            cannot express. For example, ``a|b+c`` means a user may supply
            ``a`` or supply ``b`` and ``c`` together. The example supplies the
            first path. Ordinary required fields come from the model.
        comments: Optional footer text appended as YAML comments by
            ``template_yaml`` (for example, showing an alternate backend).

    """

    description: str
    example: Mapping[str, Any]
    required: tuple[str, ...] = ()
    comments: str = ""


@dataclass(frozen=True)
class ConfigPipelineKind[ConfigT: RecipeConfig]:
    """A ``PipelineKind`` derived from one recipe config model.

    Attributes:
        model: The recipe's resolved config model, holding every rule a runnable
            config must meet, so that ``validate``, ``render``, and a run agree.
        template: The inputs the runnable template is built from.
        run: Execute one resolved config. Import runtime dependencies inside it.

    """

    model: type[ConfigT]
    template: ConfigTemplate
    run: Callable[[ConfigT], PipelineRunOutput]

    def __post_init__(self) -> None:
        """Reject discriminators that would let files parse under the wrong recipe or generation, and bad templates."""
        _required_literal(self.model, "kind")
        _required_literal(self.model, "schema_version")
        for entry in self.template.required:
            _check_example_path(self.template.example, entry)

    @property
    def name(self) -> str:
        """Return the model's ``kind`` discriminator."""
        return str(_required_literal(self.model, "kind"))

    def validate(self, config: Path, overrides: Sequence[str]) -> dict[str, object]:
        """Resolve one config file, raising on any config fault."""
        self.model.resolve(config, overrides=overrides)
        return {"ok": True}

    def render(self, config: Path, overrides: Sequence[str]) -> str:
        """Render the canonical resolved config."""
        resolved = self.model.resolve(config, overrides=overrides)
        data = resolved.model_dump(mode="json", by_alias=True, round_trip=True)
        return json.dumps(data, indent=2, ensure_ascii=False) + "\n"

    def schema_json(self) -> str:
        """Render the model's JSON Schema."""
        return json.dumps(self.model.model_json_schema(), indent=2, ensure_ascii=False) + "\n"

    def prepare_run(self, config: Path, *, set_overrides: Sequence[str]) -> PreparedPipelineRun:
        """Resolve eagerly, so a config fault surfaces before the runtime starts."""
        return functools.partial(self.run, self.model.resolve(config, overrides=set_overrides))

    def template_config(self) -> dict[str, Any]:
        """Return the example with its discriminators after validating it through the model."""
        inputs = self._template_inputs()
        self.model.resolve_data(inputs)
        return inputs

    def template_payload(self) -> dict[str, object]:
        """Describe the author inputs for this example, including its chosen variants."""
        inputs = self._template_inputs()
        resolved = self.model.resolve_data(inputs)
        hints = {_first_path(entry): entry for entry in self.template.required}
        return {
            "kind": self.name,
            "description": self.template.description,
            "required_fields": [
                {"path": path, "example": value} for path, value in _required_fields(resolved, inputs, hints)
            ],
            "config": inputs,
        }

    def template_yaml(self) -> str:
        """Write the example in the same public input form as the JSON template."""
        header = "".join(f"# {line}\n" for line in self.template.description.splitlines())
        header += f"# Run `cosmos-curator pipeline schema {self.name}` for all settings.\n\n"
        body = yaml.safe_dump(self.template_config(), sort_keys=False, allow_unicode=True)
        if not self.template.comments:
            return header + body
        footer = "".join(f"# {line}\n" if line else "#\n" for line in self.template.comments.splitlines())
        return f"{header}{body}\n{footer}"

    def _template_inputs(self) -> dict[str, Any]:
        """Return a fresh copy of the example with its discriminators, safe for a caller to edit."""
        return copy.deepcopy(
            {
                "schema_version": _required_literal(self.model, "schema_version"),
                "kind": self.name,
                **self.template.example,
            }
        )


def _required_literal(model: type[BaseModel], field_name: str) -> object:
    """Return the single value of a required ``Literal`` field."""
    field = model.model_fields.get(field_name)
    if field is None or not field.is_required():
        msg = f"{model.__name__}.{field_name} must be a required field with no default"
        raise TypeError(msg)
    annotation: object = field.annotation
    while isinstance(annotation, TypeAliasType):
        annotation = annotation.__value__
    values = get_args(annotation)
    if get_origin(annotation) is not Literal or len(values) != 1:
        msg = f"{model.__name__}.{field_name} must be annotated with a single-value Literal, got {annotation!r}"
        raise TypeError(msg)
    return values[0]


def _first_path(entry: str) -> str:
    """Return the path in a required-input hint that the example supplies."""
    return entry.split("|", maxsplit=1)[0].split("+", maxsplit=1)[0]


def _check_example_path(example: Mapping[str, Any], entry: str) -> None:
    first = _first_path(entry)
    value: Any = example
    for key in first.split("."):
        if not isinstance(value, Mapping) or key not in value:
            msg = f"Required field {entry!r} needs an example value at {first!r} in ConfigTemplate.example"
            raise ValueError(msg)
        value = value[key]


def _required_fields(
    model: BaseModel | None,
    example: Mapping[str, Any],
    hints: Mapping[str, str],
    prefix: str = "",
) -> list[tuple[str, Any]]:
    """Report required leaves of the chosen model, or the section itself if it has no required leaves.

    An optional section can have required children when supplied. Its presence
    in the example does not make those children mandatory. Explicit hints apply
    even inside optional sections and user-keyed mappings.
    """
    required = {}
    if model is not None:
        required = {
            field.alias or name: getattr(model, name)
            for name, field in type(model).model_fields.items()
            if field.is_required()
        }
    entries: list[tuple[str, Any]] = []
    for key, value in example.items():
        path = f"{prefix}{key}"
        if path in hints:
            entries.append((hints[path], value))
            continue
        if isinstance(value, Mapping):
            child = required.get(key)
            nested = _required_fields(child if isinstance(child, BaseModel) else None, value, hints, f"{path}.")
            if nested:
                entries.extend(nested)
                continue
        if key in required:
            entries.append((path, value))
    return entries
