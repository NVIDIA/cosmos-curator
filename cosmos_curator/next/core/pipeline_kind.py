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

"""Contract and lazy registry for config-backed pipeline kinds.

The registry maps each kind name to the ``module:attribute`` path of its
``PipelineKind`` and imports that module only when the kind is selected. Startup
therefore loads no recipe code, whatever a recipe's kind module imports.
Recipes normally build their kind with ``ConfigPipelineKind`` from
``cosmos_curator.next.core.config_kind``, which derives every operation from the
recipe's config model.

``prepare_run`` is two-phase by contract, not as an optimization. It resolves the
config eagerly and returns a closure that runs it, which is what lets a caller
classify a failure by where it arose -- a config fault surfaces from
``prepare_run``, anything else from the closure -- without any kind catching or
re-labelling exceptions. Kinds therefore catch nothing.

This module must stay free of third-party imports: the CLI imports it at startup.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import MappingProxyType
from typing import Protocol


@dataclass(frozen=True)
class PipelineRunOutput:
    """Human- and machine-readable results from a config-backed pipeline run."""

    json_payload: dict[str, object]
    message: str


PreparedPipelineRun = Callable[[], PipelineRunOutput]


class PipelineKind(Protocol):
    """Config and runtime surface registered for one pipeline discriminator."""

    @property
    def name(self) -> str:
        """Return the config ``kind`` discriminator this pipeline accepts."""
        ...

    def template_yaml(self) -> str:
        """Render an editable, runnable config template."""
        ...

    def template_payload(self) -> dict[str, object]:
        """Describe the template for machine consumers."""
        ...

    def validate(self, config: Path, overrides: Sequence[str]) -> dict[str, object]:
        """Resolve a config and report success, raising on any config fault."""
        ...

    def render(self, config: Path, overrides: Sequence[str]) -> str:
        """Render the canonical resolved config as JSON."""
        ...

    def schema_json(self) -> str:
        """Render the config JSON Schema."""
        ...

    def prepare_run(self, config: Path, *, set_overrides: Sequence[str]) -> PreparedPipelineRun:
        """Resolve a config now and return its deferred execution."""
        ...


class PipelineKindRegistry:
    """Immutable name-to-module index of pipeline kinds, loaded on first use."""

    def __init__(self, references: Mapping[str, str]) -> None:
        """Index ``name -> "module:attribute"`` references without importing them."""
        for name, reference in references.items():
            if not name:
                msg = "Pipeline kind names must not be empty"
                raise ValueError(msg)
            module_name, _, attribute = reference.partition(":")
            if not module_name or not attribute:
                msg = f"Pipeline kind {name!r} reference must be 'module:attribute', got {reference!r}"
                raise ValueError(msg)
        self._references: Mapping[str, str] = MappingProxyType(dict(references))
        self._loaded: dict[str, PipelineKind] = {}

    def get(self, name: str) -> PipelineKind:
        """Import and return one registered kind with a useful unsupported-name error."""
        if name in self._loaded:
            return self._loaded[name]
        try:
            reference = self._references[name]
        except KeyError as exc:
            valid = ", ".join(self.names())
            msg = f"Unknown pipeline kind {name!r}. Valid pipeline kinds: {valid}"
            raise ValueError(msg) from exc
        module_name, _, attribute = reference.partition(":")
        kind: PipelineKind = getattr(import_module(module_name), attribute)
        if kind.name != name:
            msg = f"Pipeline kind registered as {name!r} at {reference} declares {kind.name!r}"
            raise RuntimeError(msg)
        self._loaded[name] = kind
        return kind

    def names(self) -> tuple[str, ...]:
        """Return registered discriminator names in stable order."""
        return tuple(sorted(self._references))
