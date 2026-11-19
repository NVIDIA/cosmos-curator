# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the lazy pipeline-kind registry."""

import sys
import types
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from cosmos_curator.next.core.pipeline_kind import PipelineKindRegistry

_MODULE = "tests_fake_pipeline_kinds"


@pytest.fixture
def kinds_module() -> Iterator[types.ModuleType]:
    """Install a throwaway module holding kind objects for the registry to import."""
    module = types.ModuleType(_MODULE)
    module.ALPHA = SimpleNamespace(name="alpha")  # type: ignore[attr-defined]
    module.MISNAMED = SimpleNamespace(name="other")  # type: ignore[attr-defined]
    sys.modules[_MODULE] = module
    yield module
    del sys.modules[_MODULE]


def test_registry_names_are_sorted_without_importing() -> None:
    """Names come from the mapping keys; nothing is imported to list them."""
    registry = PipelineKindRegistry({"zeta": "missing.module:KIND", "alpha": "missing.module:KIND"})

    assert registry.names() == ("alpha", "zeta")


def test_registry_imports_on_first_get_and_caches(kinds_module: types.ModuleType) -> None:
    """A kind is imported when selected and reused afterwards."""
    registry = PipelineKindRegistry({"alpha": f"{_MODULE}:ALPHA"})

    assert registry.get("alpha") is kinds_module.ALPHA
    kinds_module.ALPHA = SimpleNamespace(name="alpha")  # type: ignore[attr-defined]
    assert registry.get("alpha") is not kinds_module.ALPHA


@pytest.mark.usefixtures("kinds_module")
def test_registry_rejects_a_kind_whose_name_disagrees_with_its_key() -> None:
    """The registry key and the kind's own discriminator must agree."""
    registry = PipelineKindRegistry({"alpha": f"{_MODULE}:MISNAMED"})

    with pytest.raises(RuntimeError, match=r"registered as 'alpha' .* declares 'other'"):
        registry.get("alpha")


def test_registry_rejects_empty_names() -> None:
    """An empty discriminator cannot be represented in a config."""
    with pytest.raises(ValueError, match="Pipeline kind names must not be empty"):
        PipelineKindRegistry({"": "module:KIND"})


@pytest.mark.parametrize("reference", ["module", "module:", ":KIND"])
def test_registry_rejects_malformed_references(reference: str) -> None:
    """References must name both a module and an attribute."""
    with pytest.raises(ValueError, match="must be 'module:attribute'"):
        PipelineKindRegistry({"alpha": reference})


def test_registry_error_lists_valid_names() -> None:
    """Unknown-name errors expose the complete sorted discriminator set."""
    registry = PipelineKindRegistry({"zeta": "m:K", "alpha": "m:K"})

    with pytest.raises(ValueError, match=r"Unknown pipeline kind 'missing'\. Valid pipeline kinds: alpha, zeta"):
        registry.get("missing")
