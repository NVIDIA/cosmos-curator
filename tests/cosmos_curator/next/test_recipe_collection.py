# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep required CoC coverage from disappearing when its dependency is missing."""

import importlib.util
import runpy
from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest

from cosmos_curator.core.utils.environment import PIXI_ENVIRONMENT_NAME_VAR_NAME

_RECIPES_CONFTEST = Path(__file__).parent / "recipes" / "conftest.py"


@pytest.mark.parametrize("env_name", ["dev", "default"])
def test_missing_coc_fails_required_collection(env_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Required environments fail collection rather than silently losing CoC coverage."""
    monkeypatch.setenv(PIXI_ENVIRONMENT_NAME_VAR_NAME, env_name)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(ImportError, match=f"coc_labeling must be installed in the '{env_name}' Pixi environment"):
        runpy.run_path(str(_RECIPES_CONFTEST))


@pytest.mark.parametrize("env_name", ["legacy-transformers", None])
def test_missing_coc_is_ignored_outside_required_environments(
    env_name: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Optional environments can collect other recipes without the CoC runtime."""
    if env_name is None:
        monkeypatch.delenv(PIXI_ENVIRONMENT_NAME_VAR_NAME, raising=False)
    else:
        monkeypatch.setenv(PIXI_ENVIRONMENT_NAME_VAR_NAME, env_name)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    namespace = runpy.run_path(str(_RECIPES_CONFTEST))
    assert namespace["collect_ignore"] == ["multimodal_alpamayo_coc_labeling"]


@pytest.mark.parametrize("env_name", ["dev", "default", "legacy-transformers"])
def test_discoverable_coc_is_collected(env_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Discovery enables collection without importing or concealing a broken package."""
    monkeypatch.setenv(PIXI_ENVIRONMENT_NAME_VAR_NAME, env_name)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: ModuleSpec(name, loader=None))
    namespace = runpy.run_path(str(_RECIPES_CONFTEST))
    assert namespace["collect_ignore"] == []
