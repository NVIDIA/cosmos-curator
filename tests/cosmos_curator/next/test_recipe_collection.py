# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep required CoC coverage from disappearing when its dependency is missing."""

import importlib.util
import runpy
import subprocess
import sys
import textwrap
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


def test_caption_modules_collect_without_optional_coc_dependency(
    repo_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All caption tests must collect without the optional CoC runtime."""
    monkeypatch.setenv(PIXI_ENVIRONMENT_NAME_VAR_NAME, "legacy-transformers")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    script = textwrap.dedent(
        """
        import sys

        sys.modules["coc_labeling"] = None

        import pytest
        raise SystemExit(pytest.main([
            "-o", "addopts=--import-mode=importlib --disable-warnings", "--collect-only", "-q",
            *sys.argv[1:],
        ]))
        """
    )
    caption_tests = "tests/cosmos_curator/next/recipes/multimodal_caption"
    multiview_tests = "tests/cosmos_curator/next/recipes/multimodal_multiview_caption"
    result = subprocess.run(  # noqa: S603 -- fixed interpreter, script and repository-owned test paths.
        [sys.executable, "-c", script, caption_tests, multiview_tests],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"{caption_tests}/test_" in result.stdout
    assert f"{multiview_tests}/test_" in result.stdout
