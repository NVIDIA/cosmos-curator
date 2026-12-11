# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the built-in pipeline-kind composition root."""

import pathlib
import subprocess
import sys
from importlib import import_module

import pytest
import yaml

from cosmos_curator.next.core.config_kind import ConfigPipelineKind
from cosmos_curator.pipelines.builtin_pipeline_kinds import BUILTIN_PIPELINE_KINDS

_LEGACY_KINDS = {"caption_judge", "video_split"}
_NEXT_KINDS = tuple(name for name in BUILTIN_PIPELINE_KINDS.names() if name not in _LEGACY_KINDS)


def test_every_recipe_kind_is_registered(repo_root: pathlib.Path) -> None:
    """Find recipe exports independently so a missing registry entry is visible."""
    recipes = repo_root / "cosmos_curator" / "next" / "recipes"
    expected = set()
    for path in recipes.glob("*/pipeline_kind.py"):
        module = import_module(f"cosmos_curator.next.recipes.{path.parent.name}.pipeline_kind")
        kind = module.PIPELINE_KIND
        assert BUILTIN_PIPELINE_KINDS.get(kind.name) is kind
        expected.add(kind.name)
    assert set(BUILTIN_PIPELINE_KINDS.names()) == _LEGACY_KINDS | expected


@pytest.mark.parametrize("name", BUILTIN_PIPELINE_KINDS.names())
def test_every_registered_kind_loads_under_its_own_name(name: str) -> None:
    """Each reference resolves to a kind whose discriminator matches its registry key."""
    assert BUILTIN_PIPELINE_KINDS.get(name).name == name


@pytest.mark.parametrize("name", _NEXT_KINDS)
def test_next_kind_templates_are_runnable_and_documented(name: str, tmp_path: pathlib.Path) -> None:
    """Authors can edit the example, find all settings, and save a resolved config for reuse."""
    kind = BUILTIN_PIPELINE_KINDS.get(name)
    assert isinstance(kind, ConfigPipelineKind)
    template = kind.template_yaml()
    path = tmp_path / "template.yaml"
    path.write_text(template, encoding="utf-8")

    assert yaml.safe_load(template) == kind.template_payload()["config"]
    assert kind.validate(path, []) == {"ok": True}
    assert f"cosmos-curator pipeline schema {name}" in template
    rendered_path = tmp_path / "rendered.json"
    rendered_path.write_text(kind.render(path, []), encoding="utf-8")
    assert kind.model.resolve(rendered_path) == kind.model.resolve(path)


# Third-party packages config operations may load: the host deployment CLI runs them
# in the client environment, which has these but not the recipe runtimes. A config
# module that starts importing anything else fails here before it fails on a host.
_CONFIG_OPERATION_PACKAGES = frozenset(
    {
        "annotated_types",
        "attr",
        "attrs",
        "google",  # google.protobuf is a declared client dependency used by mapping validation.
        "loguru",
        "numpy",
        "pyarrow",
        "pydantic",
        "pydantic_core",
        "typing_extensions",
        "typing_inspection",
        "yaml",
    }
)

_CONFIG_OPERATIONS_PROBE = """
import pathlib, sys, tempfile
# pyarrow.compat opportunistically imports cloudpickle when installed (pulled into
# dev via joblib); hide it so the probe matches the client environment.
sys.modules["cloudpickle"] = None
before = set(sys.modules)
from cosmos_curator.pipelines.builtin_pipeline_kinds import BUILTIN_PIPELINE_KINDS as R
for name in sys.argv[1:]:
    kind = R.get(name)
    kind.schema_json()
    kind.template_payload()
    path = pathlib.Path(tempfile.mkdtemp()) / "config.yaml"
    path.write_text(kind.template_yaml(), encoding="utf-8")
    kind.validate(path, [])
    kind.render(path, [])
    kind.prepare_run(path, set_overrides=[])
added = {module.split(".")[0] for module in set(sys.modules) - before}
print(" ".join(sorted(m for m in added - set(sys.stdlib_module_names) if not m.startswith("_") and "cython" not in m)))
"""


def test_config_operations_load_only_client_packages(repo_root: pathlib.Path) -> None:
    """Every config operation, up to the deferred run, stays within the host CLI's packages.

    Default-deny rather than a list of known-heavy names: kind modules import
    their config models directly, so a runtime dependency a config module picks
    up -- Ray or Lance, or a storage stack such as smart_open -- would otherwise
    break ``pipeline template`` on a host without anything failing here.
    """
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _CONFIG_OPERATIONS_PROBE, *_NEXT_KINDS],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
        cwd=repo_root,
    )

    loaded = set(result.stdout.split())
    assert "cosmos_curator" in loaded
    assert loaded - {"cosmos_curator"} <= _CONFIG_OPERATION_PACKAGES


def test_importing_composition_root_pulls_in_no_third_party_dependency(repo_root: pathlib.Path) -> None:
    """CLI startup imports the registry, but nothing outside the stdlib and this package.

    Asserted as default-deny rather than against a list of known-heavy names.
    A denylist only fails for the dependencies someone thought to enumerate,
    and the ones that would hurt most here -- pyarrow via a recipe's column
    module, or lance, cuml and cupy via a runtime -- arrive through imports no
    such list anticipated.
    """
    probe = (
        "import sys;"
        "before = set(sys.modules);"
        "from cosmos_curator.pipelines.builtin_pipeline_kinds import BUILTIN_PIPELINE_KINDS;"
        "BUILTIN_PIPELINE_KINDS.names();"
        "added = {m.split('.')[0] for m in set(sys.modules) - before};"
        "print(sorted(added - sys.stdlib_module_names))"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=repo_root,
    )

    assert result.stdout.strip() == "['cosmos_curator']"


def test_robot_action_split_underscore_spelling_is_not_supported() -> None:
    """Only the recipe's canonical hyphenated discriminator is registered."""
    with pytest.raises(ValueError, match="Unknown pipeline kind 'robot_action_split'"):
        BUILTIN_PIPELINE_KINDS.get("robot_action_split")


def test_unknown_kind_names_the_valid_ones() -> None:
    """Lookup failures advertise the registered names."""
    with pytest.raises(ValueError, match="Unknown pipeline kind 'nope'") as excinfo:
        BUILTIN_PIPELINE_KINDS.get("nope")

    assert "robot-action-split" in str(excinfo.value)
