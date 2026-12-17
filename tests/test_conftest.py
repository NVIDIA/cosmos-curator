# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for global pytest hooks and teardown in tests/conftest.py."""

import gc
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.conftest import pytest_configure, release_torch_cuda_cache


def test_release_torch_cuda_cache_noop_when_torch_not_imported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never imports torch or runs GC when torch is absent from sys.modules."""
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    gc_calls: list[None] = []
    monkeypatch.setattr(gc, "collect", lambda: gc_calls.append(None) or 0)

    release_torch_cuda_cache()

    assert "torch" not in sys.modules
    assert gc_calls == []


def test_release_torch_cuda_cache_noop_when_cuda_uninitialized(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skips cleanup when CUDA has not been initialized so CPU/vLLM-parent workers never create a context."""
    events: list[str] = []
    fake_cuda = SimpleNamespace(
        is_initialized=lambda: False,
        synchronize=lambda: events.append("synchronize"),
        empty_cache=lambda: events.append("empty_cache"),
        ipc_collect=lambda: events.append("ipc_collect"),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    monkeypatch.setattr(gc, "collect", lambda: events.append("gc") or 0)

    release_torch_cuda_cache()

    assert events == []


def test_release_torch_cuda_cache_ignores_stub_or_mock_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tolerates unit tests that place partial stubs or MagicMock objects into sys.modules['torch']."""
    gc_calls: list[None] = []
    monkeypatch.setattr(gc, "collect", lambda: gc_calls.append(None) or 0)

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _n: None))
    release_torch_cuda_cache()
    assert gc_calls == []

    mock_torch = MagicMock()
    monkeypatch.setitem(sys.modules, "torch", mock_torch)
    release_torch_cuda_cache()
    assert gc_calls == []
    mock_torch.cuda.empty_cache.assert_not_called()


def test_release_torch_cuda_cache_flushes_in_order_when_initialized(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs gc.collect, synchronize, empty_cache, and ipc_collect in order when CUDA is initialized."""
    events: list[str] = []
    fake_cuda = SimpleNamespace(
        is_initialized=lambda: True,
        synchronize=lambda: events.append("synchronize"),
        empty_cache=lambda: events.append("empty_cache"),
        ipc_collect=lambda: events.append("ipc_collect"),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    monkeypatch.setattr(gc, "collect", lambda: events.append("gc") or 0)

    release_torch_cuda_cache()

    assert events == ["gc", "synchronize", "empty_cache", "ipc_collect"]


def test_pytest_configure_loads_deterministic_hypothesis_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit-test configuration activates the deterministic, database-free Hypothesis profile by default."""
    if os.environ.get("PIXI_ENVIRONMENT_NAME") != "dev":
        pytest.importorskip("hypothesis")
    from hypothesis import settings  # noqa: PLC0415

    monkeypatch.delenv("HYPOTHESIS_PROFILE", raising=False)
    previous_profile = settings.get_current_profile_name()
    try:
        pytest_configure()
        assert settings.get_current_profile_name() == "deterministic"
        assert settings.default.derandomize is True
        assert settings.default.deadline is None
        assert settings.default.database is None
    finally:
        settings.load_profile(previous_profile)


@pytest.mark.parametrize("env_name", ["default", "dev"])
def test_collection_without_hypothesis(
    env_name: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runtime collection skips property modules while dev requires Hypothesis."""
    shutil.copy(pathlib.Path(__file__).with_name("conftest.py"), tmp_path)
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "test_regular.py").write_text("def test_regular(): pass\n", encoding="utf-8")
    (nested / "test_example_properties.py").write_text(
        "import hypothesis\n\ndef test_property(): pass\n", encoding="utf-8"
    )

    monkeypatch.setenv("PIXI_ENVIRONMENT_NAME", env_name)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    script = textwrap.dedent(
        """
        import sys
        sys.modules["hypothesis"] = None
        import pytest
        raise SystemExit(pytest.main())
        """
    )
    result = subprocess.run(  # noqa: S603 -- fixed interpreter and script in an isolated test tree.
        [sys.executable, "-c", script, "--import-mode=importlib", "--collect-only", "-q"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if env_name == "dev":
        assert result.returncode != 0
        assert "hypothesis must be installed in the 'dev' Pixi environment" in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert "test_regular.py::test_regular" in result.stdout
        assert "_properties.py" not in result.stdout
