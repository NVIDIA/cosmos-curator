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
"""Unit tests for the GPU xdist worker limiter pytest plugin."""

import configparser
import shlex
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.utils import gpu_worker_limiter

pytest_plugins = ["pytester"]

_PYTEST_INI = Path(__file__).resolve().parents[2] / "pytest.ini"


def _repo_default_markexpr() -> str:
    parser = configparser.ConfigParser()
    parser.read(_PYTEST_INI)
    tokens = shlex.split(parser["pytest"]["addopts"])
    return tokens[tokens.index("-m") + 1]


@pytest.fixture
def xdist(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> pytest.Pytester:
    """Isolate the limiter and xdist from the running test suite."""
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("PYTEST_XDIST_AUTO_NUM_WORKERS", "6")
    pytester.plugins.extend(["xdist.plugin", gpu_worker_limiter])
    pytester.makeini(f"[pytest]\naddopts = -m {shlex.quote(_repo_default_markexpr())}")
    return pytester


def _worker_count(xdist: pytest.Pytester, *args: str) -> int:
    """Let xdist configure worker transports without starting subprocesses."""
    # Leave full-process garbage collection to the outer pytest session.
    config = xdist.parseconfig("--collect-only", "-p", "no:terminal", "-p", "no:unraisableexception", *args)
    assert config.hook.pytest_cmdline_main(config=config) == pytest.ExitCode.NO_TESTS_COLLECTED
    return len(config.option.tx)


@pytest.mark.parametrize(
    ("expr", "cpu_only"),
    [
        (_repo_default_markexpr(), True),
        ("  not   env  ", True),
        ("integration", True),
        ("helm", True),
        ("otel_collector", True),
        ("", False),
        ("env", False),
        ("env or not env", False),
        ("env or (integration and not env)", False),
        ("not integration", False),
        ("parametrize", False),
        ("env and not env(name='legacy-transformers')", False),
        ("not env and not slow", False),
    ],
)
def test_is_cpu_only_marker_expr(expr: str, *, cpu_only: bool) -> None:
    """Skip NVML only for known CPU-only suite filters; keep the cap otherwise."""
    assert gpu_worker_limiter._is_cpu_only_marker_expr(expr) is cpu_only


def test_cpu_runs_skip_nvml(xdist: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    """The default CPU suite keeps its requested workers without probing GPUs."""
    monkeypatch.setattr(gpu_worker_limiter, "_get_available_gpus", Mock(side_effect=AssertionError))
    assert _worker_count(xdist, "-n", "4") == 4


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["-n", "4"], 2),
        (["-n", "auto"], 2),
        (["-n", "auto", "--maxprocesses=1"], 1),
        (["-n1"], 1),
    ],
)
def test_gpu_worker_limit(
    xdist: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    expected: int,
) -> None:
    """Cap the effective worker count after pytest merges environment and CLI options."""
    monkeypatch.setenv("PYTEST_ADDOPTS", "-m env -n 1")
    monkeypatch.setattr(gpu_worker_limiter, "_get_available_gpus", lambda: 2)
    assert _worker_count(xdist, *args) == expected


def test_xdist_worker_processes_skip_limiting(xdist: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    """Worker subprocesses do not re-query NVML."""
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.setattr(gpu_worker_limiter, "_get_available_gpus", Mock(side_effect=AssertionError))
    assert _worker_count(xdist, "-m", "env", "-n4") == 4


def test_missing_nvml_returns_zero_without_calling_shutdown(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """When nvmlInit fails on CPU hosts, return 0 cleanly without shutting down NVML."""
    pynvml = Mock()
    pynvml.nvmlInit.side_effect = RuntimeError("NVML Shared Library Not Found")
    monkeypatch.setitem(sys.modules, "pynvml", pynvml)
    sink = gpu_worker_limiter.logger.add(sys.stderr, level="DEBUG")
    try:
        assert gpu_worker_limiter._get_available_gpus() == 0
    finally:
        gpu_worker_limiter.logger.remove(sink)
    pynvml.nvmlShutdown.assert_not_called()
    assert "NVML unavailable" in capfd.readouterr().err
