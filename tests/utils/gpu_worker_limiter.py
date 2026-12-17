# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Pytest plugin to limit xdist workers to available GPU count for GPU test runs."""

import importlib
import os
from collections.abc import Generator

import pytest
from loguru import logger

# Known CPU-only suite marker filters. Keep the GPU cap for any other parallel
# run instead of parsing pytest marker expressions.
_CPU_ONLY_MARKER_EXPRS = frozenset(
    {
        "not env and not integration and not otel_collector and not helm",
        "not env",
        "integration",
        "helm",
        "otel_collector",
    }
)


def _is_cpu_only_marker_expr(expr: str) -> bool:
    """Return True when the marker filter is a known CPU-only suite filter."""
    return " ".join(expr.split()) in _CPU_ONLY_MARKER_EXPRS


def _get_available_gpus() -> int:
    """Get the number of available GPUs using pynvml (no CUDA initialization)."""
    try:
        pynvml = importlib.import_module("pynvml")
    except ImportError:
        logger.debug("pynvml not installed; GPU worker limiting disabled")
        return 0

    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        return int(pynvml.nvmlDeviceGetCount())
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"NVML unavailable ({type(exc).__name__}: {exc}); GPU worker limiting disabled")
        return 0
    finally:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                logger.debug("nvmlShutdown failed, continuing")


@pytest.hookimpl(wrapper=True)
def pytest_cmdline_main(config: pytest.Config) -> Generator[None, int | None, int | None]:
    """Set the GPU limit before xdist resolves the requested worker count."""
    options = config.option
    if (
        config.getoption("numprocesses", default=None)
        and not os.environ.get("PYTEST_XDIST_WORKER")
        and not _is_cpu_only_marker_expr(options.markexpr or "")
    ):
        num_gpus = _get_available_gpus()
        if num_gpus > 0:
            options.maxprocesses = min(options.maxprocesses or num_gpus, num_gpus)
    return (yield)
