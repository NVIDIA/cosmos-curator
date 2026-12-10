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
"""Global pytest configuration."""

import gc
import os
import pathlib
import sys
from collections.abc import Iterator

import pytest

# Memray report readers may use debuginfod for native symbol lookup when
# this is inherited from the host, which can make profiling tests hang.
os.environ["DEBUGINFOD_URLS"] = ""


def release_torch_cuda_cache() -> None:
    """Return unused PyTorch CUDA caching-allocator blocks to the driver.

    No-op unless ``torch`` is already imported and CUDA has been initialized in
    this process, so CPU tests never import torch or initialize a CUDA context.
    """
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    is_initialized = getattr(cuda, "is_initialized", None)
    if callable(is_initialized) and is_initialized() is True:
        gc.collect()
        cuda.synchronize()
        cuda.empty_cache()
        cuda.ipc_collect()


@pytest.fixture(autouse=True)
def _release_cuda_cache_after_test() -> Iterator[None]:
    """Flush PyTorch's CUDA cache between tests sharing a pytest worker.

    GPU tests share long-lived pytest-xdist workers across modules. Without
    flushing the caching allocator after each test, an in-process PyTorch test
    (such as fp32 T5-XXL) retains gigabytes that child processes like vLLM's
    EngineCore cannot reclaim and that trip ``gpu_stage_startup`` free-memory
    checks.
    """
    yield
    release_torch_cuda_cache()


@pytest.fixture(scope="session")
def repo_root(pytestconfig: pytest.Config) -> pathlib.Path:
    """Return the checkout root, to pin the working directory of a spawned interpreter.

    Owned here rather than restated per test file because every import-purity
    probe depends on the same non-obvious asymmetry: ``python -c`` puts the
    child's working directory first on its ``sys.path``, while ``pythonpath = .``
    in ``pytest.ini`` anchors only the PARENT to the rootdir. A child left on an
    inherited working directory therefore resolves ``cosmos_curator`` to whatever
    copy that directory exposes - an installed one, in a checkout-plus-install
    environment - so a probe that does not pass this as ``cwd`` can report on
    code nobody edited.
    """
    return pytestconfig.rootpath
