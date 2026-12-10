# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for global pytest CUDA cache teardown in tests/conftest.py."""

import gc
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.conftest import release_torch_cuda_cache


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
