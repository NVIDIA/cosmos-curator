# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the CI model stager with an in-process stand-in for the NGC service."""

import hashlib
import json
import runpy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from cosmos_curator.core.cf import nvcf_model_manager
from cosmos_curator.core.utils.model import model_utils
from cosmos_curator.core.utils.model.model_checksums import ChecksumVerificationError
from cosmos_curator.models import all_models

_SCRIPT = Path(__file__).resolve().parents[1] / ".gitlab/scripts/stage_ngc_model.py"
_WEIGHTS = b"test weights"


@pytest.mark.parametrize("download_subdir", ["", "nested/download"])
def test_concurrent_jobs_share_verified_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, download_subdir: str
) -> None:
    """Concurrent cache misses publish once, and a new revision leaves the old job's link valid."""
    model = {
        "model_id": "test/model",
        "nvcf_model_id": "registry-model",
        "version": "first",
        "sha256": {"weights.bin": hashlib.sha256(_WEIGHTS).hexdigest()},
        "filelist": None,
    }
    downloads: list[str] = []
    damaged = False

    class Registry:
        def download_model(self, target: str, dest: str) -> None:
            downloads.append(target)
            path = Path(dest) / target.replace(":", "_v") / download_subdir
            (path / "tokenizer").mkdir(parents=True)
            (path / "weights.bin").write_bytes(b"bad weights" if damaged else _WEIGHTS)
            (path / "tokenizer/vocab.txt").write_bytes(b"test vocab")
            (path / "config.json").write_text("{}")
            (path / "other.safetensors").write_bytes(b"another shard")
            (path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"other": "other.safetensors"}})
            )

    monkeypatch.setattr(nvcf_model_manager, "get_nvcf_download_manager", lambda **_: Registry())
    variant = "qwen3_8_27b_fp8"
    monkeypatch.setattr(all_models, "get_all_models", lambda: {variant: model})
    script = runpy.run_path(str(_SCRIPT))
    stage = script["_stage_model"]
    cache = tmp_path / "cache"
    barrier = Barrier(2)

    def run_job(name: str) -> Path:
        view = tmp_path / name
        barrier.wait(timeout=5)
        stage(variant, cache, view)
        return view / "test/model"

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(run_job, ("job-one", "job-two"))

    assert downloads == ["registry-model:first"]
    assert first.resolve() == second.resolve()
    assert (first / "weights.bin").read_bytes() == _WEIGHTS
    assert (first / "tokenizer/vocab.txt").read_bytes() == b"test vocab"
    assert (first / "config.json").read_text() == "{}"
    assert (first / "other.safetensors").read_bytes() == b"another shard"

    model["version"] = "second"
    damaged = True
    next_view = tmp_path / "next-job"
    with pytest.raises(ChecksumVerificationError):
        stage(variant, cache, next_view)
    assert not (next_view / "test/model").exists()

    damaged = False
    stage(variant, cache, next_view)
    next_model = next_view / "test/model"
    # Older markers only recorded registered files. Keep complete old entries warm.
    (next_model / ".complete.json").write_text(json.dumps({"weights.bin": len(_WEIGHTS)}))
    stage(variant, cache, tmp_path / "warm-job")
    assert downloads == ["registry-model:first", "registry-model:second", "registry-model:second"]
    assert next_model.resolve() != first.resolve()
    assert (first / "weights.bin").read_bytes() == _WEIGHTS

    (next_model / "other.safetensors").unlink()
    stage(variant, cache, tmp_path / "repair-shard")
    assert len(downloads) == 4
    assert (next_model / "other.safetensors").is_file()

    (next_model / ".complete.json").write_text(json.dumps({"weights.bin": len(_WEIGHTS)}))
    (next_model / "config.json").unlink()
    stage(variant, cache, tmp_path / "repair-config")
    assert len(downloads) == 5
    assert (next_model / "config.json").is_file()


def test_t5_encoder_is_prepared_once_from_verified_ngc_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both jobs see the derived encoder checkpoint, with one registry download and reduction."""
    model = {
        "model_id": "test/t5",
        "nvcf_model_id": "registry-t5",
        "version": "first",
        "sha256": {"pytorch_model.bin": hashlib.sha256(_WEIGHTS).hexdigest()},
    }
    downloads: list[str] = []
    reductions: list[Path] = []

    class Registry:
        def download_model(self, target: str, dest: str) -> None:
            downloads.append(target)
            path = Path(dest) / target.replace(":", "_v")
            path.mkdir()
            (path / "pytorch_model.bin").write_bytes(_WEIGHTS)

    def reduce(path: Path) -> None:
        reductions.append(path)
        assert (path / "pytorch_model.bin").read_bytes() == _WEIGHTS
        (path / "pytorch_model.bin.reduced").write_bytes(b"encoder")

    monkeypatch.setattr(nvcf_model_manager, "get_nvcf_download_manager", lambda **_: Registry())
    monkeypatch.setattr(all_models, "get_all_models", lambda: {"t5_xxl": model})
    monkeypatch.setattr(model_utils, "_reduce_t5_model_weights", reduce)
    stage = runpy.run_path(str(_SCRIPT))["_stage_model"]

    for view in (tmp_path / "first", tmp_path / "second"):
        stage("t5_xxl", tmp_path / "cache", view)
        assert (view / "test/t5/pytorch_model.bin.reduced").read_bytes() == b"encoder"
    assert downloads == ["registry-t5:first"]
    assert len(reductions) == 1
