#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage a registry model's weights where the vnext recipes expect them.

Downloads exact registry revisions into ``NVCF_MODEL_CACHE_DIR`` and links verified weights into
the suite's model directory (by default ``/config/models``).

Needs ``NGC_NVCF_API_KEY`` and ``NGC_NVCF_ORG`` (see ``setup_ngc_model_download`` in common.sh)
and the ``model-download`` pixi environment.
"""
# ruff: noqa: T201

import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import shutil
import sys
import tempfile

from ngcbase.errors import ResourceNotFoundException

from cosmos_curator.core.cf.nvcf_model_manager import get_nvcf_download_manager
from cosmos_curator.core.utils.model.model_checksums import (
    ChecksumVerificationError,
    describe_verification_failure,
    verify_local_files,
)
from cosmos_curator.models.all_models import get_all_models

_MODELS_DIR = pathlib.Path("/config/models")
_COMPLETION_FILE = ".complete.json"
_T5_ENCODER = "pytorch_model.bin.reduced"
# These runtime configs are absent from the registry's file list and checksums.
_REQUIRES_CONFIG = frozenset(
    {
        "bge_small_en_v1_5",
        "cosmos_reason1",
        "cosmos3_nano",
        "cosmos_embed1_224p",
        "cosmos_embed1_336p",
        "cosmos_embed1_448p",
        "gpt2",
        "qwen2.5_lm",
        "qwen2.5_vl",
        "qwen3_5_27b",
        "qwen3_8_27b_fp8",
    }
)
# The real embedding tests already skip when these weights are absent.
_OPTIONAL_SUITE_MODELS = frozenset({"bge_small_en_v1_5", "dinov2_small"})
_SUITE_MODELS = {
    "default": (
        "aesthetic_scorer",
        "bge_small_en_v1_5",
        "clip_vit",
        "cosmos_reason1",
        "cosmos_reason2",
        "cosmos3_nano",
        "dinov2_small",
        "gpt2",
        "gpt_oss_20b",
        "qwen2.5_lm",
        "qwen2.5_vl",
        "qwen3_5_27b",
        "qwen3_8_27b_fp8",
        "t5_xxl",
        "transnetv2",
    ),
    "legacy-transformers": (
        "bert",
        "internvideo2_mm",
        "cosmos_embed1_224p",
        "cosmos_embed1_336p",
        "cosmos_embed1_448p",
    ),
    "style-transfer": ("cosmos3_nano",),
    "paddle-ocr": ("paddle_ocr_det", "paddle_ocr_rec"),
    # The split pipeline uses TransNetV2, InternVideo2 with BERT, and Qwen. Both shard paths encode captions with T5.
    "slurm-e2e": ("transnetv2", "internvideo2_mm", "bert", "qwen2.5_vl", "t5_xxl"),
}


def main() -> int:
    """Download required revisions and link them into the suite's model directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", help="Keys in cosmos_curator/configs/all_models.json.")
    parser.add_argument("--suite", choices=_SUITE_MODELS, action="append", default=[])
    parser.add_argument("--models-dir", type=pathlib.Path, default=_MODELS_DIR)
    args = parser.parse_args()

    variants = dict.fromkeys([*args.variants, *(key for suite in args.suite for key in _SUITE_MODELS[suite])])
    if not variants:
        parser.error("provide model variants or at least one --suite")
    cache_dir = pathlib.Path(os.environ["NVCF_MODEL_CACHE_DIR"]).resolve()
    for variant in variants:
        try:
            _stage_model(variant, cache_dir, args.models_dir)
        except ResourceNotFoundException:
            if variant not in _OPTIONAL_SUITE_MODELS or variant in args.variants:
                raise
            print(f"Optional weights for {variant} are not visible in NGC. Its tests may skip.")
    return 0


def _has_indexed_weights(root: pathlib.Path) -> bool:
    indexes = (*root.rglob("*.safetensors.index.json"), *root.rglob("pytorch_model.bin.index.json"))
    try:
        for index in indexes:
            weight_map = json.loads(index.read_text())["weight_map"]
            shards = {index.parent / name for name in weight_map.values()}
            if not shards or not all(shard.is_file() and shard.stat().st_size > 0 for shard in shards):
                return False
    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return False
    return True


def _is_complete(path: pathlib.Path, outputs: set[str], runtime_files: set[str]) -> bool:
    try:
        sizes = json.loads((path / _COMPLETION_FILE).read_text())
        return (
            isinstance(sizes, dict)
            and outputs <= sizes.keys()
            and all((path / name).is_file() and (path / name).stat().st_size > 0 for name in runtime_files)
            and all((path / name).is_file() and (path / name).stat().st_size == size for name, size in sizes.items())
            and _has_indexed_weights(path)
        )
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def _downloaded_model_root(downloaded: pathlib.Path, required: set[str]) -> pathlib.Path:
    """Find the directory containing the model, including any unchecked companion files."""
    if all((downloaded / name).is_file() for name in required):
        return downloaded

    anchor = pathlib.Path(min(required))
    roots = []
    for match in downloaded.rglob(anchor.name):
        if match.relative_to(downloaded).parts[-len(anchor.parts) :] != anchor.parts:
            continue
        root = match.parents[len(anchor.parts) - 1]
        if all((root / name).is_file() for name in required):
            roots.append(root)
    if len(roots) != 1:
        msg = f"Expected one model directory with required files {sorted(required)} in {downloaded}, found {len(roots)}"
        raise ValueError(msg)
    return roots[0]


def _download_revision(
    target: str, staged: pathlib.Path, required: set[str], checksums: dict[str, str], outputs: set[str]
) -> None:
    partial = staged.with_name(f".{staged.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir()
    try:
        manager = get_nvcf_download_manager(cache_dir=str(partial))
        manager.download_model(target, str(partial))
        downloaded = _downloaded_model_root(partial / target.replace(":", "_v", 1), required)
        mismatches = verify_local_files(downloaded, checksums)
        if mismatches:
            raise ChecksumVerificationError(describe_verification_failure(downloaded, mismatches))
        if _T5_ENCODER in outputs:
            from cosmos_curator.core.utils.model.model_utils import _reduce_t5_model_weights  # noqa: PLC0415

            # Generate from the verified full checkpoint within the locked, unpublished revision.
            (downloaded / _T5_ENCODER).unlink(missing_ok=True)
            _reduce_t5_model_weights(downloaded)
        sizes = {
            str(path.relative_to(downloaded)): path.stat().st_size for path in downloaded.rglob("*") if path.is_file()
        }
        sizes.pop(_COMPLETION_FILE, None)
        if any(sizes.get(name, 0) <= 0 for name in required | outputs) or not _has_indexed_weights(downloaded):
            msg = f"NGC revision {target} contains missing or empty model files"
            raise ValueError(msg)
        (downloaded / _COMPLETION_FILE).write_text(json.dumps(sizes, sort_keys=True))
        if staged.exists():
            shutil.rmtree(staged)
        downloaded.rename(staged)
    finally:
        shutil.rmtree(partial)


def _stage_model(variant: str, cache_dir: pathlib.Path, models_dir: pathlib.Path) -> None:
    entry = get_all_models()[variant]
    nvcf_model_id, version, model_id = entry["nvcf_model_id"], entry["version"], entry["model_id"]
    checksums = entry.get("sha256")
    if not isinstance(nvcf_model_id, str) or not isinstance(version, str) or not isinstance(model_id, str):
        msg = f"{variant} needs a model ID and a pinned NGC revision"
        raise TypeError(msg)
    if not isinstance(checksums, dict) or not checksums:
        msg = f"{variant} needs recorded checksums before it can use the shared model cache"
        raise ValueError(msg)
    link = models_dir / model_id
    if link.exists() and not link.is_symlink():
        msg = f"Refusing to replace an existing model directory: {link}"
        raise FileExistsError(msg)

    required = set(checksums) | set(entry.get("filelist") or [])
    outputs = required | {_T5_ENCODER} if variant == "t5_xxl" else required
    runtime_files = {"config.json"} if variant in _REQUIRES_CONFIG else set()
    identity = json.dumps((nvcf_model_id, version, checksums, sorted(outputs)), sort_keys=True)
    key = hashlib.sha256(identity.encode()).hexdigest()
    revisions = cache_dir / "revisions"
    revisions.mkdir(parents=True, exist_ok=True)
    staged = revisions / key
    with (revisions / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not _is_complete(staged, outputs, runtime_files):
            _download_revision(f"{nvcf_model_id}:{version}", staged, required | runtime_files, checksums, outputs)
            print(f"Cached {variant} at NGC revision {version}")
        else:
            print(f"Reusing cached {variant} at NGC revision {version}")

    link.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=link.parent) as temp_dir:
        temporary_link = pathlib.Path(temp_dir) / link.name
        temporary_link.symlink_to(staged, target_is_directory=True)
        temporary_link.replace(link)


if __name__ == "__main__":
    sys.exit(main())
