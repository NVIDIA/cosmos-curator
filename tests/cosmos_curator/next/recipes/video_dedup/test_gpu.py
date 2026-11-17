# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CUDA paths: per-cluster similarity, the e-means fit, and the whole recipe on one GPU."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.next.recipes.video_dedup import clustering, semdedup
from cosmos_curator.next.recipes.video_dedup.contracts import duplicate_threshold
from tests.cosmos_curator.next.recipes.video_dedup.conftest import (
    assert_corpus_results,
    build_corpus,
    dedup_config,
    results_by_id,
    write_clips,
)

pytestmark = pytest.mark.env("default")


def _require_cuda() -> None:
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        pytest.skip("Requires a GPU")


def _unit(rows: npt.ArrayLike) -> npt.NDArray[np.float32]:
    array = np.asarray(rows, dtype=np.float32)
    return np.asarray(array / np.linalg.norm(array, axis=1, keepdims=True), dtype=np.float32)


def test_cuda_kernel_matches_cpu() -> None:
    """The GPU applies the same rule: same neighbours and verdicts, cosines equal within float32 rounding."""
    _require_cuda()
    rng = np.random.default_rng(11)
    centers = _unit(rng.standard_normal((40, 768)))
    # Copies sit near 0.997 cosine of each other, above the 0.99 threshold.
    vectors = _unit(np.repeat(centers, 50, axis=0) + 0.002 * rng.standard_normal((2_000, 768)))
    clip_ids = [f"clip-{index:05d}" for index in range(len(vectors))]
    centroid_similarity = rng.random(len(vectors)).astype(np.float32)
    threshold = duplicate_threshold(0.01)
    on_cpu = semdedup.dedup_cluster(clip_ids, vectors, centroid_similarity, threshold=threshold, device="cpu")
    on_gpu = semdedup.dedup_cluster(clip_ids, vectors, centroid_similarity, threshold=threshold, device="cuda")
    np.testing.assert_allclose(on_gpu.nearest_similarity, on_cpu.nearest_similarity, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(on_gpu.duplicate, on_cpu.duplicate)
    # Near-identical copies can tie for nearest within float32 rounding, which the devices round
    # differently; any neighbour either picks must be strictly earlier and equally near.
    rank = np.empty(len(vectors), dtype=np.int64)
    rank[semdedup.retention_order(clip_ids, centroid_similarity)] = np.arange(len(vectors))
    for row in np.flatnonzero(on_gpu.nearest_index != on_cpu.nearest_index):
        cpu_pick, gpu_pick = on_cpu.nearest_index[row], on_gpu.nearest_index[row]
        assert rank[gpu_pick] < rank[row]
        assert abs(float(vectors[row] @ vectors[gpu_pick]) - float(vectors[row] @ vectors[cpu_pick])) < 1e-5
    assert on_gpu.duplicate.sum() == len(vectors) - len(centers)


def test_emeans_fits_on_gpu() -> None:
    """The BF16 GPU fit recovers well-separated blobs with unit float32 centroids.

    Atomic accumulation makes repeated GPU fits agree to float rounding rather than bitwise.
    """
    _require_cuda()
    rng = np.random.default_rng(12)
    centers = _unit(rng.standard_normal((8, 768)))
    labels = rng.integers(0, 8, 20_000)
    sample = _unit(centers[labels] + 0.02 * rng.standard_normal((20_000, 768)))
    fit = clustering.fit_centroids(sample, clusters=8, epochs=5, seed=3, device="cuda")
    again = clustering.fit_centroids(sample, clusters=8, epochs=5, seed=3, device="cuda")
    np.testing.assert_allclose(fit.vectors, again.vectors, rtol=0, atol=1e-6)
    assert fit.vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(fit.vectors, axis=1), 1.0, atol=1e-5)
    assigned, _ = clustering.assign_clusters(sample, fit.vectors)
    assert len(set(zip(labels.tolist(), assigned.tolist(), strict=True))) == 8
    assert fit.assignment_backend == "triton"


def test_full_recipe_on_gpu(tmp_path: Path) -> None:
    """Run the fit task and per-cluster groups on a GPU through Ray, then publish once."""
    import lance  # noqa: PLC0415 -- runtime-only dependencies
    import ray  # noqa: PLC0415

    from cosmos_curator.next.recipes.video_dedup.contracts import resolve_contract  # noqa: PLC0415
    from cosmos_curator.next.recipes.video_dedup.pipeline import run_config  # noqa: PLC0415

    _require_cuda()
    config = dedup_config(tmp_path, "execution.device=cuda")
    corpus = build_corpus(resolve_contract(config).embedding)
    written = write_clips(config, corpus.rows, rows_per_fragment=37)
    try:
        ray.init(
            address="local",
            num_cpus=6,
            num_gpus=1,
            include_dashboard=False,
            log_to_driver=False,
            object_store_memory=256 * 1024**2,
        )
        summary = run_config(config)
        assert_corpus_results(corpus, results_by_id(config))
        assert summary["duplicate_rows"] == sum(len(group) - 1 for group in corpus.groups)
        assert lance.dataset(config.input.clips_lance_uri).version == written.version + 2
    finally:
        ray.shutdown()
