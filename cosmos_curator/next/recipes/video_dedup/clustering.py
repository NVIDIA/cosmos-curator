# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spherical e-means centroids, the uniform sample they are fit on, and nearest-centroid assignment.

The clusters are a computational partition: they bound each all-pairs comparison, and SemDeDup
only compares clips that share one. e-means (``faiss.contrib.e_means``) trains the centroids on a
seeded uniform sample, because one device must hold the sample while the corpus may not fit. Every
clip is then assigned to its nearest final unit centroid, rather than by e-means' last-pass labels,
with near-ties re-ranked in float64, so identical vectors share a cluster however they were batched
and the partition does not depend on the device that trained it. Cluster IDs carry no meaning across
runs.

On a GPU the sample trains in BF16, which is lossless for Cosmos-Embed1's BF16 model outputs before
normalization, on e-means' Triton kernels; on a CPU it trains in float32 on its PyTorch ones. CPU
training is bitwise deterministic for a given seed and sample. GPU kernels accumulate with atomics,
so repeated GPU fits agree only to float rounding, which can move a clip lying on a cluster boundary.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

# Rows scored against every centroid at once during assignment, bounding a (rows, k) float32 block.
_ASSIGN_CHUNK_ROWS = 1024
# Fewer sampled clips per centroid than this leaves centroids fit on noise; faiss warns at the same point.
MIN_POINTS_PER_CENTROID = 39


def cluster_count(eligible_rows: int, mean_cluster_rows: int) -> int:
    """Return the requested ``k``: enough clusters for the target mean size, and at least one."""
    return max(1, math.ceil(eligible_rows / mean_cluster_rows))


def allocate_sample(claimed: Mapping[int, int], *, sample_rows: int, seed: int) -> dict[int, int]:
    """Split a uniform sample of exactly ``min(claimed clips, sample_rows)`` clips across fragments.

    A multivariate hypergeometric draw over the fragments' claimed counts, in fragment ID order, is
    the split a uniform draw without replacement from the whole table makes. The sample is never
    empty while any clip is claimed, and depends only on the seed and the counts.
    """
    fragment_ids = sorted(claimed)
    counts = np.asarray([claimed[fragment_id] for fragment_id in fragment_ids], dtype=np.int64)
    if int(counts.sum()) <= sample_rows:
        return dict(zip(fragment_ids, counts.tolist(), strict=True))
    drawn = np.random.default_rng(seed).multivariate_hypergeometric(counts, sample_rows)
    return dict(zip(fragment_ids, drawn.tolist(), strict=True))


def sample_offsets(claimed: npt.NDArray[np.bool_], *, rows: int, seed: int, fragment_id: int) -> npt.NDArray[np.int64]:
    """Draw exactly ``rows`` of a fragment's claimed row offsets, uniformly and in ascending order.

    The generator is keyed by ``(seed, fragment_id)``, so a fragment's draw is the same however
    fragments are scheduled.

    Raises:
        ValueError: If the fragment holds fewer claimed clips than its allocation.

    """
    candidates = np.flatnonzero(claimed).astype(np.int64)
    if rows > len(candidates):
        msg = f"Fragment {fragment_id} holds {len(candidates)} claimed clip(s), fewer than its {rows} sampled"
        raise ValueError(msg)
    if rows == len(candidates):
        return candidates
    return np.sort(np.random.default_rng([seed, fragment_id]).choice(candidates, size=rows, replace=False))


def unit_rows(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """L2-normalize float32 rows.

    Raises:
        ValueError: If a vector is non-finite or zero. Video-embed only publishes finite unit
            vectors for successful clips, so either means the input violates its contract.

    """
    if not np.isfinite(vectors).all():
        msg = "Successful video embeddings must be finite"
        raise ValueError(msg)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms == 0).any():
        msg = "Successful video embeddings must be non-zero"
        raise ValueError(msg)
    return np.asarray(vectors / norms, dtype=np.float32)


@dataclass(frozen=True)
class Centroids:
    """A trained basis and how it was trained.

    Attributes:
        vectors: ``(k, d)`` float32 unit centroids. Dead (zero) centroids are dropped, so ``k``
            can be below the requested count, but it is at least one.
        requested: The ``k`` the run asked for, before clamping to the sample size.
        sample_rows: Clips the fit trained on.
        assignment_backend: The e-means kernels used: ``triton`` on a GPU, ``native`` on a CPU.
        revived: Dead clusters e-means revived by splitting busy ones.

    """

    vectors: npt.NDArray[np.float32]
    requested: int
    sample_rows: int
    assignment_backend: str
    revived: int


def fit_centroids(sample: npt.NDArray[np.float32], *, clusters: int, epochs: int, seed: int, device: str) -> Centroids:
    """Train spherical e-means on unit ``sample`` rows, clamping ``k`` to the sample size.

    Raises:
        ValueError: If the sample is empty.

    """
    import torch  # noqa: PLC0415 -- the fit task alone needs torch and faiss
    from faiss.contrib.e_means import Emeans  # type: ignore[import-untyped]  # noqa: PLC0415

    rows, dimension = sample.shape
    if rows == 0:
        msg = "The fit sample is empty; raise clustering.fit_sample_rows"
        raise ValueError(msg)
    k = min(clusters, rows)
    # A writable copy: Arrow-backed arrays are read-only, which torch tensors cannot express.
    x = torch.from_numpy(np.array(sample, dtype=np.float32, order="C"))
    if device == "cuda":
        x = x.to(torch.bfloat16).cuda()
    # e-means' automatic choice for BF16 on SM90 (H100, H200) is its CuTe kernels, which require
    # nvidia-cutlass-dsl==4.7.1 exactly; vLLM pins 4.8.0 in the same environment, and e-means
    # raises rather than fall back. Triton is already its choice on every other GPU from A100 on.
    backend = "triton" if device == "cuda" else "native"
    model = Emeans(dimension, k, nepochs=epochs, seed=seed, spherical=True, assignment_backend=backend)
    trained, _ = model.train(x)
    centroids = trained.float().cpu().numpy()
    norms = np.linalg.norm(centroids, axis=1)
    live = centroids[norms > 0] / norms[norms > 0, None]
    if not len(live):
        # Members that cancel exactly, as one cluster over clips v and -v does, leave no centroid. No
        # direction is then more central than another, so the first sampled clip serves as the only one.
        live = np.array(sample[:1], dtype=np.float32)
    return Centroids(
        vectors=np.ascontiguousarray(live, dtype=np.float32),
        requested=clusters,
        sample_rows=rows,
        assignment_backend=str(model.recipe["assignment_backend"]),
        revived=int(model.n_splits),
    )


def _rounding_margin(dimension: int) -> float:
    """Bound how far apart a float32 GEMM can rank two centroids that are exactly tied.

    For unit vectors, one float32 dot product of width ``d`` errs by at most about ``d * 2**-24``
    in any summation order, so two scores err relative to each other by at most ``d * 2**-23``.
    The margin doubles that, leaving a float64 re-ranking a gap far above its own rounding.
    """
    return 2.0 * dimension * float(np.finfo(np.float32).eps)


def assign_clusters(
    unit: npt.NDArray[np.float32], centroids: npt.NDArray[np.float32]
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]:
    """Return each unit row's nearest centroid and its cosine; ties go to the lowest cluster ID.

    A float32 GEMM ranks the centroids, but its rounding depends on a row's position in its block.
    Rows whose best centroids are within that rounding of each other are re-ranked in float64, and
    every returned cosine, which orders retention, is recomputed per row in float64 and rounded. A
    clip's cluster and key therefore do not depend on how the read batched it, so identical clips
    share a cluster and tie on ``clip_id``.
    """
    rows, dimension = unit.shape
    labels = np.empty(rows, dtype=np.int32)
    similarity = np.empty(rows, dtype=np.float32)
    margin = _rounding_margin(dimension)
    for start in range(0, rows, _ASSIGN_CHUNK_ROWS):
        stop = min(start + _ASSIGN_CHUNK_ROWS, rows)
        block = unit[start:stop]
        scores = block @ centroids.T
        best = np.argmax(scores, axis=1)
        # Every centroid the exact argmax could be lies within the margin of the float32 best.
        near = scores >= (scores[np.arange(stop - start), best] - margin)[:, None]
        for row in np.flatnonzero(near.sum(axis=1) > 1):
            candidates = np.flatnonzero(near[row])
            exact = np.einsum("ij,j->i", centroids[candidates].astype(np.float64), block[row].astype(np.float64))
            best[row] = candidates[int(np.argmax(exact))]
        labels[start:stop] = best
        similarity[start:stop] = np.einsum("ij,ij->i", block.astype(np.float64), centroids[best].astype(np.float64))
    return labels, similarity
