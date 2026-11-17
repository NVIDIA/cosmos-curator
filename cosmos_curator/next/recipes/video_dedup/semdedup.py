# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SemDeDup inside one cluster: retention order and each clip's nearest strictly earlier clip.

THE RULE (SemDeDup, Abbas et al. 2023, https://arxiv.org/abs/2303.09540). Order a cluster's clips
farthest from its centroid first, with ``clip_id`` breaking ties. A clip is a duplicate exactly when
its maximum cosine similarity to any strictly earlier clip exceeds ``1 - eps``. Earlier clips that
are themselves duplicates still count: given a chain ``a -> b -> c`` where only adjacent pairs are
near, ``c`` is dropped because of the dropped ``b``. Restricting candidates to survivors would be a
greedy independent set and keep ``c``; merging connected components would keep one clip per
component however wide. Farthest-first keeps a group's least prototypical clip, the paper's choice.

Because the order depends only on the clustering, each clip's maximum (``nearest_similarity``) is
independent of ``eps``: the verdict at any threshold is ``nearest_similarity > float32(1 - eps)``.

The similarity is a float32 GEMM with TF32 disabled, computed in row tiles over the lower triangle
so a cluster never materializes its ``n x n`` matrix. The tile depends only on the cluster's row
count, never on free device memory. Another blocking or GEMM library can sum each dot product in a
different order, moving a cosine by float32 rounding, on the order of 1e-6 at 768 dimensions, so only
a score that close to the threshold can change verdict. The kernel takes torch tensors on either
device, so the GPU stage and CPU tests run the same code.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import torch

# Rows scored per similarity block, and the bytes one (tile, rows) float32 block may use. Large
# clusters get smaller tiles, so peak memory is the cluster's vectors plus about one block.
_TILE_ROWS_CAP = 4096
_BLOCK_BYTES = 1 << 30
_FLOAT32_BYTES = 4


def retention_order(clip_ids: Sequence[str], centroid_similarity: npt.NDArray[np.float32]) -> npt.NDArray[np.intp]:
    """Order a cluster farthest from its centroid first, then by ``clip_id``; return the permutation."""
    similarity = np.asarray(centroid_similarity, dtype=np.float32)
    if similarity.ndim != 1 or similarity.shape[0] != len(clip_ids):
        msg = f"Expected one centroid similarity per clip, got {similarity.shape} for {len(clip_ids)} clips"
        raise ValueError(msg)
    if not len(clip_ids):
        return np.empty(0, dtype=np.intp)
    # np.lexsort's last key is primary.
    return np.asarray(np.lexsort((np.asarray(clip_ids, dtype=np.str_), similarity)), dtype=np.intp)


def tile_rows(rows: int) -> int:
    """Return the power-of-two query tile whose ``(tile, rows)`` similarity block fits the block budget."""
    fit = max(1, _BLOCK_BYTES // (_FLOAT32_BYTES * max(rows, 1)))
    return min(_TILE_ROWS_CAP, 1 << (fit.bit_length() - 1))


@contextmanager
def _ieee_float32_matmul() -> Iterator[None]:
    """Disable TF32 for float32 GEMMs while scoring, restoring the caller's setting afterwards."""
    import torch  # noqa: PLC0415 -- torch is needed only where clusters are scored

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def nearest_earlier(unit: "torch.Tensor", *, tile: int) -> tuple["torch.Tensor", "torch.Tensor"]:
    """For unit rows in retention order, return each row's maximum cosine to a strictly earlier row and its index.

    Row 0 has no earlier row and returns ``(-inf, -1)``. Ties resolve to the earliest row,
    because ``torch.max`` returns the first maximal index.
    """
    import torch  # noqa: PLC0415

    if tile < 1:
        msg = f"tile must be positive, got {tile}"
        raise ValueError(msg)
    rows = int(unit.shape[0])
    similarity = torch.full((rows,), float("-inf"), dtype=torch.float32, device=unit.device)
    index = torch.full((rows,), -1, dtype=torch.int64, device=unit.device)
    for start in range(0, rows, tile):
        stop = min(start + tile, rows)
        # Later rows never precede a row of this block, so only columns before ``stop`` are scored.
        block = unit[start:stop] @ unit[:stop].T
        # Columns before ``start`` precede every row of the block; mask the diagonal square's i >= j.
        not_earlier = torch.ones((stop - start, stop - start), dtype=torch.bool, device=unit.device).triu()
        block[:, start:stop].masked_fill_(not_earlier, float("-inf"))
        values, indices = block.max(dim=1)
        similarity[start:stop] = values
        index[start:stop] = indices
        del block, not_earlier
    index[torch.isneginf(similarity)] = -1
    return similarity, index


@dataclass(frozen=True)
class ClusterVerdicts:
    """One cluster's results in input order.

    Attributes:
        nearest_similarity: Maximum cosine to any earlier clip; NaN for the cluster's first clip.
        nearest_index: Input position of the clip attaining it; -1 for the first clip.
        duplicate: Whether ``nearest_similarity`` exceeds the threshold.

    """

    nearest_similarity: npt.NDArray[np.float32]
    nearest_index: npt.NDArray[np.int64]
    duplicate: npt.NDArray[np.bool_]


def dedup_cluster(
    clip_ids: Sequence[str],
    vectors: npt.NDArray[np.float32],
    centroid_similarity: npt.NDArray[np.float32],
    *,
    threshold: np.float32,
    device: str,
) -> ClusterVerdicts:
    """Apply the retention rule to one cluster of unit vectors on ``device``.

    Raises:
        ValueError: If inputs are not parallel, clip IDs repeat, or vectors are not an ``(n, d)`` matrix.

    """
    import torch  # noqa: PLC0415

    rows = len(clip_ids)
    if vectors.ndim != 2 or vectors.shape[0] != rows:  # noqa: PLR2004 -- a matrix has two dimensions
        msg = f"Expected an ({rows}, d) vector matrix, got {vectors.shape}"
        raise ValueError(msg)
    if len(set(clip_ids)) != rows:
        # Retention breaks ties by clip_id and reports neighbours by it; a repeat would be ambiguous.
        msg = "clip_id values must be unique within a cluster"
        raise ValueError(msg)
    order = retention_order(clip_ids, centroid_similarity)
    with _ieee_float32_matmul(), torch.inference_mode():
        unit = torch.from_numpy(np.ascontiguousarray(vectors[order], dtype=np.float32)).to(device)
        ordered_similarity, ordered_index = nearest_earlier(unit, tile=tile_rows(rows))
        ordered_similarity_np = ordered_similarity.cpu().numpy()
        ordered_index_np = ordered_index.cpu().numpy()
    has_earlier = ordered_index_np >= 0
    nearest_similarity = np.full(rows, np.nan, dtype=np.float32)
    nearest_index = np.full(rows, -1, dtype=np.int64)
    duplicate = np.zeros(rows, dtype=np.bool_)
    positions = order[has_earlier]
    nearest_similarity[positions] = ordered_similarity_np[has_earlier]
    nearest_index[positions] = order[ordered_index_np[has_earlier]]
    duplicate[positions] = ordered_similarity_np[has_earlier] > threshold
    return ClusterVerdicts(nearest_similarity=nearest_similarity, nearest_index=nearest_index, duplicate=duplicate)
