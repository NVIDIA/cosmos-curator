# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SemDeDup retention rule inside one cluster, on CPU tensors."""

import numpy as np
import numpy.typing as npt
import pytest
import torch

from cosmos_curator.next.recipes.video_dedup import semdedup
from cosmos_curator.next.recipes.video_dedup.contracts import duplicate_threshold

THRESHOLD = duplicate_threshold(0.01)


def _unit(vectors: npt.ArrayLike) -> npt.NDArray[np.float32]:
    array = np.asarray(vectors, dtype=np.float32)
    return np.asarray(array / np.linalg.norm(array, axis=1, keepdims=True), dtype=np.float32)


def _angled(degrees: float) -> npt.NDArray[np.float32]:
    """Return a 2-D unit vector at ``degrees``; cosines between such vectors follow their angle difference."""
    radians = np.deg2rad(degrees)
    return np.asarray([np.cos(radians), np.sin(radians)], dtype=np.float32)


def _reference(unit: npt.NDArray[np.float32]) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
    """Brute-force each row's maximum cosine to a strictly earlier row and its first maximal index."""
    similarity = unit @ unit.T
    best = np.full(len(unit), -np.inf, dtype=np.float32)
    index = np.full(len(unit), -1, dtype=np.int64)
    for row in range(1, len(unit)):
        index[row] = int(np.argmax(similarity[row, :row]))
        best[row] = similarity[row, index[row]]
    return best, index


def test_retention_order_is_farthest_first_then_clip_id() -> None:
    """Lower centroid similarity means farther from the centroid, which is retained first."""
    order = semdedup.retention_order(["d", "b", "a", "c"], np.asarray([0.9, 0.5, 0.9, 0.7], dtype=np.float32))
    assert order.tolist() == [1, 3, 2, 0]


def test_retention_order_rejects_misaligned_inputs() -> None:
    """A similarity per clip is required; anything else would order by another clip's key."""
    with pytest.raises(ValueError, match="one centroid similarity per clip"):
        semdedup.retention_order(["a", "b"], np.asarray([0.1], dtype=np.float32))


@pytest.mark.parametrize("tile", [1, 3, 7, 64, 4096])
def test_nearest_earlier_matches_brute_force_at_any_tile(tile: int) -> None:
    """Tiling changes only GEMM blocking, never which earlier row is nearest."""
    rng = np.random.default_rng(3)
    unit = _unit(rng.standard_normal((50, 16)))
    unit[30] = unit[4]  # an exact duplicate exercises the tie toward the earliest row
    expected_similarity, expected_index = _reference(unit)
    similarity, index = semdedup.nearest_earlier(torch.from_numpy(unit), tile=tile)
    assert index.tolist() == expected_index.tolist()
    np.testing.assert_allclose(similarity.numpy()[1:], expected_similarity[1:], rtol=0, atol=1e-6)
    assert similarity[0].item() == float("-inf")


def test_chain_counts_earlier_duplicates() -> None:
    """``c`` is near only the dropped ``b``; restricting candidates to survivors would keep it."""
    clip_ids = ["a", "b", "c"]
    vectors = np.stack([_angled(0), _angled(6), _angled(12)])
    # Retention order a, b, c: cos(a, b) = cos(b, c) = cos(6 degrees) > 0.99 > cos(12 degrees) = cos(a, c).
    verdicts = semdedup.dedup_cluster(
        clip_ids, vectors, np.asarray([0.1, 0.2, 0.3], dtype=np.float32), threshold=THRESHOLD, device="cpu"
    )
    assert verdicts.duplicate.tolist() == [False, True, True]
    assert verdicts.nearest_index.tolist() == [-1, 0, 1]
    assert np.isnan(verdicts.nearest_similarity[0])


def test_component_is_not_collapsed_to_one_survivor() -> None:
    """Two far-apart clips both survive although a later clip is near each of them."""
    clip_ids = ["a", "b", "c"]
    vectors = np.stack([_angled(0), _angled(15), _angled(7.5)])
    verdicts = semdedup.dedup_cluster(
        clip_ids, vectors, np.asarray([0.1, 0.2, 0.3], dtype=np.float32), threshold=THRESHOLD, device="cpu"
    )
    assert verdicts.duplicate.tolist() == [False, False, True]
    assert verdicts.nearest_index[2] in {0, 1}


def test_verdicts_follow_retention_order_not_input_order() -> None:
    """The clip farthest from the centroid survives wherever it sits in the input."""
    clip_ids = ["near-centroid", "far-from-centroid"]
    vectors = np.stack([_angled(0), _angled(1)])
    verdicts = semdedup.dedup_cluster(
        clip_ids, vectors, np.asarray([0.95, 0.40], dtype=np.float32), threshold=THRESHOLD, device="cpu"
    )
    assert verdicts.duplicate.tolist() == [True, False]
    assert verdicts.nearest_index.tolist() == [1, -1]


def test_threshold_is_strict() -> None:
    """A nearest similarity equal to the threshold is kept; one ulp above it is a duplicate."""
    clip_ids = ["a", "b"]
    vectors = np.stack([_angled(0), _angled(3)])
    similarity = np.asarray([0.1, 0.2], dtype=np.float32)
    score = semdedup.dedup_cluster(clip_ids, vectors, similarity, threshold=THRESHOLD, device="cpu").nearest_similarity
    at_score = semdedup.dedup_cluster(clip_ids, vectors, similarity, threshold=np.float32(score[1]), device="cpu")
    below = np.float32(np.nextafter(score[1], np.float32(-np.inf)))
    below_score = semdedup.dedup_cluster(clip_ids, vectors, similarity, threshold=below, device="cpu")
    assert at_score.duplicate.tolist() == [False, False]
    assert below_score.duplicate.tolist() == [False, True]


def test_identical_vectors_point_at_the_earliest_copy() -> None:
    """Exact ties resolve to the earliest clip in retention order."""
    vectors = np.stack([_angled(0)] * 3)
    verdicts = semdedup.dedup_cluster(
        ["c", "a", "b"], vectors, np.zeros(3, dtype=np.float32), threshold=THRESHOLD, device="cpu"
    )
    # Equal centroid similarity: clip_id orders a, b, c.
    assert verdicts.duplicate.tolist() == [True, False, True]
    assert verdicts.nearest_index.tolist() == [1, -1, 1]


def test_single_clip_cluster_has_no_nearest() -> None:
    """A cluster's first clip is never a duplicate and has no nearest clip."""
    verdicts = semdedup.dedup_cluster(
        ["a"], _unit([[1.0, 0.0]]), np.asarray([0.5], dtype=np.float32), threshold=THRESHOLD, device="cpu"
    )
    assert verdicts.duplicate.tolist() == [False]
    assert verdicts.nearest_index.tolist() == [-1]


def test_repeated_clip_id_is_rejected() -> None:
    """A repeated ID would make the tie-break and the reported neighbour ambiguous."""
    with pytest.raises(ValueError, match="unique within a cluster"):
        semdedup.dedup_cluster(
            ["a", "a"],
            _unit([[1.0, 0.0], [0.0, 1.0]]),
            np.zeros(2, dtype=np.float32),
            threshold=THRESHOLD,
            device="cpu",
        )


def test_tf32_setting_is_restored() -> None:
    """Scoring pins IEEE float32 GEMMs without leaking that choice into the worker."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        semdedup.dedup_cluster(
            ["a", "b"],
            _unit([[1.0, 0.0], [1.0, 0.1]]),
            np.zeros(2, dtype=np.float32),
            threshold=THRESHOLD,
            device="cpu",
        )
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize(
    ("rows", "expected"), [(0, 4096), (1, 4096), (10_000, 4096), (1_000_000, 256), (300_000_000, 1)]
)
def test_tile_rows_shrinks_with_cluster_size(rows: int, expected: int) -> None:
    """The tile is a power of two bounded by the cap and by the block budget."""
    assert semdedup.tile_rows(rows) == expected
