# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cluster sizing, the fit sample, CPU e-means centroids, and exact nearest-centroid assignment."""

import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.next.recipes.video_dedup import clustering


def _unit(rows: npt.ArrayLike) -> npt.NDArray[np.float32]:
    array = np.asarray(rows, dtype=np.float32)
    return np.asarray(array / np.linalg.norm(array, axis=1, keepdims=True), dtype=np.float32)


@pytest.mark.parametrize(
    ("eligible", "mean", "expected"), [(0, 10, 1), (1, 10, 1), (10, 10, 1), (11, 10, 2), (1_000_000, 10_000, 100)]
)
def test_cluster_count(eligible: int, mean: int, expected: int) -> None:
    """``k`` covers the target mean size and is never zero."""
    assert clustering.cluster_count(eligible, mean) == expected


def test_allocation_takes_small_tables_whole() -> None:
    """A table with no more claimed clips than the sample is used entirely."""
    claimed = {4: 3, 1: 0, 7: 5}
    assert clustering.allocate_sample(claimed, sample_rows=8, seed=0) == {1: 0, 4: 3, 7: 5}


@pytest.mark.parametrize("sample_rows", [1, 2, 37, 999])
def test_allocation_draws_exactly_the_sample_size(sample_rows: int) -> None:
    """A partial sample has exactly the requested size, so it is never empty, and is seeded."""
    claimed = dict(enumerate([0, 1, 400, 3, 900, 50]))
    allocation = clustering.allocate_sample(claimed, sample_rows=sample_rows, seed=5)
    assert sum(allocation.values()) == sample_rows
    assert all(0 <= allocation[fragment_id] <= count for fragment_id, count in claimed.items())
    assert allocation == clustering.allocate_sample(claimed, sample_rows=sample_rows, seed=5)


def test_allocation_is_proportional_in_expectation() -> None:
    """The split is a uniform draw without replacement: each fragment's share tracks its claimed count."""
    claimed = {0: 100, 1: 300, 2: 600}
    totals = np.zeros(3)
    for seed in range(200):
        allocation = clustering.allocate_sample(claimed, sample_rows=100, seed=seed)
        totals += [allocation[0], allocation[1], allocation[2]]
    np.testing.assert_allclose(totals / 200, [10, 30, 60], atol=2)


def test_sample_offsets_are_exact_and_keyed_by_seed_and_fragment() -> None:
    """A fragment's draw has exactly its allocation and depends only on its rows, the seed, and its ID."""
    claimed = np.ones(10_000, dtype=np.bool_)
    first = clustering.sample_offsets(claimed, rows=1_000, seed=1, fragment_id=3)
    assert len(first) == 1_000
    assert np.all(np.diff(first) > 0)
    assert np.array_equal(first, clustering.sample_offsets(claimed, rows=1_000, seed=1, fragment_id=3))
    assert not np.array_equal(first, clustering.sample_offsets(claimed, rows=1_000, seed=1, fragment_id=4))
    assert not np.array_equal(first, clustering.sample_offsets(claimed, rows=1_000, seed=2, fragment_id=3))


def test_sample_offsets_draw_only_claimed_rows() -> None:
    """Unclaimed rows are never sampled; a full allocation takes every claimed row; an excess one is refused."""
    claimed = np.asarray([True, False, True, False, True])
    assert clustering.sample_offsets(claimed, rows=3, seed=0, fragment_id=0).tolist() == [0, 2, 4]
    assert set(clustering.sample_offsets(claimed, rows=2, seed=0, fragment_id=0).tolist()) <= {0, 2, 4}
    with pytest.raises(ValueError, match="fewer than its 4 sampled"):
        clustering.sample_offsets(claimed, rows=4, seed=0, fragment_id=0)


def test_unit_rows_normalizes_and_rejects_invalid_vectors() -> None:
    """Video-embed publishes finite non-zero vectors; anything else violates its contract."""
    np.testing.assert_allclose(clustering.unit_rows(np.asarray([[3.0, 4.0]], dtype=np.float32)), [[0.6, 0.8]])
    with pytest.raises(ValueError, match="finite"):
        clustering.unit_rows(np.asarray([[np.nan, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-zero"):
        clustering.unit_rows(np.zeros((1, 2), dtype=np.float32))


def test_assign_clusters_takes_the_argmax_and_breaks_ties_low() -> None:
    """Assignment is an exact argmax over every chunk; equal centroids resolve to the lower ID."""
    centroids = _unit([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    rng = np.random.default_rng(0)
    rows = _unit(np.abs(rng.standard_normal((2_500, 2))))  # crosses the 1,024-row chunk boundary
    labels, similarity = clustering.assign_clusters(rows, centroids)
    expected = np.where(rows[:, 0] >= rows[:, 1], 0, 2)
    assert labels.tolist() == expected.tolist()
    np.testing.assert_allclose(similarity, np.max(rows @ centroids.T, axis=1), rtol=0, atol=1e-6)


def test_retention_key_does_not_depend_on_batch_position() -> None:
    """Identical vectors get bit-identical cosines wherever they sit, so their order falls to clip_id."""
    rng = np.random.default_rng(5)
    centroids = _unit(rng.standard_normal((300, 256)))
    rows = _unit(rng.standard_normal((2_100, 256)))
    for position in (1, 517, 1_023, 1_024, 2_099):
        rows[position] = rows[0]
    labels, similarity = clustering.assign_clusters(rows, centroids)
    for position in (1, 517, 1_023, 1_024, 2_099):
        assert labels[position] == labels[0]
        assert similarity[position] == similarity[0]
    # The same rows in another batching agree exactly too.
    tail_labels, tail_similarity = clustering.assign_clusters(rows[517:], centroids)
    np.testing.assert_array_equal(tail_similarity, similarity[517:])
    np.testing.assert_array_equal(tail_labels, labels[517:])


def test_cluster_choice_at_a_centroid_boundary_does_not_depend_on_batch_position() -> None:
    """A clip equidistant from two centroids lands in the same one wherever it sits and however rows are batched."""
    rng = np.random.default_rng(8)
    centroids = _unit(rng.standard_normal((50, 256)))
    boundary = _unit(centroids[[3]] + centroids[[17]])[0]
    rows = _unit(rng.standard_normal((3_000, 256)))
    positions = [0, 1, 511, 1_023, 1_024, 2_047, 2_999]
    rows[positions] = boundary
    labels, similarity = clustering.assign_clusters(rows, centroids)
    assert {int(labels[position]) for position in positions} <= {3, 17}
    assert len({int(labels[position]) for position in positions}) == 1
    assert len({float(similarity[position]) for position in positions}) == 1
    tail_labels, _ = clustering.assign_clusters(rows[700:], centroids)
    np.testing.assert_array_equal(tail_labels, labels[700:])
    # Away from boundaries, the choice is the exact nearest centroid.
    exact = rows.astype(np.float64) @ centroids.T.astype(np.float64)
    elsewhere = np.setdiff1d(np.arange(len(rows)), positions)
    np.testing.assert_array_equal(labels[elsewhere], np.argmax(exact[elsewhere], axis=1))


def test_fit_centroids_recovers_separated_blobs() -> None:
    """CPU e-means places one unit centroid per well-separated blob, deterministically."""
    rng = np.random.default_rng(1)
    centers = _unit(rng.standard_normal((4, 32)))
    labels = rng.integers(0, 4, 2_000)
    sample = _unit(centers[labels] + 0.05 * rng.standard_normal((2_000, 32)))
    fit = clustering.fit_centroids(sample, clusters=4, epochs=5, seed=3, device="cpu")
    again = clustering.fit_centroids(sample, clusters=4, epochs=5, seed=3, device="cpu")
    np.testing.assert_array_equal(fit.vectors, again.vectors)
    assert fit.vectors.shape == (4, 32)
    np.testing.assert_allclose(np.linalg.norm(fit.vectors, axis=1), 1.0, atol=1e-5)
    assigned, _ = clustering.assign_clusters(sample, fit.vectors)
    # Each blob maps to exactly one cluster, and each cluster to exactly one blob.
    pairs = set(zip(labels.tolist(), assigned.tolist(), strict=True))
    assert len(pairs) == 4
    assert (fit.requested, fit.sample_rows) == (4, 2_000)


def test_fit_centroids_clamps_k_to_the_sample() -> None:
    """e-means needs at least one sampled clip per centroid."""
    sample = _unit(np.random.default_rng(2).standard_normal((3, 8)))
    fit = clustering.fit_centroids(sample, clusters=10, epochs=2, seed=0, device="cpu")
    assert len(fit.vectors) <= 3
    assert fit.requested == 10


def test_fit_centroids_keeps_one_centroid_when_members_cancel() -> None:
    """Members that cancel exactly leave e-means no centroid; the first sampled clip stands in."""
    v = np.eye(1, 8, dtype=np.float32)
    sample = np.concatenate([v, v, -v, -v])
    fit = clustering.fit_centroids(sample, clusters=1, epochs=5, seed=42, device="cpu")
    np.testing.assert_array_equal(fit.vectors, v)
    labels, _ = clustering.assign_clusters(sample, fit.vectors)
    np.testing.assert_array_equal(labels, 0)


def test_fit_centroids_rejects_an_empty_sample() -> None:
    """An empty sample cannot define a partition."""
    with pytest.raises(ValueError, match="fit sample is empty"):
        clustering.fit_centroids(np.empty((0, 8), dtype=np.float32), clusters=1, epochs=1, seed=0, device="cpu")
