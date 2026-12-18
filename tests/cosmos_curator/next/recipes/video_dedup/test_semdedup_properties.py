# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for the video-dedup SemDeDup retention kernel."""

from itertools import pairwise

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import torch
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.next.recipes.video_dedup import semdedup
from cosmos_curator.next.recipes.video_dedup.contracts import (
    ID_COLUMN,
    dedup_array,
    duplicate_threshold,
    validate_dedup_batch,
)

# Cosine similarity of unit float32 vectors in <= 24 dims agrees with float64 within a few ulps.
_FLOAT32_ATOL = 1e-5
_CLIP_ID_ALPHABET = "abcde01234"


def _reference_nearest_earlier(unit: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    """Compute each row's best earlier cosine in float64, given vectors in retention order."""
    f64 = unit.astype(np.float64)
    similarity = np.full(len(unit), -np.inf, dtype=np.float64)
    for row in range(1, len(unit)):
        similarity[row] = np.max(f64[:row] @ f64[row])
    return similarity


@st.composite
def _unit_cluster_strategy(
    draw: st.DrawFn,
    *,
    min_rows: int = 1,
    max_rows: int = 24,
) -> tuple[list[str], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Generate a cluster of unique clip_ids, unit float32 vectors, and centroid similarities."""
    n = draw(st.integers(min_value=min_rows, max_value=max_rows))
    dim = draw(st.integers(min_value=2, max_value=24))
    clip_ids = draw(
        st.lists(
            st.text(alphabet=_CLIP_ID_ALPHABET, min_size=1, max_size=5),
            min_size=n,
            max_size=n,
            unique=True,
        )
    )
    sim_pool = st.one_of(
        st.sampled_from([-0.5, 0.0, 0.5, 0.9, 1.0]),
        st.floats(min_value=-1.0, max_value=1.0, width=32, allow_nan=False, allow_infinity=False),
    )
    centroid_similarity = np.asarray(draw(st.lists(sim_pool, min_size=n, max_size=n)), dtype=np.float32)

    if n == 0:
        return clip_ids, np.empty((0, dim), dtype=np.float32), centroid_similarity

    component = st.floats(min_value=-5.0, max_value=5.0, width=32, allow_nan=False, allow_infinity=False)
    rows: list[npt.NDArray[np.float32]] = []
    for _ in range(n):
        if rows and draw(st.integers(min_value=0, max_value=3)) == 0:
            rows.append(rows[draw(st.integers(min_value=0, max_value=len(rows) - 1))].copy())
        else:
            raw = np.asarray(draw(st.lists(component, min_size=dim, max_size=dim)), dtype=np.float32)
            norm = float(np.linalg.norm(raw))
            if norm < 1e-3:
                raw = np.zeros(dim, dtype=np.float32)
                raw[0] = 1.0
                norm = 1.0
            rows.append((raw / np.float32(norm)).astype(np.float32))
    vectors = np.stack(rows, axis=0)
    return clip_ids, vectors, centroid_similarity


@given(cluster=_unit_cluster_strategy(min_rows=0, max_rows=24), data=st.data())
def test_retention_order_defines_input_order_invariant_total_order(
    cluster: tuple[list[str], npt.NDArray[np.float32], npt.NDArray[np.float32]],
    data: st.DataObject,
) -> None:
    """retention_order sorts ascending by (centroid_similarity, clip_id) independently of input order."""
    clip_ids, _vectors, centroid_similarity = cluster
    n = len(clip_ids)
    order = semdedup.retention_order(clip_ids, centroid_similarity)

    assert sorted(order.tolist()) == list(range(n))
    keys = [(float(centroid_similarity[i]), clip_ids[i]) for i in order.tolist()]
    assert keys == sorted(keys)
    assert all(a < b for a, b in pairwise(keys))

    perm = list(data.draw(st.permutations(range(n))))
    perm_order = semdedup.retention_order([clip_ids[i] for i in perm], centroid_similarity[perm])
    perm_keys = [(float(centroid_similarity[perm[i]]), clip_ids[perm[i]]) for i in perm_order.tolist()]
    assert perm_keys == keys


@given(
    cluster=_unit_cluster_strategy(min_rows=1, max_rows=24),
    tile=st.sampled_from((1, 2, 3, 5, 7, 16, 4096)),
    other_tile=st.sampled_from((1, 2, 4, 8, 4096)),
)
def test_nearest_earlier_tiled_gemm_matches_all_earlier_rows_oracle(
    cluster: tuple[list[str], npt.NDArray[np.float32], npt.NDArray[np.float32]],
    tile: int,
    other_tile: int,
) -> None:
    """Tiled lower-triangular GEMM matches the all-earlier-rows rule within float32 rounding across tile sizes."""
    _clip_ids, vectors, _centroid_similarity = cluster
    expected_sim = _reference_nearest_earlier(vectors)

    unit_t = torch.from_numpy(np.ascontiguousarray(vectors, dtype=np.float32))
    sim_t, idx_t = semdedup.nearest_earlier(unit_t, tile=tile)
    other_sim_t, _other_idx_t = semdedup.nearest_earlier(unit_t, tile=other_tile)

    sim = sim_t.numpy()
    idx = idx_t.numpy()
    other_sim = other_sim_t.numpy()

    assert sim[0] == float("-inf")
    assert idx[0] == -1
    if len(vectors) > 1:
        np.testing.assert_allclose(sim[1:], expected_sim[1:], rtol=0.0, atol=_FLOAT32_ATOL)
        np.testing.assert_allclose(sim[1:], other_sim[1:], rtol=0.0, atol=_FLOAT32_ATOL)
        f64 = vectors.astype(np.float64)
        for row in range(1, len(vectors)):
            chosen = int(idx[row])
            assert 0 <= chosen < row
            chosen_dot = float(f64[chosen] @ f64[row])
            assert abs(chosen_dot - expected_sim[row]) <= _FLOAT32_ATOL


@given(
    dim=st.integers(min_value=2, max_value=16),
    prefix_orthogonal=st.integers(min_value=0, max_value=5),
    copies=st.integers(min_value=2, max_value=10),
    tile=st.sampled_from((1, 2, 3, 5, 4096)),
    data=st.data(),
)
def test_nearest_earlier_breaks_exact_score_ties_to_earliest_row(
    dim: int,
    prefix_orthogonal: int,
    copies: int,
    tile: int,
    data: st.DataObject,
) -> None:
    """Exact float32 similarity ties resolve to the earliest matching row in retention order."""
    # Basis vectors give exact 0.0 / 1.0 float32 dot products in any BLAS reduction order.
    axis_a, axis_b = data.draw(
        st.lists(st.integers(min_value=0, max_value=dim - 1), min_size=2, max_size=2, unique=True)
    )
    sign_a = np.float32(data.draw(st.sampled_from((-1.0, 1.0))))
    sign_b = np.float32(data.draw(st.sampled_from((-1.0, 1.0))))
    ortho = np.zeros(dim, dtype=np.float32)
    ortho[axis_a] = sign_a
    target = np.zeros(dim, dtype=np.float32)
    target[axis_b] = sign_b

    rows = [ortho] * prefix_orthogonal + [target] * copies
    vectors = np.stack(rows, axis=0)

    sim, idx = semdedup.nearest_earlier(torch.from_numpy(vectors), tile=tile)
    # Every repeated target copy after the first must tie-break to the earliest target row (prefix_orthogonal).
    for offset in range(1, copies):
        row = prefix_orthogonal + offset
        assert float(sim[row]) == 1.0
        assert int(idx[row]) == prefix_orthogonal


@given(
    cluster=_unit_cluster_strategy(min_rows=1, max_rows=20),
    eps_a=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    eps_b=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    data=st.data(),
)
def test_dedup_cluster_is_order_invariant_monotonic_in_eps_and_contract_valid(
    cluster: tuple[list[str], npt.NDArray[np.float32], npt.NDArray[np.float32]],
    eps_a: float,
    eps_b: float,
    data: st.DataObject,
) -> None:
    """Verdicts are invariant to input order, monotonic in eps, point strictly earlier, and pass batch validation."""
    clip_ids, vectors, centroid_similarity = cluster
    n = len(clip_ids)
    low_eps, high_eps = (eps_a, eps_b) if eps_a <= eps_b else (eps_b, eps_a)
    low_threshold = duplicate_threshold(low_eps)
    high_threshold = duplicate_threshold(high_eps)

    verdicts_low = semdedup.dedup_cluster(clip_ids, vectors, centroid_similarity, threshold=low_threshold, device="cpu")
    verdicts_high = semdedup.dedup_cluster(
        clip_ids, vectors, centroid_similarity, threshold=high_threshold, device="cpu"
    )

    # Similarity and nearest neighbor are independent of eps; duplicate mask grows monotonically with eps.
    np.testing.assert_array_equal(verdicts_low.nearest_similarity, verdicts_high.nearest_similarity)
    np.testing.assert_array_equal(verdicts_low.nearest_index, verdicts_high.nearest_index)
    assert np.all(verdicts_low.duplicate <= verdicts_high.duplicate)

    order = semdedup.retention_order(clip_ids, centroid_similarity)
    first_pos = int(order[0])
    assert not bool(verdicts_low.duplicate[first_pos])
    assert verdicts_low.nearest_index[first_pos] == -1
    assert np.isnan(verdicts_low.nearest_similarity[first_pos])

    # The oracle scores in retention order, but the reported neighbor indexes the original input.
    expected_sim = _reference_nearest_earlier(vectors[order])
    f64 = vectors.astype(np.float64)
    for rank, pos in enumerate(order[1:], start=1):
        neighbor = int(verdicts_low.nearest_index[pos])
        assert neighbor in order[:rank]
        score = verdicts_low.nearest_similarity[pos]
        assert abs(float(score) - expected_sim[rank]) <= _FLOAT32_ATOL
        assert abs(float(f64[neighbor] @ f64[pos]) - float(score)) <= _FLOAT32_ATOL
        assert bool(verdicts_low.duplicate[pos]) == bool(score > low_threshold)

    # Input-order invariance across any permutation.
    perm = list(data.draw(st.permutations(range(n))))
    perm_ids = [clip_ids[i] for i in perm]
    verdicts_perm = semdedup.dedup_cluster(
        perm_ids, vectors[perm], centroid_similarity[perm], threshold=low_threshold, device="cpu"
    )
    np.testing.assert_array_equal(verdicts_perm.duplicate, verdicts_low.duplicate[perm])
    np.testing.assert_array_equal(verdicts_perm.nearest_similarity, verdicts_low.nearest_similarity[perm])
    for new_pos, old_pos in enumerate(perm):
        old_neighbor = int(verdicts_low.nearest_index[old_pos])
        new_neighbor = int(verdicts_perm.nearest_index[new_pos])
        if old_neighbor == -1:
            assert new_neighbor == -1
        else:
            assert perm_ids[new_neighbor] == clip_ids[old_neighbor]

    # Output satisfies the Arrow result contract validator.
    nearest_ids = [None if idx < 0 else clip_ids[int(idx)] for idx in verdicts_low.nearest_index]
    batch = pa.record_batch(
        [
            pa.array(clip_ids, type=pa.string()),
            dedup_array(
                claimed=np.ones(n, dtype=np.bool_),
                duplicate=verdicts_low.duplicate,
                nearest_similarity=verdicts_low.nearest_similarity,
                nearest_clip_id=nearest_ids,
                cluster_id=np.zeros(n, dtype=np.int32),
                centroid_similarity=centroid_similarity,
            ),
        ],
        names=[ID_COLUMN, "dedup_result"],
    )
    validate_dedup_batch(batch, field_name="dedup_result", eps=low_eps)


@given(
    rows_a=st.integers(min_value=0, max_value=10**9),
    rows_b=st.integers(min_value=0, max_value=10**9),
)
def test_tile_rows_is_maximal_power_of_two_within_budget_and_monotonic(
    rows_a: int,
    rows_b: int,
) -> None:
    """tile_rows returns the largest power of two <= cap fitting the 1 GiB similarity block budget."""
    low, high = (rows_a, rows_b) if rows_a <= rows_b else (rows_b, rows_a)
    tile_low = semdedup.tile_rows(low)
    tile_high = semdedup.tile_rows(high)

    assert 1 <= tile_high <= tile_low <= semdedup._TILE_ROWS_CAP
    assert tile_low & (tile_low - 1) == 0
    assert tile_high & (tile_high - 1) == 0

    if low > 0 and tile_low > 1:
        assert tile_low * low * semdedup._FLOAT32_BYTES <= semdedup._BLOCK_BYTES
    if low > 0 and tile_low < semdedup._TILE_ROWS_CAP:
        assert (2 * tile_low) * low * semdedup._FLOAT32_BYTES > semdedup._BLOCK_BYTES
