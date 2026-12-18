# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for the curation SemDeDup retention kernel."""

from collections.abc import Iterator
from itertools import pairwise

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pytest
from hypothesis import given
from hypothesis import strategies as st
from loguru import logger

from cosmos_curator.next.embeddings.schemas import KEY_COLUMN
from cosmos_curator.next.recipes.curation import dedup
from cosmos_curator.next.recipes.curation.columns import (
    CURATE_SELECTION_REASON,
    DEDUP_KEY_COLUMN,
    DEDUP_SCORE_COLUMN,
    DISTANCE_COLUMN,
    FRAGMENT_COLUMN,
    WORKING_VECTOR_COLUMN,
    CurateReason,
)

_DEDUP_LOGGER = "cosmos_curator.next.recipes.curation.dedup"
# Cosine similarity of unit float32 vectors in <= 32 dims agrees with float64 within a few ulps.
_FLOAT32_ATOL = 1e-5
_CLIP_ID_ALPHABET = "abcde01234"


@pytest.fixture(autouse=True)
def _silence_expected_dedup_logs() -> Iterator[None]:
    """Suppress per-group INFO logs emitted by ``mark_duplicates`` across randomized Hypothesis examples."""
    logger.disable(_DEDUP_LOGGER)
    try:
        yield
    finally:
        logger.enable(_DEDUP_LOGGER)


def _reference_all_earlier_similarity(
    clip_ids: list[str],
    fragment_ids: list[int],
    embeddings: npt.NDArray[np.float32],
    distances: npt.NDArray[np.float32],
) -> npt.NDArray[np.float64]:
    """Float64 oracle computing each row's max cosine to ALL strictly earlier rows in retention order."""
    n = len(clip_ids)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    # Explicit total order: distance DESC, clip_id ASC, fragment_id ASC.
    order = sorted(range(n), key=lambda i: (-float(distances[i]), clip_ids[i], fragment_ids[i]))
    ordered_vecs = embeddings[order].astype(np.float64)
    norms = np.linalg.norm(ordered_vecs, axis=1, keepdims=True)
    unit = np.where(norms > 0.0, ordered_vecs / np.where(norms > 0.0, norms, 1.0), 0.0)

    ordered_scores = np.zeros(n, dtype=np.float64)
    for j in range(1, n):
        ordered_scores[j] = float(np.max(unit[:j] @ unit[j]))

    scores = np.empty(n, dtype=np.float64)
    for rank, pos in enumerate(order):
        scores[pos] = ordered_scores[rank]
    return scores


@st.composite
def _cluster_inputs_strategy(
    draw: st.DrawFn,
    *,
    min_rows: int = 0,
    max_rows: int = 24,
    allow_zero_vectors: bool = True,
) -> tuple[list[str], list[int], npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Generate a cluster with unique (clip_id, fragment_id) keys, tied distances, and float32 vectors."""
    n = draw(st.integers(min_value=min_rows, max_value=max_rows))
    dim = draw(st.integers(min_value=2, max_value=24))
    pairs = draw(
        st.lists(
            st.tuples(
                st.text(alphabet=_CLIP_ID_ALPHABET, min_size=1, max_size=4),
                st.integers(min_value=0, max_value=5),
            ),
            min_size=n,
            max_size=n,
            unique=True,
        )
    )
    clip_ids = [pair[0] for pair in pairs]
    fragment_ids = [pair[1] for pair in pairs]

    # Small pool of distances encourages ties so clip_id and fragment_id tie-breaks fire regularly.
    distance_pool = st.one_of(
        st.sampled_from([0.0, 0.25, 0.5, 1.0, 1.5]),
        st.floats(min_value=0.0, max_value=2.0, width=32, allow_nan=False, allow_infinity=False),
    )
    distances = np.asarray(draw(st.lists(distance_pool, min_size=n, max_size=n)), dtype=np.float32)

    if n == 0:
        return clip_ids, fragment_ids, np.empty((0, dim), dtype=np.float32), distances

    component = st.floats(min_value=-10.0, max_value=10.0, width=32, allow_nan=False, allow_infinity=False)
    rows: list[list[float]] = []
    for _ in range(n):
        mode = draw(st.integers(min_value=0, max_value=4))
        if mode == 0 and rows:
            # Copy an earlier row (or perturb slightly) to exercise near-duplicate and exact-tie cosines.
            rows.append(list(rows[draw(st.integers(min_value=0, max_value=len(rows) - 1))]))
        elif mode == 1 and allow_zero_vectors:
            rows.append([0.0] * dim)
        else:
            vec = draw(st.lists(component, min_size=dim, max_size=dim))
            # Avoid float32 norm-squared underflow (||v|| < ~1e-19); explicit zero rows are tested via mode == 1.
            if float(np.linalg.norm(np.asarray(vec, dtype=np.float32))) < 1e-3:
                vec[0] = 1.0
            rows.append(vec)
    embeddings = np.asarray(rows, dtype=np.float32)
    return clip_ids, fragment_ids, embeddings, distances


def _make_group_table(
    clip_ids: list[str],
    fragment_ids: list[int],
    embeddings: npt.NDArray[np.float32],
    distances: npt.NDArray[np.float32],
    *,
    dedup_key: int = 0,
) -> pa.Table:
    """Build a valid PyArrow group table for ``dedup.mark_duplicates``."""
    n = len(clip_ids)
    dim = int(embeddings.shape[1])
    # The scan leaves usable rows undecided until dedup and fairness run.
    reason = CurateReason.INVALID_EMBEDDING.value if dedup_key < 0 else None
    vectors = np.zeros_like(embeddings) if dedup_key < 0 else embeddings
    flat = pa.array(vectors.reshape(-1), type=pa.float32())
    vec_col = pa.FixedSizeListArray.from_arrays(flat, dim)
    return pa.table(
        {
            KEY_COLUMN: pa.array(clip_ids, type=pa.string()),
            FRAGMENT_COLUMN: pa.array(fragment_ids, type=pa.int32()),
            DEDUP_KEY_COLUMN: pa.array([dedup_key] * n, type=pa.int32()),
            CURATE_SELECTION_REASON: pa.array([reason] * n, type=pa.string()),
            DISTANCE_COLUMN: pa.nulls(n, type=pa.float32()) if dedup_key < 0 else pa.array(distances),
            WORKING_VECTOR_COLUMN: vec_col,
        }
    )


@given(cluster=_cluster_inputs_strategy(min_rows=0, max_rows=24), data=st.data())
def test_retention_order_defines_input_order_invariant_total_order(
    cluster: tuple[list[str], list[int], npt.NDArray[np.float32], npt.NDArray[np.float32]],
    data: st.DataObject,
) -> None:
    """retention_order returns a permutation sorted by (-distance, clip_id, fragment_id) independent of arrival."""
    clip_ids, fragment_ids, _embeddings, distances = cluster
    n = len(clip_ids)
    order = dedup.retention_order(clip_ids, fragment_ids, distances)

    assert sorted(order.tolist()) == list(range(n))
    keys = [(-float(distances[i]), clip_ids[i], fragment_ids[i]) for i in order.tolist()]
    assert keys == sorted(keys)
    # Unique (clip_id, fragment_id) makes the key order strictly increasing.
    assert all(a < b for a, b in pairwise(keys))

    perm = data.draw(st.permutations(range(n)))
    perm_order = dedup.retention_order(
        [clip_ids[i] for i in perm],
        [fragment_ids[i] for i in perm],
        distances[list(perm)],
    )
    perm_keys = [(-float(distances[perm[i]]), clip_ids[perm[i]], fragment_ids[perm[i]]) for i in perm_order.tolist()]
    assert perm_keys == keys


@given(
    cluster=_cluster_inputs_strategy(min_rows=1, max_rows=24),
    tile=st.sampled_from((1, 2, 3, 5, 7, 16, 4096)),
    other_tile=st.sampled_from((1, 2, 4, 8, 4096)),
)
def test_tiled_max_earlier_similarity_matches_all_earlier_rows_oracle(
    cluster: tuple[list[str], list[int], npt.NDArray[np.float32], npt.NDArray[np.float32]],
    tile: int,
    other_tile: int,
) -> None:
    """Tiled GEMM matches the exact all-earlier-rows rule (including earlier duplicates) within float32 margin."""
    clip_ids, fragment_ids, embeddings, distances = cluster
    scores = dedup.max_earlier_similarity(clip_ids, fragment_ids, embeddings, distances, tile=tile)
    other_scores = dedup.max_earlier_similarity(clip_ids, fragment_ids, embeddings, distances, tile=other_tile)
    expected = _reference_all_earlier_similarity(clip_ids, fragment_ids, embeddings, distances)

    assert scores.dtype == np.float32
    assert np.all(np.isfinite(scores))

    # First row in retention order has no earlier candidate and is always forced to exact 0.0.
    first_pos = int(dedup.retention_order(clip_ids, fragment_ids, distances)[0])
    assert scores[first_pos] == np.float32(0.0)

    np.testing.assert_allclose(scores, expected, rtol=0.0, atol=_FLOAT32_ATOL)
    np.testing.assert_allclose(scores, other_scores, rtol=0.0, atol=_FLOAT32_ATOL)


@given(
    cluster=_cluster_inputs_strategy(min_rows=1, max_rows=20),
    tile=st.sampled_from((1, 3, 7, 4096)),
    data=st.data(),
)
def test_max_earlier_similarity_is_input_order_invariant_and_positive_scale_invariant(
    cluster: tuple[list[str], list[int], npt.NDArray[np.float32], npt.NDArray[np.float32]],
    tile: int,
    data: st.DataObject,
) -> None:
    """Permuting input rows permutes scores identically; scaling rows by positive factors leaves cosines invariant."""
    clip_ids, fragment_ids, embeddings, distances = cluster
    n = len(clip_ids)
    base_scores = dedup.max_earlier_similarity(clip_ids, fragment_ids, embeddings, distances, tile=tile)

    perm = list(data.draw(st.permutations(range(n))))
    perm_scores = dedup.max_earlier_similarity(
        [clip_ids[i] for i in perm],
        [fragment_ids[i] for i in perm],
        embeddings[perm],
        distances[perm],
        tile=tile,
    )
    # Retention order canonicalizes the matrix before GEMM, so permuted inputs give bit-identical scores.
    np.testing.assert_array_equal(perm_scores, base_scores[perm])

    scales = np.asarray(
        data.draw(
            st.lists(
                st.floats(min_value=0.125, max_value=100.0, width=32, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        ),
        dtype=np.float32,
    )
    scaled_scores = dedup.max_earlier_similarity(
        clip_ids,
        fragment_ids,
        embeddings * scales[:, None],
        distances,
        tile=tile,
    )
    np.testing.assert_allclose(scaled_scores, base_scores, rtol=0.0, atol=_FLOAT32_ATOL)


@given(
    scores=st.lists(
        st.floats(min_value=-1.5, max_value=1.5, width=32, allow_nan=False, allow_infinity=False),
        min_size=0,
        max_size=40,
    ),
    eps_a=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    eps_b=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_duplicate_mask_is_monotonic_in_eps_and_strict_at_boundary(
    scores: list[float],
    eps_a: float,
    eps_b: float,
) -> None:
    """Raising eps never turns a duplicate into a survivor, and scores equal to float32(1 - eps) survive."""
    arr = np.asarray(scores, dtype=np.float32)
    low_eps, high_eps = (eps_a, eps_b) if eps_a <= eps_b else (eps_b, eps_a)

    low_mask = dedup.duplicate_mask(arr, low_eps)
    high_mask = dedup.duplicate_mask(arr, high_eps)
    assert np.all(low_mask <= high_mask)

    threshold = np.float32(1.0 - low_eps)
    assert not bool(dedup.duplicate_mask(np.array([threshold], dtype=np.float32), low_eps)[0])
    above = np.nextafter(threshold, np.float32(np.inf))
    assert bool(dedup.duplicate_mask(np.array([above], dtype=np.float32), low_eps)[0])


@given(
    cluster=_cluster_inputs_strategy(min_rows=1, max_rows=16, allow_zero_vectors=False),
    eps_a=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    eps_b=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    data=st.data(),
)
def test_mark_duplicates_preserves_order_commutes_with_permutations_and_is_monotonic_in_eps(
    cluster: tuple[list[str], list[int], npt.NDArray[np.float32], npt.NDArray[np.float32]],
    eps_a: float,
    eps_b: float,
    data: st.DataObject,
) -> None:
    """Each verdict follows its emitted score and eps, independent of input order."""
    clip_ids, fragment_ids, embeddings, distances = cluster
    n = len(clip_ids)
    low_eps, high_eps = (eps_a, eps_b) if eps_a <= eps_b else (eps_b, eps_a)
    table = _make_group_table(clip_ids, fragment_ids, embeddings, distances, dedup_key=0)

    out_low = dedup.mark_duplicates(table, eps=low_eps)
    out_high = dedup.mark_duplicates(table, eps=high_eps)

    assert WORKING_VECTOR_COLUMN not in out_low.schema.names
    assert out_low.column(KEY_COLUMN).to_pylist() == clip_ids
    assert out_low.column(FRAGMENT_COLUMN).to_pylist() == fragment_ids

    scores = out_low.column(DEDUP_SCORE_COLUMN).to_numpy()
    assert np.all(np.isfinite(scores))
    np.testing.assert_array_equal(out_high.column(DEDUP_SCORE_COLUMN).to_numpy(), scores)
    for output, eps in ((out_low, low_eps), (out_high, high_eps)):
        threshold = np.float32(1.0 - eps)
        expected = [CurateReason.DUPLICATE.value if score > threshold else None for score in scores]
        assert output.column(CURATE_SELECTION_REASON).to_pylist() == expected

    low_reasons = out_low.column(CURATE_SELECTION_REASON).to_pylist()
    perm = list(data.draw(st.permutations(range(n))))
    perm_table = table.take(perm)
    out_perm = dedup.mark_duplicates(perm_table, eps=low_eps)
    assert out_perm.column(CURATE_SELECTION_REASON).to_pylist() == [low_reasons[i] for i in perm]
    np.testing.assert_array_equal(out_perm.column(DEDUP_SCORE_COLUMN).to_numpy(), scores[perm])

    # Negative dedup_key bypasses GEMM, leaves reasons intact, and emits all-NULL scores.
    bypass = dedup.mark_duplicates(
        _make_group_table(clip_ids, fragment_ids, embeddings, distances, dedup_key=-1),
        eps=high_eps,
    )
    assert bypass.column(CURATE_SELECTION_REASON).to_pylist() == [CurateReason.INVALID_EMBEDDING.value] * n
    assert bypass.column(DEDUP_SCORE_COLUMN).null_count == n


@given(
    width=st.integers(min_value=1, max_value=2048),
    device_total_bytes=st.integers(min_value=10**6, max_value=160 * 1024**3),
    extra_bytes=st.integers(min_value=0, max_value=80 * 1024**3),
    data=st.data(),
)
def test_device_tile_sizing_is_power_of_two_within_budget_and_monotonic(
    width: int,
    device_total_bytes: int,
    extra_bytes: int,
    data: st.DataObject,
) -> None:
    """Derived tiles are powers of two fitting the memory budget up to max_group_rows and refusing above it."""
    feasible = dedup.max_group_rows(width=width, device_total_bytes=device_total_bytes)
    bigger_feasible = dedup.max_group_rows(width=width, device_total_bytes=device_total_bytes + extra_bytes)
    assert bigger_feasible >= feasible >= 1

    rows = data.draw(st.integers(min_value=1, max_value=feasible))
    tile = dedup._group_tile_rows(rows=rows, width=width, dedup_key=0, device_total_bytes=device_total_bytes)
    budget = dedup._device_budget_bytes(device_total_bytes)

    assert 1 <= tile <= dedup._DEDUP_TILE_ROWS_CAP
    assert tile & (tile - 1) == 0

    # Both memory peaks from THE DEVICE MEMORY MODEL stay within the device budget,
    # and neither tile nor max_group_rows leaves unused headroom.
    normalize_peak = rows * (2 * 4 * width + 12)
    loop_peak = rows * (9 * tile + 4 * width + 12)
    assert normalize_peak <= budget
    assert loop_peak <= budget
    if tile < dedup._DEDUP_TILE_ROWS_CAP:
        assert rows * (9 * (2 * tile) + 4 * width + 12) > budget
    next_normalize_peak = (feasible + 1) * (2 * 4 * width + 12)
    next_loop_peak_tile_1 = (feasible + 1) * (9 + 4 * width + 12)
    assert max(next_normalize_peak, next_loop_peak_tile_1) > budget

    # Larger cluster never receives a larger tile; larger device never receives a smaller tile.
    more_rows = data.draw(st.integers(min_value=rows, max_value=feasible))
    tile_more_rows = dedup._group_tile_rows(
        rows=more_rows, width=width, dedup_key=0, device_total_bytes=device_total_bytes
    )
    tile_bigger_dev = dedup._group_tile_rows(
        rows=rows, width=width, dedup_key=0, device_total_bytes=device_total_bytes + extra_bytes
    )
    assert tile_more_rows <= tile <= tile_bigger_dev

    with pytest.raises(ValueError, match="no GEMM tile size"):
        dedup._group_tile_rows(rows=feasible + 1, width=width, dedup_key=0, device_total_bytes=device_total_bytes)
