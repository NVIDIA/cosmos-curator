# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for fairness label merging, nested water-fill quotas, and within-group selection."""

import collections
import math
import unicodedata
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from loguru import logger

from cosmos_curator.next.embeddings.schemas import KEY_COLUMN
from cosmos_curator.next.recipes.curation.columns import (
    CANONICAL_TASK_COLUMN,
    CURATE_SELECTION_REASON,
    DEDUP_KEY_COLUMN,
    DISTANCE_COLUMN,
    FRAGMENT_COLUMN,
    NO_SUBTASK_CLUSTER,
    SUBTASK_CLUSTER_COLUMN,
    VERDICT_ROW,
    CurateReason,
    WithinGroupOrder,
)
from cosmos_curator.next.recipes.curation.fairness import (
    _TRAILING_PUNCTUATION,
    MIN_LABEL_NORM,
    FairnessQuota,
    Level2Key,
    _pair_digest_keys,
    canonicalize_label,
    merge_labels,
    residual_ranks,
    select_within_quota,
    survivor_group_counts,
)

from .arrow_groups import count_table, split_by
from .quota_reference import reference_quotas

_FAIRNESS_LOGGER = "cosmos_curator.next.recipes.curation.fairness"
_ORDER_MODES: tuple[WithinGroupOrder, ...] = ("farthest", "nearest", "neutral")
_PRE_REASONS: tuple[str, ...] = (str(CurateReason.DUPLICATE), str(CurateReason.INVALID_EMBEDDING))


@pytest.fixture(autouse=True)
def _silence_expected_fairness_warnings() -> Iterator[None]:
    """Suppress expected collapse/starvation WARNING logs across randomized Hypothesis examples."""
    logger.disable(_FAIRNESS_LOGGER)
    try:
        yield
    finally:
        logger.enable(_FAIRNESS_LOGGER)


@st.composite
def _merge_inputs_strategy(
    draw: st.DrawFn,
) -> tuple[list[str], list[int], npt.NDArray[np.float32], float]:
    """Generate axis-aligned and diagonal directions, plus zero and near-zero rows."""
    labels = draw(st.lists(st.text(alphabet="abc012_-", min_size=1, max_size=8), max_size=12, unique=True))
    size = len(labels)
    counts = draw(st.lists(st.integers(min_value=1, max_value=10), min_size=size, max_size=size))

    # Absolute cosines are 0, 1/sqrt(2), or 1. Keep thresholds clear of float32 rounding boundaries.
    theta = draw(st.sampled_from([-0.9, -0.5, 0.5, 0.9]))
    directions = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]
    rows = draw(st.lists(st.sampled_from([*directions, (MIN_LABEL_NORM / 10, 0)]), min_size=size, max_size=size))
    return labels, counts, np.asarray(rows, dtype=np.float32).reshape(size, 2), theta


@st.composite
def _quota_inputs_strategy(
    draw: st.DrawFn,
) -> tuple[list[Level2Key], list[int], int, int]:
    """Generate distinct (task, cell) groups, positive capacities, target across all regimes, and seed."""
    n_tasks = draw(st.integers(min_value=1, max_value=7))
    # Include delimiter characters like '|' and digits to exercise injective digest keys.
    tasks = draw(
        st.lists(
            st.text(alphabet="abcde|012 -", min_size=1, max_size=10),
            min_size=n_tasks,
            max_size=n_tasks,
            unique=True,
        )
    )
    keys: list[Level2Key] = []
    counts: list[int] = []
    for task in tasks:
        n_cells = draw(st.integers(min_value=1, max_value=4))
        cells = draw(
            st.lists(
                st.integers(min_value=NO_SUBTASK_CLUSTER, max_value=15),
                min_size=n_cells,
                max_size=n_cells,
                unique=True,
            )
        )
        for cell in cells:
            keys.append((task, cell))
            counts.append(draw(st.integers(min_value=1, max_value=200)))

    total = sum(counts)
    regime = draw(st.integers(min_value=0, max_value=4))
    if regime == 0:
        target = 0
    elif regime == 1:
        target = draw(st.integers(min_value=1, max_value=n_tasks))
    elif regime == 2:
        target = draw(st.integers(min_value=0, max_value=total))
    elif regime == 3:
        target = total
    else:
        target = total + draw(st.integers(min_value=1, max_value=100))

    seed = draw(st.integers(min_value=-(10**6), max_value=10**6))
    return keys, counts, target, seed


@st.composite
def _corpus_for_cut_strategy(
    draw: st.DrawFn,
) -> tuple[pa.Table, int, int, WithinGroupOrder]:
    """Generate a multi-group post-dedup corpus and cut parameters."""
    n_tasks = draw(st.integers(min_value=1, max_value=4))
    tasks = [f"task_{i}" for i in range(n_tasks)]

    clip_ids: list[str] = []
    frags: list[int] = []
    dedup_keys: list[int] = []
    reasons: list[str | None] = []
    row_tasks: list[str] = []
    row_cells: list[int] = []
    distances: list[float] = []

    row_counter = 0
    for task in tasks:
        n_cells = draw(st.integers(min_value=1, max_value=3))
        cells = draw(
            st.lists(
                st.integers(min_value=NO_SUBTASK_CLUSTER, max_value=8),
                min_size=n_cells,
                max_size=n_cells,
                unique=True,
            )
        )
        for cell in cells:
            n_rows = draw(st.integers(min_value=1, max_value=8))
            for _ in range(n_rows):
                # Allow duplicate clip_ids across distinct fragments to exercise fragment tie-breaking.
                clip_id = f"clip_{draw(st.integers(min_value=0, max_value=max(3, row_counter)))}"
                frag = row_counter  # Guarantees unique (clip_id, frag) row identity.
                row_counter += 1

                is_survivor = draw(st.booleans())
                reason: str | None = None if is_survivor else draw(st.sampled_from(_PRE_REASONS))
                # Quantized finite floats create frequent distance ties to stress tie-break rules.
                distance = float(draw(st.integers(min_value=0, max_value=10))) / 10.0

                clip_ids.append(clip_id)
                frags.append(frag)
                dedup_keys.append(draw(st.integers(min_value=-2, max_value=20)))
                reasons.append(reason)
                row_tasks.append(task)
                row_cells.append(cell)
                distances.append(distance)

    table = pa.table(
        {
            KEY_COLUMN: pa.array(clip_ids, type=pa.string()),
            FRAGMENT_COLUMN: pa.array(frags, type=pa.int32()),
            DEDUP_KEY_COLUMN: pa.array(dedup_keys, type=pa.int32()),
            CURATE_SELECTION_REASON: pa.array(reasons, type=pa.string()),
            CANONICAL_TASK_COLUMN: pa.array(row_tasks, type=pa.string()),
            SUBTASK_CLUSTER_COLUMN: pa.array(row_cells, type=pa.int32()),
            DISTANCE_COLUMN: pa.array(distances, type=pa.float32()),
        }
    )
    n_survivors = sum(reason is None for reason in reasons)
    target = draw(st.integers(min_value=0, max_value=n_survivors + 5))
    seed = draw(st.integers(min_value=-(10**5), max_value=10**5))
    order = draw(st.sampled_from(_ORDER_MODES))
    return table, target, seed, order


def _run_fairness_cut(
    corpus: pa.Table,
    *,
    target: int,
    seed: int,
    order: WithinGroupOrder,
) -> tuple[dict[Level2Key, int], dict[Level2Key, int], dict[tuple[str, int], str | None]]:
    """Run count -> quota -> per-group cut, checking dedup-key pass-through, and return counts, quotas, and verdicts."""
    group_keys = [CANONICAL_TASK_COLUMN, SUBTASK_CLUSTER_COLUMN]
    counts = survivor_group_counts(count_table(corpus, [*group_keys, CURATE_SELECTION_REASON]))
    quotas = FairnessQuota.build(
        level2_keys=list(counts),
        level2_counts=list(counts.values()),
        target=target,
        residual_seed=seed,
    ).quotas()

    verdicts: dict[tuple[str, int], str | None] = {}
    for group in split_by(corpus, group_keys):
        out = select_within_quota(group, quotas, order)
        assert out.schema == VERDICT_ROW
        assert out.num_rows == group.num_rows
        expected_dedup = {(row[KEY_COLUMN], row[FRAGMENT_COLUMN]): row[DEDUP_KEY_COLUMN] for row in group.to_pylist()}
        actual_dedup: dict[tuple[str, int], int] = {}
        for row in out.to_pylist():
            row_id = (row[KEY_COLUMN], row[FRAGMENT_COLUMN])
            verdicts[row_id] = row[CURATE_SELECTION_REASON]
            actual_dedup[row_id] = row[DEDUP_KEY_COLUMN]
        assert actual_dedup == expected_dedup

    return counts, quotas, verdicts


@given(
    text=st.text(max_size=60),
    leading_ws=st.text(alphabet=" \t\n\r", max_size=5),
    trailing_junk=st.text(alphabet=_TRAILING_PUNCTUATION + "\t\n", max_size=8),
)
@example(text="ß\u0301", leading_ws=" ", trailing_junk="!")
def test_canonicalize_label_is_invariant_to_normalization_and_trailing_marks(
    text: str,
    leading_ws: str,
    trailing_junk: str,
) -> None:
    """Equivalent inputs produce the same key after one normalization and case fold."""
    canonical = canonicalize_label(text)
    assert canonicalize_label(unicodedata.normalize("NFD", text)) == canonical
    assert canonicalize_label(leading_ws + text + trailing_junk) == canonical
    assert canonical == canonical.rstrip(_TRAILING_PUNCTUATION)
    if canonical:
        assert not canonical[0].isspace()
        assert not canonical[-1].isspace()
        assert "  " not in canonical


@given(case=_merge_inputs_strategy(), data=st.data())
def test_merge_labels_is_order_invariant_idempotent_and_direct_greedy_leader(
    case: tuple[list[str], list[int], npt.NDArray[np.float32], float],
    data: st.DataObject,
) -> None:
    """merge_labels is permutation-invariant, idempotent, and satisfies the direct greedy leader rule."""
    labels, counts, vectors, theta = case
    merged = merge_labels(labels, counts, vectors, theta=theta)

    assert set(merged) == set(labels)
    # Every mapped value is itself a fixed-point leader (direct assignment, never a multi-hop chain).
    for rep in merged.values():
        assert merged[rep] == rep

    if not labels:
        return

    # Order invariance under an arbitrary permutation of the inputs.
    perm = data.draw(st.permutations(list(range(len(labels)))))
    permuted_merged = merge_labels(
        [labels[i] for i in perm],
        [counts[i] for i in perm],
        vectors[perm],
        theta=theta,
    )
    assert permuted_merged == merged

    # Directed rows start with norm >= 1, so even a factor of 2**-15 keeps them above the cutoff.
    norms = np.linalg.norm(vectors, axis=1)
    directed = norms > MIN_LABEL_NORM
    exponents = data.draw(
        st.lists(st.integers(min_value=-15, max_value=15), min_size=len(labels), max_size=len(labels))
    )
    scaled = vectors.copy()
    for idx, exp in enumerate(exponents):
        if directed[idx]:
            scaled[idx] = vectors[idx] * np.float32(2.0**exp)
    assert merge_labels(labels, counts, scaled, theta=theta) == merged

    # Operator idempotence: re-running merge_labels on the leaders (with original OR summed group counts)
    # produces the identity map, because no two leaders exceed theta symmetrically.
    leader_indices = [idx for idx, label in enumerate(labels) if merged[label] == label]
    leaders = [labels[idx] for idx in leader_indices]
    leader_vectors = vectors[leader_indices]
    original_leader_counts = [counts[i] for i in leader_indices]
    summed_counts: collections.Counter[str] = collections.Counter()
    for label, count in zip(labels, counts, strict=True):
        summed_counts[merged[label]] += count
    summed_leader_counts = [summed_counts[leader] for leader in leaders]

    expected_identity = {leader: leader for leader in leaders}
    assert merge_labels(leaders, original_leader_counts, leader_vectors, theta=theta) == expected_identity
    assert merge_labels(leaders, summed_leader_counts, leader_vectors, theta=theta) == expected_identity

    # Direct greedy leader specification in walk order (-count, label).
    walk_order = sorted(range(len(labels)), key=lambda i: (-counts[i], labels[i]))
    ordered_leaders: list[int] = []
    for idx in walk_order:
        label = labels[idx]
        rep = merged[label]
        if not directed[idx]:
            # Directionless label never joins another leader and never absorbs anyone.
            assert rep == label
            assert all(target != label or src == label for src, target in merged.items())
            continue

        for leader in ordered_leaders:
            if vectors[leader] @ vectors[idx] > theta * norms[leader] * norms[idx]:
                assert rep == labels[leader]
                break
        else:
            assert rep == label
            ordered_leaders.append(idx)


@given(
    alpha=st.floats(min_value=0.15, max_value=0.65, allow_nan=False, allow_infinity=False),
    beta=st.floats(min_value=0.15, max_value=0.65, allow_nan=False, allow_infinity=False),
    count_c=st.integers(min_value=1, max_value=100),
    delta_b=st.integers(min_value=1, max_value=100),
    delta_a=st.integers(min_value=1, max_value=100),
    theta_frac=st.floats(min_value=0.15, max_value=0.85, allow_nan=False, allow_infinity=False),
)
def test_merge_labels_is_strictly_non_transitive(
    alpha: float,
    beta: float,
    count_c: int,
    delta_b: int,
    delta_a: int,
    theta_frac: float,
) -> None:
    """When B joins leader A and C is close only to absorbed B, C becomes its own leader."""
    # Place A at angle 0, B at alpha, C at alpha + beta (< pi/2):
    # cos(alpha + beta) < min(cos(alpha), cos(beta)), so a theta in between makes
    # sim(A, B) > theta and sim(B, C) > theta while sim(A, C) < theta.
    cos_ac = math.cos(alpha + beta)
    min_adj = min(math.cos(alpha), math.cos(beta))
    theta = cos_ac + theta_frac * (min_adj - cos_ac)

    vectors = np.array(
        [
            [1.0, 0.0],
            [math.cos(alpha), math.sin(alpha)],
            [math.cos(alpha + beta), math.sin(alpha + beta)],
        ],
        dtype=np.float32,
    )
    count_b = count_c + delta_b
    count_a = count_b + delta_a
    merged = merge_labels(["a", "b", "c"], [count_a, count_b, count_c], vectors, theta=theta)

    assert merged == {"a": "a", "b": "a", "c": "c"}


@given(case=_quota_inputs_strategy(), data=st.data())
def test_fairness_quota_matches_nested_round_robin(
    case: tuple[list[Level2Key], list[int], int, int],
    data: st.DataObject,
) -> None:
    """Match the round-robin allocation under permutations and preserve scarce-budget coverage."""
    keys, counts, target, seed = case
    fq = FairnessQuota.build(level2_keys=keys, level2_counts=counts, target=target, residual_seed=seed)
    quotas = fq.quotas()

    capacities = dict(zip(keys, counts, strict=True))
    assert quotas == reference_quotas(capacities, target, seed)
    assert sum(quotas.values()) == min(target, sum(counts))
    assert all(type(q) is int and 0 <= q <= capacities[key] for key, q in quotas.items())
    assert fq.unfunded_groups(quotas) == sum(1 for q in quotas.values() if q == 0)

    # Order invariance under arbitrary permutation of input (keys, counts).
    perm = data.draw(st.permutations(list(range(len(keys)))))
    permuted_fq = FairnessQuota.build(
        level2_keys=[keys[i] for i in perm],
        level2_counts=[counts[i] for i in perm],
        target=target,
        residual_seed=seed,
    )
    assert permuted_fq.quotas() == quotas

    # When each task can receive at most one row, capacities cannot decide which tasks are funded.
    if target <= len(fq.level1_keys):
        funded_tasks = {task for (task, _), q in quotas.items() if q > 0}
        assert len(funded_tasks) == target
        rescaled_counts = [data.draw(st.integers(min_value=1, max_value=500)) for _ in counts]
        rescaled_quotas = FairnessQuota.build(
            level2_keys=keys,
            level2_counts=rescaled_counts,
            target=target,
            residual_seed=seed,
        ).quotas()
        assert {task for (task, _), q in rescaled_quotas.items() if q > 0} == funded_tasks


@given(
    keys=st.lists(st.text(alphabet="abc|012 -", min_size=0, max_size=12), min_size=0, max_size=20, unique=True),
    seed=st.integers(min_value=-(10**6), max_value=10**6),
    data=st.data(),
)
def test_residual_ranks_is_a_permutation_equivariant_total_order(
    keys: list[str],
    seed: int,
    data: st.DataObject,
) -> None:
    """residual_ranks returns a strict permutation of 0..n-1 independent of input position."""
    ranks = residual_ranks(keys, seed)
    assert sorted(ranks.tolist()) == list(range(len(keys)))

    if keys:
        perm = data.draw(st.permutations(list(range(len(keys)))))
        permuted_keys = [keys[i] for i in perm]
        permuted_ranks = residual_ranks(permuted_keys, seed)
        assert dict(zip(permuted_keys, permuted_ranks.tolist(), strict=True)) == dict(
            zip(keys, ranks.tolist(), strict=True)
        )


@given(
    pairs=st.lists(
        st.tuples(
            st.text(alphabet="ab|012-", min_size=0, max_size=10),
            st.integers(min_value=-100, max_value=100),
        ),
        min_size=0,
        max_size=25,
        unique=True,
    )
)
def test_pair_digest_keys_are_injective_even_with_delimiters_in_task_labels(
    pairs: list[Level2Key],
) -> None:
    """Distinct (task, cell) pairs always encode to distinct digest keys."""
    encoded = _pair_digest_keys(pairs)
    assert len(set(encoded)) == len(pairs)


def _rank_key(item: tuple[str, int, float], order: WithinGroupOrder) -> tuple[object, ...]:
    """Return the within-group dominance key matching ``_SORT_KEYS[order]``."""
    cid, frag, dist = item
    if order == "farthest":
        return (-dist, cid, frag)
    if order == "nearest":
        return (dist, cid, frag)
    return (cid, frag)


def _assert_group_verdict_bounds(
    rows: list[tuple[str, int, str | None, float]],
    *,
    group_key: Level2Key,
    counts: dict[Level2Key, int],
    quotas: dict[Level2Key, int],
    verdicts: dict[tuple[str, int], str | None],
    order: WithinGroupOrder,
) -> None:
    """Assert survivor-count bounds, unfunded/below-quota labels, and ordering dominance for one group."""
    survivors = [(cid, frag, dist) for cid, frag, orig, dist in rows if orig is None]
    if not survivors:
        assert group_key not in counts
        return

    assert counts[group_key] == len(survivors)
    quota = quotas[group_key]
    assert 0 <= quota <= len(survivors)

    selected = [
        (cid, frag, dist) for cid, frag, dist in survivors if verdicts[(cid, frag)] == str(CurateReason.SELECTED)
    ]
    below = [
        (cid, frag, dist) for cid, frag, dist in survivors if verdicts[(cid, frag)] == str(CurateReason.BELOW_QUOTA)
    ]
    unfunded = [
        (cid, frag, dist) for cid, frag, dist in survivors if verdicts[(cid, frag)] == str(CurateReason.UNFUNDED)
    ]

    assert len(selected) == quota
    if quota == 0:
        assert len(unfunded) == len(survivors)
        assert len(below) == 0
    else:
        assert len(unfunded) == 0
        assert len(below) == len(survivors) - quota

    if selected and below:
        assert max(_rank_key(s, order) for s in selected) < min(_rank_key(b, order) for b in below)


@given(case=_corpus_for_cut_strategy(), data=st.data())
def test_end_to_end_fairness_cut_ignores_locality_clusters_and_row_order(
    case: tuple[pa.Table, int, int, WithinGroupOrder],
    data: st.DataObject,
) -> None:
    """Reassigning locality clusters (__dedup_key) or shuffling rows never changes fairness verdicts."""
    corpus, target, seed, order = case
    counts, quotas, verdicts = _run_fairness_cut(corpus, target=target, seed=seed, order=order)

    alt_dedup_keys = data.draw(
        st.lists(st.integers(min_value=-2, max_value=20), min_size=corpus.num_rows, max_size=corpus.num_rows)
    )
    dedup_col_idx = corpus.schema.get_field_index(DEDUP_KEY_COLUMN)
    reclustered = corpus.set_column(
        dedup_col_idx,
        pa.field(DEDUP_KEY_COLUMN, pa.int32()),
        pa.array(alt_dedup_keys, type=pa.int32()),
    )
    alt_counts, alt_quotas, alt_verdicts = _run_fairness_cut(reclustered, target=target, seed=seed, order=order)
    assert alt_counts == counts
    assert alt_quotas == quotas
    assert alt_verdicts == verdicts

    perm = data.draw(st.permutations(list(range(corpus.num_rows))))
    _, _, shuffled_verdicts = _run_fairness_cut(corpus.take(perm), target=target, seed=seed, order=order)
    assert shuffled_verdicts == verdicts


@given(case=_corpus_for_cut_strategy())
def test_end_to_end_fairness_cut_conserves_budget_bounds_survivors_and_isolates_pre_reasoned_rows(
    case: tuple[pa.Table, int, int, WithinGroupOrder],
) -> None:
    """Count -> quota -> cut conserves budget, bounds survivors, and isolates pre-reasoned rows."""
    corpus, target, seed, order = case
    counts, quotas, verdicts = _run_fairness_cut(corpus, target=target, seed=seed, order=order)

    total_survivors = sum(counts.values())
    total_selected = sum(1 for reason in verdicts.values() if reason == str(CurateReason.SELECTED))
    assert total_selected == min(target, total_survivors)

    by_group_rows: dict[Level2Key, list[tuple[str, int, str | None, float]]] = collections.defaultdict(list)
    for row in corpus.to_pylist():
        clip_id = row[KEY_COLUMN]
        frag = int(row[FRAGMENT_COLUMN])
        orig_reason = row[CURATE_SELECTION_REASON]
        if orig_reason is not None:
            assert verdicts[(clip_id, frag)] == orig_reason
        by_group_rows[(row[CANONICAL_TASK_COLUMN], int(row[SUBTASK_CLUSTER_COLUMN]))].append(
            (clip_id, frag, orig_reason, float(row[DISTANCE_COLUMN]))
        )

    for group_key, rows in by_group_rows.items():
        _assert_group_verdict_bounds(
            rows, group_key=group_key, counts=counts, quotas=quotas, verdicts=verdicts, order=order
        )

    survivor_indices = [
        idx for idx, orig_reason in enumerate(corpus.column(CURATE_SELECTION_REASON).to_pylist()) if orig_reason is None
    ]
    if survivor_indices:
        _, _, survivor_only_verdicts = _run_fairness_cut(
            corpus.take(survivor_indices), target=target, seed=seed, order=order
        )
        for row_id, verdict in survivor_only_verdicts.items():
            assert verdicts[row_id] == verdict

    if order == "neutral":
        dist_col_idx = corpus.schema.get_field_index(DISTANCE_COLUMN)
        flipped_distances = [-float(d) - 100.0 for d in corpus.column(DISTANCE_COLUMN).to_pylist()]
        re_distanced = corpus.set_column(
            dist_col_idx,
            pa.field(DISTANCE_COLUMN, pa.float32()),
            pa.array(flipped_distances, type=pa.float32()),
        )
        _, _, neutral_verdicts = _run_fairness_cut(re_distanced, target=target, seed=seed, order="neutral")
        assert neutral_verdicts == verdicts
