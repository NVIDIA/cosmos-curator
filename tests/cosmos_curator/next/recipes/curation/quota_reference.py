# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Round-robin reference for the two levels of fairness quotas."""

from collections.abc import Hashable, Sequence

import numpy as np

from cosmos_curator.next.recipes.curation.fairness import Level2Key, _pair_digest_keys, residual_ranks


def _reference_level[K: Hashable](keys_in_order: Sequence[K], capacity: dict[K, int], target: int) -> dict[K, int]:
    """Give each group one row per round in residual order until the budget is exhausted."""
    quota = dict.fromkeys(keys_in_order, 0)
    remaining = min(target, sum(capacity.values()))
    while remaining > 0:
        progressed = False
        for key in keys_in_order:
            if remaining == 0:
                break
            if quota[key] < capacity[key]:
                quota[key] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return quota


def _by_residual[K: Hashable](keys_in_order: Sequence[K], digest_keys: Sequence[str], seed: int) -> list[K]:
    """Share the production tie-break while computing the allocation independently."""
    ranks = residual_ranks(list(digest_keys), seed)
    return [keys_in_order[index] for index in np.argsort(ranks, kind="stable")]


def reference_quotas(counts: dict[Level2Key, int], target: int, residual_seed: int = 0) -> dict[Level2Key, int]:
    """Allocate by round-robin over tasks, then over the cells within each task."""
    level1: dict[str, int] = {}
    for (parent, _child), count in counts.items():
        level1[parent] = level1.get(parent, 0) + count
    parents_ascending = sorted(level1)
    level1_quota = _reference_level(
        _by_residual(parents_ascending, parents_ascending, residual_seed),
        level1,
        target,
    )

    result: dict[Level2Key, int] = {}
    for parent in parents_ascending:
        children = {key: count for key, count in counts.items() if key[0] == parent}
        cells_ascending = sorted(children)
        result.update(
            _reference_level(
                _by_residual(cells_ascending, _pair_digest_keys(cells_ascending), residual_seed),
                children,
                level1_quota[parent],
            )
        )
    return result
