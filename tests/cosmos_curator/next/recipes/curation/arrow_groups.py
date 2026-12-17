# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arrow equivalents of the Ray Data grouping operations used in Curate tests."""

from collections.abc import Sequence

import pyarrow as pa

from cosmos_curator.next.recipes.curation.columns import RAY_COUNT_COLUMN


def split_by(table: pa.Table, columns: Sequence[str]) -> list[pa.Table]:
    """Split a table by key, preserving row order within each group."""
    keys = zip(*(table.column(name).to_pylist() for name in columns), strict=True)
    groups: dict[tuple[object, ...], list[int]] = {}
    for index, key in enumerate(keys):
        groups.setdefault(key, []).append(index)
    return [table.take(rows) for rows in groups.values()]


def count_table(table: pa.Table, columns: Sequence[str]) -> pa.Table:
    """Reduce a table to per-key counts under Ray Data's own ``count()`` column name."""
    counted = table.group_by(list(columns)).aggregate([([], "count_all")])
    payload: dict[str, pa.ChunkedArray] = {name: counted.column(name) for name in columns}
    payload[RAY_COUNT_COLUMN] = counted.column("count_all")
    return pa.table(payload)
