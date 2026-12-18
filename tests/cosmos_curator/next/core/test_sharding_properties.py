# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for shared work-unit sharding."""

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from cosmos_curator.next.core.sharding import ShardConfig

_WORK_UNIT_IDS = st.one_of(
    st.integers(min_value=0, max_value=10_000),
    st.integers(min_value=-(10**12), max_value=10**12),
    st.integers(min_value=0, max_value=2**63 - 1),
)


@given(
    count=st.integers(min_value=1, max_value=64),
    universe=st.lists(_WORK_UNIT_IDS, min_size=0, max_size=80),
)
def test_shards_form_pairwise_disjoint_complete_partition(
    count: int,
    universe: list[int],
) -> None:
    """Across one count, every work unit has exactly one owner with no gaps or overlaps."""
    shards = [ShardConfig(count=count, index=index) for index in range(count)]
    for uid in universe:
        owners = [shard.index for shard in shards if shard.owns(uid)]
        assert owners == [uid % count]


@given(
    count=st.integers(min_value=2, max_value=10**12),
    work_unit_id=_WORK_UNIT_IDS,
    other_offset=st.integers(min_value=1, max_value=10**12),
)
def test_large_shard_counts_assign_unique_residue_owner(
    count: int,
    work_unit_id: int,
    other_offset: int,
) -> None:
    """Even for huge shard counts, only the exact modulo residue shard claims work_unit_id."""
    owner_index = work_unit_id % count
    other_index = (owner_index + 1 + (other_offset % (count - 1))) % count
    assert other_index != owner_index

    assert ShardConfig(count=count, index=owner_index).owns(work_unit_id) is True
    assert ShardConfig(count=count, index=other_index).owns(work_unit_id) is False


@given(
    count=st.integers(min_value=1, max_value=64),
    base=st.integers(min_value=0, max_value=10**12),
    length=st.integers(min_value=0, max_value=500),
)
def test_contiguous_work_range_is_balanced_within_one_unit(
    count: int,
    base: int,
    length: int,
) -> None:
    """Contiguous id ranges divide across shards with sizes differing by at most one."""
    shards = [ShardConfig(count=count, index=i) for i in range(count)]
    sizes = [sum(1 for uid in range(base, base + length) if shard.owns(uid)) for shard in shards]
    q, r = divmod(length, count)

    assert sum(sizes) == length
    assert max(sizes) - min(sizes) <= 1
    assert all(size in (q, q + 1) for size in sizes)
    assert sizes.count(q + 1) == r


@given(
    count_a=st.integers(min_value=1, max_value=10**6),
    count_b=st.integers(min_value=1, max_value=10**6),
    data=st.data(),
)
def test_identity_and_label_are_injective_and_round_trip(
    count_a: int,
    count_b: int,
    data: st.DataObject,
) -> None:
    """Distinct scopes produce distinct labels and recovery-identity dicts and round-trip cleanly."""
    index_a = data.draw(st.integers(min_value=0, max_value=count_a - 1))
    index_b = data.draw(st.integers(min_value=0, max_value=count_b - 1))
    shard_a = ShardConfig(count=count_a, index=index_a)
    shard_b = ShardConfig(count=count_b, index=index_b)

    assert shard_a.label == f"{index_a}/{count_a}"
    assert ShardConfig.model_validate(shard_a.identity()) == shard_a

    same = (count_a, index_a) == (count_b, index_b)
    assert (shard_a.identity() == shard_b.identity()) is same
    assert (shard_a.label == shard_b.label) is same


@given(
    non_positive_count=st.integers(min_value=-1000, max_value=0),
    valid_count=st.integers(min_value=1, max_value=1000),
    negative_index=st.integers(min_value=-1000, max_value=-1),
    overshoot=st.integers(min_value=0, max_value=1000),
)
def test_invalid_shard_configurations_are_rejected(
    non_positive_count: int,
    valid_count: int,
    negative_index: int,
    overshoot: int,
) -> None:
    """Non-positive counts, negative indices, and index >= count fail validation."""
    with pytest.raises(ValidationError):
        ShardConfig(count=non_positive_count, index=0)
    with pytest.raises(ValidationError):
        ShardConfig(count=valid_count, index=negative_index)
    with pytest.raises(ValidationError):
        ShardConfig(count=valid_count, index=valid_count + overshoot)
