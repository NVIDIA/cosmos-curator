# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for fan-out checkpoint keys, compaction, filter behavior, and drift detection."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ray.data.block import BlockAccessor, BlockMetadata
from ray.data.checkpoint import CheckpointConfig
from ray.data.context import DataContext

from cosmos_curator.next.core import fanout_checkpoints as fc


def _fanout_table(rows: list[dict[str, object]], *, item_col: str = "item_id") -> pa.Table:
    schema = pa.schema(
        [
            pa.field(item_col, pa.string(), nullable=False),
            pa.field("subitem_id", pa.string(), nullable=True),
            pa.field("subitem_count", pa.int64(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def test_validate_fanout_rows_accepts_valid_subitems_and_outcomes() -> None:
    """Valid subitem rows, empty/error outcomes, and empty tables pass per-row validation."""
    table = _fanout_table(
        [
            {"item_id": "s1", "subitem_id": "s1:0", "subitem_count": 2},
            {"item_id": "s1", "subitem_id": "s1:1", "subitem_count": 2},
            {"item_id": "s2", "subitem_id": None, "subitem_count": 0},
        ]
    )
    fc.validate_fanout_rows(
        table, item_id_column="item_id", subitem_id_column="subitem_id", subitem_count_column="subitem_count"
    )
    fc.validate_fanout_rows(
        table.slice(0, 0),
        item_id_column="item_id",
        subitem_id_column="subitem_id",
        subitem_count_column="subitem_count",
    )


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (
            pa.table(
                {
                    "item_id": pa.array([None], type=pa.string()),
                    "subitem_id": pa.array([None], type=pa.string()),
                    "subitem_count": pa.array([0], type=pa.int64()),
                }
            ),
            "null item_id",
        ),
        (
            pa.table(
                {
                    "item_id": pa.array(["s1"], type=pa.string()),
                    "subitem_id": pa.array(["s1:0"], type=pa.string()),
                    "subitem_count": pa.array([None], type=pa.int64()),
                }
            ),
            "null subitem_count",
        ),
        (
            _fanout_table([{"item_id": "s1", "subitem_id": "s1:0", "subitem_count": -1}]),
            "non-negative subitem_count",
        ),
        (
            _fanout_table([{"item_id": "s1", "subitem_id": "s1:0", "subitem_count": 0}]),
            "subitem_count == 0 must have null subitem_id",
        ),
        (
            _fanout_table([{"item_id": "s1", "subitem_id": None, "subitem_count": 2}]),
            "subitem_count > 0 must have non-null subitem_id",
        ),
    ],
    ids=["null-item", "null-count", "negative-count", "zero-with-subitem", "positive-without-subitem"],
)
def test_validate_fanout_rows_rejects_malformed_rows(table: pa.Table, message: str) -> None:
    """Malformed fan-out rows fail before checkpointing."""
    with pytest.raises(ValueError, match=message):
        fc.validate_fanout_rows(
            table, item_id_column="item_id", subitem_id_column="subitem_id", subitem_count_column="subitem_count"
        )


@pytest.mark.parametrize("item_col", ["source_id", "subitem_id", "subitem_count"])
def test_struct_checkpoint_keys_handle_delimiters_and_round_trip_through_parquet(item_col: str, tmp_path: Path) -> None:
    """Pipe characters and item_id_column names colliding with struct fields round-trip cleanly."""
    schema = pa.schema(
        [
            pa.field(item_col, pa.string(), nullable=False),
            pa.field("span_id", pa.string(), nullable=True),
            pa.field("total_spans", pa.int64(), nullable=False),
        ]
    )
    table = pa.Table.from_pylist(
        [
            {item_col: "a|b", "span_id": "x|y", "total_spans": 2},
            {item_col: "a|b", "span_id": "z|w", "total_spans": 2},
            {item_col: "c|d", "span_id": "p|0", "total_spans": 3},
            {item_col: "e|f", "span_id": None, "total_spans": 0},
        ],
        schema=schema,
    )
    checkpoint_col = fc.fanout_checkpoint_column(item_col)
    assert fc.parse_fanout_checkpoint_column(checkpoint_col) == item_col
    with_key = fc.attach_fanout_checkpoint_column(
        table, item_id_column=item_col, subitem_id_column="span_id", subitem_count_column="total_spans"
    )
    assert checkpoint_col in with_key.schema.names

    parquet_path = tmp_path / "checkpoint.parquet"
    pq.write_table(with_key.select([checkpoint_col]), str(parquet_path))
    reloaded = pq.read_table(str(parquet_path))

    unpacked = fc._unpack_fanout_keys(reloaded, id_column=checkpoint_col)
    groups = [
        fc._compact_item_group(
            unpacked.filter(pa.compute.equal(unpacked["item_id"], item_id)),
            item_id_column=item_col,
        )
        for item_id in ("a|b", "c|d", "e|f")
    ]
    compacted = pa.concat_tables(groups)
    assert compacted.schema.equals(fc._COMPACTED_SCHEMA)
    assert compacted.to_pylist() == [
        {"item_id": "a|b", "fanout_resume": None},
        {"item_id": "c|d", "fanout_resume": {"expected_subitem_count": 3, "completed_subitem_ids": ["p|0"]}},
        {"item_id": "e|f", "fanout_resume": None},
    ]


def test_attach_fanout_checkpoint_column_preserves_empty_schema() -> None:
    """Zero-row tables receive the exact typed struct checkpoint column."""
    empty = _fanout_table([])
    with_key = fc.attach_fanout_checkpoint_column(
        empty, item_id_column="item_id", subitem_id_column="subitem_id", subitem_count_column="subitem_count"
    )
    assert with_key.num_rows == 0
    column = fc.fanout_checkpoint_column("item_id")
    assert with_key.schema.field(column).type == fc.FANOUT_CHECKPOINT_KEY_TYPE
    assert fc._unpack_fanout_keys(with_key, id_column=column).equals(fc._UNPACKED_SCHEMA.empty_table())


def test_unpack_rejects_castable_but_incompatible_checkpoint_types() -> None:
    """Recovery must not turn a wrongly typed checkpoint into a valid ID and count."""
    column = fc.fanout_checkpoint_column("source")
    fields = list(fc.FANOUT_CHECKPOINT_KEY_TYPE)
    fields[2] = fields[2].with_type(pa.string())
    keys = pa.array([("s", "a", "1")], type=pa.struct(fields))
    with pytest.raises(ValueError, match="must have type"):
        fc._unpack_fanout_keys(pa.table({column: keys}), id_column=column)


@pytest.mark.parametrize("key", [None, (None, "a", 1), ("s", "a", None)])
def test_unpack_rejects_null_keys_and_required_fields(key: tuple[str | None, str, int | None] | None) -> None:
    """Arrow can hold nulls even when the declared field is non-nullable."""
    column = fc.fanout_checkpoint_column("source")
    keys = pa.array([key], type=fc.FANOUT_CHECKPOINT_KEY_TYPE)
    with pytest.raises(ValueError, match="null"):
        fc._unpack_fanout_keys(pa.table({column: keys}), id_column=column)


def test_checkpoint_keys_follow_chunked_ids_and_preserve_outcomes() -> None:
    """Different chunk boundaries and large-string IDs produce the same typed Parquet key."""
    table = pa.table(
        {
            "source": pa.chunked_array([["a"], ["a", "b"]], type=pa.large_string()),
            "span": pa.chunked_array([["x", "y"], [None]], type=pa.large_string()),
            "total": [2, 2, 0],
            "payload": pa.chunked_array([[1, 2], [3]]),
        }
    )
    keyed = fc.attach_fanout_checkpoint_column(
        table, item_id_column="source", subitem_id_column="span", subitem_count_column="total"
    )
    keys = keyed[fc.fanout_checkpoint_column("source")]
    assert keys.type == fc.FANOUT_CHECKPOINT_KEY_TYPE
    assert keys.num_chunks > 1
    assert keys.to_pylist() == [
        {"item_id": "a", "subitem_id": "x", "subitem_count": 2},
        {"item_id": "a", "subitem_id": "y", "subitem_count": 2},
        {"item_id": "b", "subitem_id": None, "subitem_count": 0},
    ]
    unpacked = fc._unpack_fanout_keys(keyed, id_column=fc.fanout_checkpoint_column("source"))
    assert unpacked.schema.equals(fc._UNPACKED_SCHEMA)
    assert unpacked.to_pylist() == keys.to_pylist()


def test_item_progress_discards_ids_but_rejects_late_rows() -> None:
    """Publication can free a finished item's IDs even when more files are still coming."""
    item = fc.FanOutItemProgress("source")
    with pytest.raises(ValueError, match="subitem_count=0 with non-null subitem_id"):
        item.record("invalid", 0)
    assert item.expected_count is None
    assert item.subitem_ids is None
    item.record("b", 2)
    assert item.expected_count == 2
    assert item.subitem_ids == {"b"}
    item.record("a", 2)
    assert item.expected_count == 2
    assert item.subitem_ids is None
    for extra in ("a", "c"):
        with pytest.raises(ValueError, match="exceeding subitem_count=2"):
            item.record(extra, 2)


@pytest.mark.parametrize(
    ("subitem_ids", "counts", "expected"),
    [
        ([None], [0], None),
        (["sp0", "sp1"], [2, 2], None),
        (["sp2", "sp0"], [3, 3], {"expected_subitem_count": 3, "completed_subitem_ids": ["sp0", "sp2"]}),
    ],
    ids=["empty-outcome", "all-subitems-complete", "partial-sorted"],
)
def test_aggregate_item_progress_classifies_complete_and_partial_items(
    subitem_ids: list[str | None], counts: list[int], expected: fc.FanOutResume | None
) -> None:
    """Completed items drop individual subitem IDs; partial items retain sorted completed subitems."""
    assert fc.aggregate_item_progress("item-1", subitem_ids, counts) == expected


@pytest.mark.parametrize(
    ("subitem_ids", "counts", "message"),
    [
        (["sp0", "sp1"], [2, 3], "Inconsistent subitem_count"),
        (["sp0", None], [1, 0], "Inconsistent subitem_count"),
        (["sp0"], [-1], "Negative subitem_count"),
        (["sp0"], [0], "subitem_count=0 with non-null subitem_id"),
        ([None, None], [0, 0], "Duplicate empty/error outcome"),
        (["sp0", None], [2, 2], "subitem_count=2 with null subitem_id"),
        (["sp0", "sp0"], [2, 2], "Duplicate subitem_id"),
        (["sp0", "sp1", "sp2"], [2, 2, 2], "exceeding subitem_count=2"),
        ([None], [None], "null subitem_count"),
    ],
    ids=[
        "inconsistent-counts",
        "mixed-outcome-and-subitem",
        "negative-count",
        "zero-with-subitem",
        "duplicate-empty-outcome",
        "positive-with-null-subitem",
        "duplicate-subitem",
        "too-many-subitems",
        "null-count",
    ],
)
def test_aggregate_item_progress_fails_fast_on_corrupt_checkpoints(
    subitem_ids: list[str | None], counts: list[int | None], message: str
) -> None:
    """Contradictory committed checkpoints fail immediately at load instead of silently resuming."""
    with pytest.raises(ValueError, match=message):
        fc.aggregate_item_progress("item-1", subitem_ids, counts)


def test_filter_uncheckpointed_subitems_skips_completed_and_detects_drift() -> None:
    """Fresh items keep every subitem; partial items skip committed subitems and fail loudly on drift."""
    assert fc.filter_uncheckpointed_subitems("s0", ["a", "b", "c"], resume=None) == (0, 1, 2)
    assert fc.filter_uncheckpointed_subitems("s0", [], resume=None) == ()
    resume = fc.FanOutResume(completed_subitem_ids=["c", "a"], expected_subitem_count=4)
    assert fc.filter_uncheckpointed_subitems("s1", ["a", "b", "c", "d"], resume=resume) == (1, 3)

    with pytest.raises(ValueError, match="Subitem count drifted"):
        fc.filter_uncheckpointed_subitems("s1", ["a", "b", "c"], resume=resume)

    with pytest.raises(ValueError, match="Subitem count drifted"):
        # Partially completed item becoming an empty/rejected/error outcome on retry must fail loudly.
        fc.filter_uncheckpointed_subitems("s1", [], resume=resume)

    with pytest.raises(ValueError, match="Checkpointed subitem IDs drifted"):
        fc.filter_uncheckpointed_subitems("s1", ["a", "b", "x", "d"], resume=resume)

    with pytest.raises(ValueError, match="duplicate subitem_id"):
        fc.filter_uncheckpointed_subitems("s1", ["a", "a"], resume=None)


@pytest.mark.parametrize(
    ("resume", "message"),
    [
        ({"completed_subitem_ids": ["a"]}, "positive expected_subitem_count"),
        ({"expected_subitem_count": 2}, "non-empty completed_subitem_ids"),
        ({"completed_subitem_ids": [], "expected_subitem_count": 2}, "non-empty completed_subitem_ids"),
        ({"completed_subitem_ids": ["a", "a"], "expected_subitem_count": 2}, "duplicate completed_subitem_ids"),
        ({"completed_subitem_ids": ["a", "b"], "expected_subitem_count": 2}, "should have been filtered at Read"),
    ],
)
def test_invalid_partial_resume_state_is_rejected(resume: fc.FanOutResume, message: str) -> None:
    """Incomplete or contradictory state must not cause a recipe to replay or skip work."""
    with pytest.raises(ValueError, match=message):
        fc.filter_uncheckpointed_subitems("s1", ["a", "b"], resume=resume)


def test_fanout_checkpoint_manager_returns_compacted_block_ref_directly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Manager passes the compacted Arrow block ref directly without a secondary state-builder task."""
    config = CheckpointConfig(
        id_column=fc.fanout_checkpoint_column("source_id"),
        checkpoint_path=str(tmp_path),
        delete_checkpoint_on_success=False,
    )
    manager = fc.FanOutCheckpointManager(config, DataContext.get_current())
    sentinel_ref = object()

    def fake_load(_data_dir: object = None, _fs: object = None) -> tuple[object, pa.Schema]:
        manager._validate_loaded_checkpoint(
            fc._COMPACTED_SCHEMA,
            BlockMetadata(num_rows=2, size_bytes=256, input_files=None, exec_stats=None),
        )
        return sentinel_ref, fc._COMPACTED_SCHEMA

    monkeypatch.setattr(manager, "_load_checkpoint_block", fake_load)
    ref, size_bytes = manager.load_checkpoint()
    assert ref is sentinel_ref
    assert size_bytes == 256 * fc._PYTHON_LOOKUP_OVERHEAD


def test_fanout_checkpoint_filter_drops_completed_and_annotates_partial_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Completed items drop at Read; partial and untouched rows share one typed resume column."""
    resume = fc.FanOutResume(expected_subitem_count=4, completed_subitem_ids=["p0", "p2"])
    compacted = pa.Table.from_pylist(
        [
            {"item_id": "done_subitems", "fanout_resume": None},
            {"item_id": "done_empty", "fanout_resume": None},
            {"item_id": "partial", "fanout_resume": resume},
        ],
        schema=fc._COMPACTED_SCHEMA,
    )
    sentinel_ref = object()
    monkeypatch.setattr(fc.ray, "get", lambda ref: compacted if ref is sentinel_ref else None)
    config = CheckpointConfig(
        id_column=fc.fanout_checkpoint_column("source_id"),
        checkpoint_path=str(tmp_path),
        delete_checkpoint_on_success=False,
    )
    ckpt_filter = fc.FanOutCheckpointFilter(config, sentinel_ref)  # type: ignore[arg-type]

    block = pa.table(
        {
            "source_id": pa.array(["done_subitems", "partial", "fresh", "done_empty"], type=pa.string()),
            "uri": pa.array(["u0", "u1", "u2", "u3"], type=pa.string()),
        }
    )
    with pytest.raises(ValueError, match="initialize fanout_resume"):
        ckpt_filter.filter_rows_for_block(block)
    block = fc.attach_default_resume_column(block)
    filtered = ckpt_filter.filter_rows_for_block(block)
    assert isinstance(filtered, pa.Table)
    assert filtered.schema.equals(block.schema, check_metadata=True)
    assert filtered.to_pylist() == [
        {"source_id": "partial", "uri": "u1", "fanout_resume": resume},
        {"source_id": "fresh", "uri": "u2", "fanout_resume": None},
    ]

    # Ray's default map_batches format returns nested IDs as NumPy arrays, not lists.
    batch = BlockAccessor.for_block(filtered).to_batch_format("numpy")
    partial, fresh = batch[fc.FANOUT_RESUME_COLUMN]
    assert fc.filter_uncheckpointed_subitems("partial", ["p0", "p1", "p2", "p3"], resume=partial) == (1, 3)
    assert fc.filter_uncheckpointed_subitems("fresh", ["f0", "f1"], resume=fresh) == (0, 1)

    # A block with only completed items yields zero rows with the same canonical schema.
    all_done = block.slice(0, 1)
    dropped = ckpt_filter.filter_rows_for_block(all_done)
    assert isinstance(dropped, pa.Table)
    assert dropped.num_rows == 0
    assert dropped.schema.equals(filtered.schema)

    untouched = block.slice(2, 1)
    assert ckpt_filter.filter_rows_for_block(untouched).equals(untouched, check_metadata=True)
