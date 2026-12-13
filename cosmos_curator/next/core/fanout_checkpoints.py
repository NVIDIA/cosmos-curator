# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable 1-to-N fan-out checkpoint manager, filter, and resume-drift helpers for Ray Data.

In a 1-to-N plan, one discovered input work item (such as ``source_id``) fans out
into ``subitem_count`` independent output rows (each carrying a distinct non-null
``subitem_id``), or a single outcome row with ``subitem_count == 0`` and null
``subitem_id`` (for empty, rejected, or terminal-error outcomes).

Ray's two-phase file-sink checkpoint writer reads a single internal struct column
(``__curator_fanout_checkpoint_id__<id_column>``) containing
``(item_id, subitem_id, subitem_count)`` before each staged file is written, and
``StagedResultsDatasink`` strips that internal column from the staged Arrow IPC
file. Using an Arrow struct avoids delimiter collisions on arbitrary string IDs
and keeps ``subitem_id`` nullable and ``subitem_count`` typed as ``int64``;
prefixing the column name carries the recipe's ``id_column`` so
``FanOutCheckpointManager`` and ``FanOutCheckpointFilter`` remain static,
importable Ray classes without repeating the column name on every row.

On resume, ``FanOutCheckpointManager`` runs Ray's pending-checkpoint cleanup,
compacts committed checkpoint rows per item in distributed Ray tasks, fails fast
on contradictory checkpoints, and passes the compacted Arrow block ref directly
to ``FanOutCheckpointFilter``. Completed items are dropped at ``Read`` before
media download. Surviving rows carry a nullable ``fanout_resume`` struct so
recipes can skip committed subitems and detect drift at the fan-out boundary.
"""

import functools
import time
from collections.abc import Collection, Sequence
from typing import Any, TypedDict, cast

import attrs
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import ray
from loguru import logger
from ray.data.block import Block, BlockAccessor, BlockMetadata, Schema
from ray.data.checkpoint import CheckpointConfig, CheckpointFilter
from ray.data.context import DataContext
from ray.types import ObjectRef

from cosmos_curator.next.core.ray_checkpoints import FileCheckpointManager
from cosmos_curator.next.core.recovery_workspace import CheckpointHooks

# Prefix for the internal struct column written to Ray's checkpoint Parquet files and stripped from staged IPC files.
FANOUT_CHECKPOINT_COLUMN_PREFIX = "__curator_fanout_checkpoint_id__"
FANOUT_RESUME_COLUMN = "fanout_resume"
FANOUT_RESUME_FIELD = pa.field(
    FANOUT_RESUME_COLUMN,
    pa.struct(
        [
            pa.field("expected_subitem_count", pa.int64(), nullable=False),
            pa.field("completed_subitem_ids", pa.list_(pa.field("item", pa.string(), nullable=False)), nullable=False),
        ]
    ),
)

_ITEM_ID_FIELD = "item_id"
_SUBITEM_ID_FIELD = "subitem_id"
_SUBITEM_COUNT_FIELD = "subitem_count"
# Conservative multiplier from compacted Arrow bytes to Python frozenset/dict memory on filter actors.
_PYTHON_LOOKUP_OVERHEAD = 4

FANOUT_CHECKPOINT_KEY_TYPE = pa.struct(
    [
        pa.field(_ITEM_ID_FIELD, pa.string(), nullable=False),
        pa.field(_SUBITEM_ID_FIELD, pa.string(), nullable=True),
        pa.field(_SUBITEM_COUNT_FIELD, pa.int64(), nullable=False),
    ]
)
_UNPACKED_SCHEMA = pa.schema(
    [
        pa.field(_ITEM_ID_FIELD, pa.large_string(), nullable=False),
        pa.field(_SUBITEM_ID_FIELD, pa.large_string(), nullable=True),
        pa.field(_SUBITEM_COUNT_FIELD, pa.int64(), nullable=False),
    ]
)
# Only checkpointed items appear here. An item with no remaining resume state is complete.
_COMPACTED_SCHEMA = pa.schema([_UNPACKED_SCHEMA.field(_ITEM_ID_FIELD), FANOUT_RESUME_FIELD])


class FanOutResume(TypedDict):
    """A partial item's progress, as returned by Arrow rows or Ray's NumPy batches."""

    expected_subitem_count: int
    completed_subitem_ids: Collection[str]


def fanout_checkpoint_column(item_id_column: str) -> str:
    """Return the internal checkpoint column name encoding the recipe's ``item_id_column``."""
    if not item_id_column:
        msg = "Fan-out checkpoint column requires a non-empty item_id_column"
        raise ValueError(msg)
    return f"{FANOUT_CHECKPOINT_COLUMN_PREFIX}{item_id_column}"


def parse_fanout_checkpoint_column(checkpoint_column: str | None) -> str:
    """Extract the recipe's ``item_id_column`` from an internal fan-out checkpoint column name."""
    if (
        not checkpoint_column
        or not checkpoint_column.startswith(FANOUT_CHECKPOINT_COLUMN_PREFIX)
        or len(checkpoint_column) == len(FANOUT_CHECKPOINT_COLUMN_PREFIX)
    ):
        msg = f"Invalid fan-out checkpoint column name: {checkpoint_column!r}"
        raise ValueError(msg)
    return checkpoint_column.removeprefix(FANOUT_CHECKPOINT_COLUMN_PREFIX)


def validate_fanout_rows(
    table: pa.Table,
    *,
    item_id_column: str,
    subitem_id_column: str,
    subitem_count_column: str,
) -> None:
    """Verify per-row fan-out invariants before rows are staged or checkpointed.

    Every row must have a non-null ``item_id`` and non-null
    ``subitem_count >= 0``. Empty/rejected/error outcome rows
    (``subitem_count == 0``) must have a null ``subitem_id``; subitem rows
    (``subitem_count > 0``) must have a non-null ``subitem_id``.
    """
    if table.num_rows == 0:
        return
    ids = table[item_id_column]
    if ids.null_count:
        msg = f"Fan-out rows contain null {item_id_column} values"
        raise ValueError(msg)
    counts = table[subitem_count_column]
    if counts.null_count:
        msg = f"Fan-out rows contain null {subitem_count_column} values"
        raise ValueError(msg)
    if pc.any(pc.less(counts, 0)).as_py():
        msg = f"Fan-out rows require non-negative {subitem_count_column}"
        raise ValueError(msg)
    subitems = table[subitem_id_column]
    is_outcome = pc.equal(counts, 0)
    subitem_is_valid = pc.is_valid(subitems)
    invalid_outcome = pc.and_(is_outcome, subitem_is_valid)
    if pc.any(invalid_outcome).as_py():
        msg = f"Fan-out outcome rows with {subitem_count_column} == 0 must have null {subitem_id_column}"
        raise ValueError(msg)
    invalid_subitem = pc.and_(pc.invert(is_outcome), pc.invert(subitem_is_valid))
    if pc.any(invalid_subitem).as_py():
        msg = f"Fan-out subitem rows with {subitem_count_column} > 0 must have non-null {subitem_id_column}"
        raise ValueError(msg)


def attach_fanout_checkpoint_column(
    table: pa.Table,
    *,
    item_id_column: str,
    subitem_id_column: str,
    subitem_count_column: str,
) -> pa.Table:
    """Append the internal struct checkpoint column consumed by Ray's two-phase writer."""
    # Build the key on the existing chunks without coalescing large payload columns.
    key_array = pc.make_struct(
        pc.cast(table[item_id_column], pa.string()),
        pc.cast(table[subitem_id_column], pa.string()),
        table[subitem_count_column],
        field_names=FANOUT_CHECKPOINT_KEY_TYPE.names,
        field_nullability=[field.nullable for field in FANOUT_CHECKPOINT_KEY_TYPE],
    )
    return table.append_column(
        pa.field(fanout_checkpoint_column(item_id_column), FANOUT_CHECKPOINT_KEY_TYPE, nullable=False),
        key_array,
    )


def attach_default_resume_column(table: pa.Table) -> pa.Table:
    """Keep fresh and resumed reads identical even when Ray omits the checkpoint filter."""
    # With pa.nulls, Arrow IPC serializes the entire nested string offsets buffer for every one-row read task.
    resume = pa.array([None] * table.num_rows, type=FANOUT_RESUME_FIELD.type)
    return table.append_column(FANOUT_RESUME_FIELD, resume)


@attrs.define
class FanOutItemProgress:
    """Check one item's rows, independently for committed checkpoints and staged results.

    Only a partial item needs its IDs. Once the count is satisfied, every
    further row is invalid, even if it names a previously unseen subitem.
    """

    item_id: str
    item_id_column: str = _ITEM_ID_FIELD
    subitem_id_column: str = _SUBITEM_ID_FIELD
    subitem_count_column: str = _SUBITEM_COUNT_FIELD
    expected_count: int | None = attrs.field(default=None, init=False)
    subitem_ids: set[str] | None = attrs.field(default=None, init=False)

    def record(self, subitem_id: str | None, count: int | None) -> None:
        """Accept one row in any order, rejecting contradictions as soon as they appear."""
        if count is None:
            msg = f"Fan-out {self.item_id_column} {self.item_id!r} has null {self.subitem_count_column}"
            raise ValueError(msg)
        if count < 0:
            msg = f"Negative {self.subitem_count_column} for {self.item_id_column} {self.item_id!r}: {count}"
            raise ValueError(msg)
        if (count == 0) != (subitem_id is None):
            msg = (
                f"Fan-out {self.item_id_column} {self.item_id!r} has {self.subitem_count_column}={count} "
                f"with {'null' if subitem_id is None else 'non-null'} {self.subitem_id_column}"
            )
            raise ValueError(msg)
        if self.expected_count is None:
            self.expected_count = count
            self.subitem_ids = set()
        elif count != self.expected_count:
            msg = (
                f"Inconsistent {self.subitem_count_column} for {self.item_id_column} {self.item_id!r}: "
                f"{sorted((self.expected_count, count))}"
            )
            raise ValueError(msg)
        elif self.subitem_ids is None:
            msg = (
                f"Duplicate empty/error outcome for {self.item_id_column} {self.item_id!r}"
                if count == 0
                else f"Extra {self.item_id_column} {self.item_id!r} row, exceeding {self.subitem_count_column}={count}"
            )
            raise ValueError(msg)

        if subitem_id is not None:
            if subitem_id in self.subitem_ids:
                msg = f"Duplicate {self.subitem_id_column} {subitem_id!r} for {self.item_id_column} {self.item_id!r}"
                raise ValueError(msg)
            self.subitem_ids.add(subitem_id)
        if len(self.subitem_ids) == count:
            self.subitem_ids = None


def aggregate_item_progress(
    item_id: str,
    subitem_ids: Sequence[str | None],
    subitem_counts: Sequence[int | None],
    *,
    item_id_column: str = _ITEM_ID_FIELD,
) -> FanOutResume | None:
    """Validate a checkpoint group and retain resume state only for a partial item."""
    progress = FanOutItemProgress(item_id, item_id_column)
    for subitem_id, count in zip(subitem_ids, subitem_counts, strict=True):
        progress.record(subitem_id, count)
    if progress.expected_count is None:
        msg = f"Invalid fan-out checkpoint records for {item_id_column} {item_id!r}"
        raise ValueError(msg)
    if progress.subitem_ids is None:
        return None
    return FanOutResume(
        expected_subitem_count=progress.expected_count, completed_subitem_ids=sorted(progress.subitem_ids)
    )


def filter_uncheckpointed_subitems(
    item_id: str,
    subitem_ids: Sequence[str],
    *,
    resume: FanOutResume | None,
) -> tuple[int, ...]:
    """Validate newly planned subitems against checkpointed resume state and return uncheckpointed indices.

    Pass ``resume=row["fanout_resume"]`` (null for a fresh item) for every
    surviving item. Pass ``subitem_ids=()`` for empty, rejected, or error
    outcomes. A changed count or a missing **checkpointed** ID fails recovery.
    Changes to IDs that were never checkpointed are undetectable, so recipes
    must plan subitem IDs deterministically across retries.
    """
    if any(subitem_id is None for subitem_id in subitem_ids):
        msg = f"Planned subitems for {item_id!r} contain a null subitem_id"
        raise ValueError(msg)
    planned = set(subitem_ids)
    if len(planned) != len(subitem_ids):
        msg = f"Planned subitems for {item_id!r} contain duplicate subitem_id values"
        raise ValueError(msg)

    if resume is None:
        return tuple(range(len(subitem_ids)))

    completed = resume.get("completed_subitem_ids")
    expected_subitem_count = resume.get("expected_subitem_count")
    if completed is None or len(completed) == 0 or expected_subitem_count is None or expected_subitem_count <= 0:
        msg = f"Partial item {item_id!r} requires non-empty completed_subitem_ids and a positive expected_subitem_count"
        raise ValueError(msg)
    completed_set = set(completed)
    if len(completed_set) != len(completed):
        msg = f"Item {item_id!r} carries duplicate completed_subitem_ids"
        raise ValueError(msg)
    if len(completed_set) >= expected_subitem_count:
        msg = (
            f"Completed item {item_id!r} ({len(completed_set)}/{expected_subitem_count} subitems) "
            "should have been filtered at Read"
        )
        raise ValueError(msg)
    if len(subitem_ids) != expected_subitem_count:
        msg = (
            f"Subitem count drifted for {item_id!r} on resume: "
            f"expected {expected_subitem_count} subitem(s), got {len(subitem_ids)}"
        )
        raise ValueError(msg)
    missing = sorted(completed_set - planned)
    if missing:
        msg = f"Checkpointed subitem IDs drifted for {item_id!r} on resume: missing {missing}"
        raise ValueError(msg)
    return tuple(index for index, subitem_id in enumerate(subitem_ids) if subitem_id not in completed_set)


def _unpack_fanout_keys(batch: pa.Table, *, id_column: str) -> pa.Table:
    """Extract typed fields from the struct checkpoint column for distributed grouping."""
    if batch.schema.get_field_index(id_column) < 0:
        msg = f"Committed checkpoint file is missing a unique column {id_column!r}"
        raise ValueError(msg)
    keys = batch[id_column]
    if keys.type != FANOUT_CHECKPOINT_KEY_TYPE:
        msg = f"Fan-out checkpoint column {id_column!r} must have type {FANOUT_CHECKPOINT_KEY_TYPE}, got {keys.type}"
        raise ValueError(msg)
    if keys.null_count:
        msg = f"Fan-out checkpoint column {id_column!r} contains null entries"
        raise ValueError(msg)
    # Widen string offsets before the group-by shuffle combines checkpoint files.
    return pa.Table.from_struct_array(keys).cast(_UNPACKED_SCHEMA)


def _compact_item_group(group: pa.Table, *, item_id_column: str = _ITEM_ID_FIELD) -> pa.Table:
    """Compact one item's committed checkpoint rows into one summary row and fail fast on corruption."""
    if group.num_rows == 0:
        return _COMPACTED_SCHEMA.empty_table()
    item_ids = pc.unique(group[_ITEM_ID_FIELD]).to_pylist()
    if len(item_ids) != 1:
        msg = f"Expected a single item_id per checkpoint group, found {len(item_ids)}"
        raise ValueError(msg)
    (item_id,) = item_ids
    resume = aggregate_item_progress(
        item_id,
        group[_SUBITEM_ID_FIELD].to_pylist(),
        group[_SUBITEM_COUNT_FIELD].to_pylist(),
        item_id_column=item_id_column,
    )
    return pa.table({_ITEM_ID_FIELD: [item_id], FANOUT_RESUME_COLUMN: [resume]}, schema=_COMPACTED_SCHEMA)


class FanOutCheckpointManager(FileCheckpointManager):
    """Ray Data ``CheckpointManager`` for 1-to-N fan-out checkpointing.

    Preserves Ray's two-phase file-sink pending-checkpoint cleanup, compacts
    committed rows per item in distributed Ray tasks, validates consistency, and
    passes the compacted Arrow block ref directly to ``FanOutCheckpointFilter``.
    """

    def __init__(self, checkpoint_config: CheckpointConfig, data_context: DataContext) -> None:
        """Initialize the manager and verify its encoded fan-out checkpoint column."""
        super().__init__(checkpoint_config, data_context)
        self._item_id_column = parse_fanout_checkpoint_column(self.id_column)
        self._compacted_size_bytes = 0

    def _preprocess_data_pipeline(self, checkpoint_ds: ray.data.Dataset) -> ray.data.Dataset:
        """Unpack struct keys and compact each item's committed rows into one summary row."""
        assert self.id_column is not None
        unpacked = checkpoint_ds.map_batches(
            functools.partial(_unpack_fanout_keys, id_column=self.id_column),
            batch_format="pyarrow",
            batch_size=None,
        )
        return unpacked.groupby(_ITEM_ID_FIELD).map_groups(
            functools.partial(_compact_item_group, item_id_column=self._item_id_column),
            batch_format="pyarrow",
        )

    def _validate_loaded_checkpoint(self, schema: Schema, metadata: BlockMetadata) -> None:
        base_schema = getattr(schema, "base_schema", schema)
        if metadata.num_rows and (not isinstance(base_schema, pa.Schema) or not base_schema.equals(_COMPACTED_SCHEMA)):
            msg = f"Unexpected compacted fan-out checkpoint schema: {schema}"
            raise ValueError(msg)
        self._compacted_size_bytes = int(metadata.size_bytes or 0)

    def load_checkpoint(
        self,
        data_file_dir: str | None = None,
        data_file_filesystem: pafs.FileSystem | None = None,
    ) -> tuple[ObjectRef[Any] | None, int]:
        """Clean pending checkpoints, compact committed progress, and return ``(block_ref, size_bytes)``."""
        start_t = time.perf_counter()
        self._compacted_size_bytes = 0
        loaded = self._load_checkpoint_block(data_file_dir, data_file_filesystem)
        if loaded is None:
            return None, 0
        block_ref, _schema = loaded
        size_bytes = self._compacted_size_bytes * _PYTHON_LOOKUP_OVERHEAD
        logger.info(
            "Loaded fan-out checkpoint in {:.2f}s (EstimatedBytes={})",
            time.perf_counter() - start_t,
            size_bytes,
        )
        return block_ref, size_bytes


class FanOutCheckpointFilter(CheckpointFilter):
    """Ray Data ``CheckpointFilter`` that drops completed items and annotates partial ones at ``Read``.

    Initialize ``fanout_resume`` with ``attach_default_resume_column``
    before the read: Ray omits this filter when no checkpoints exist.
    """

    def __init__(
        self,
        checkpoint_config: CheckpointConfig,
        checkpoint_ref: ObjectRef[Any] | None = None,
    ) -> None:
        """Fetch the compacted Arrow block once per filter actor and build lookup tables."""
        super().__init__(checkpoint_config, checkpoint_ref)
        self._item_id_column = parse_fanout_checkpoint_column(self.id_column)
        if checkpoint_ref is None:
            msg = "FanOutCheckpointFilter requires a checkpoint_ref from FanOutCheckpointManager"
            raise ValueError(msg)
        compacted = ray.get(cast("ray.ObjectRef[Any]", checkpoint_ref))
        table = compacted if isinstance(compacted, pa.Table) else BlockAccessor.for_block(compacted).to_arrow()
        if not table.schema.equals(_COMPACTED_SCHEMA):
            msg = f"Unexpected compacted fan-out checkpoint schema: {table.schema}"
            raise ValueError(msg)
        completed_mask = table[FANOUT_RESUME_COLUMN].is_null()
        self._completed_item_ids: frozenset[str] = frozenset(table[_ITEM_ID_FIELD].filter(completed_mask).to_pylist())
        partials = table.filter(pc.invert(completed_mask))
        self._partial_items: dict[str, FanOutResume] = dict(
            zip(partials[_ITEM_ID_FIELD].to_pylist(), partials[FANOUT_RESUME_COLUMN].to_pylist(), strict=True)
        )

    def filter_rows_for_block(self, block: Block) -> Block:
        """Drop completed items and set ``fanout_resume`` only for partially completed items."""
        table = block if isinstance(block, pa.Table) else BlockAccessor.for_block(block).to_arrow()
        item_column = self._item_id_column
        if item_column not in table.schema.names:
            msg = f"Input block is missing fan-out item ID column {item_column!r}"
            raise ValueError(msg)
        resume_index = table.schema.get_field_index(FANOUT_RESUME_COLUMN)
        if resume_index < 0:
            msg = "Fan-out reads must initialize fanout_resume with attach_default_resume_column"
            raise ValueError(msg)

        item_ids = table[item_column].to_pylist()
        completed_ids = self._completed_item_ids
        if completed_ids:
            keep_mask = [item_id not in completed_ids for item_id in item_ids]
            if not any(keep_mask):
                return table.slice(0, 0)
            if not all(keep_mask):
                table = table.filter(pa.array(keep_mask, type=pa.bool_()))
                item_ids = table[item_column].to_pylist()

        partials = [self._partial_items.get(item_id) for item_id in item_ids]
        if not any(partials):
            return table
        return table.set_column(resume_index, FANOUT_RESUME_FIELD, pa.array(partials, type=FANOUT_RESUME_FIELD.type))


def fanout_checkpoint_plan(
    *, item_id_column: str, subitem_id_column: str, subitem_count_column: str
) -> tuple[str, CheckpointHooks]:
    """Pair the checkpoint column with the hooks that write and recover its composite keys."""
    return fanout_checkpoint_column(item_id_column), CheckpointHooks(
        checkpoint_manager_cls=FanOutCheckpointManager,
        checkpoint_filter_cls=FanOutCheckpointFilter,
        prepare_block=functools.partial(
            attach_fanout_checkpoint_column,
            item_id_column=item_id_column,
            subitem_id_column=subitem_id_column,
            subitem_count_column=subitem_count_column,
        ),
    )
