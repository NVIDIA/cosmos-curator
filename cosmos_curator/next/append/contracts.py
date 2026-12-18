# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recipe-facing append declarations: the data contract and its bindings.

Recipes describe their work items, staged item results, appended rows, result
contract, validation, and expansion (or opt-in 1-to-N fan-out staging) in an
``AppendSpec``. ``AppendBindings`` binds the spec to one invocation's table,
staging root, and execution settings; ``run_append`` does the rest.
"""

import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import attrs
import pyarrow as pa
import pyarrow.compute as pc

from cosmos_curator.next.append.config import AppendExecutionConfig
from cosmos_curator.next.core.fanout_checkpoints import (
    FANOUT_RESUME_COLUMN,
    fanout_checkpoint_column,
    validate_fanout_rows,
)
from cosmos_curator.next.core.ray_checkpoints import VALIDATION_BATCH_SIZE
from cosmos_curator.next.core.recovery_bindings import RecoveryBindings
from cosmos_curator.next.utils.identity import canonical_digest, json_snapshot


@attrs.frozen
class DeferredItems:
    """Discover IDs first when the full input rows are expensive to read.

    ``ids`` contains only the spec's ID field. ``load`` receives the selected IDs
    in order and must return exactly those items in ``input_fields`` from the
    same source snapshot. Only the complete items enter recovery state.
    """

    ids: pa.Table
    load: Callable[[Sequence[str]], pa.Table]


@attrs.frozen
class FanOutSpec:
    """Opt-in 1-to-N fan-out checkpointing and flat staged-row coverage contract.

    Each discovered work item expands during processing into either
    ``subitem_count_column`` independent output rows with distinct non-null
    ``subitem_id_column`` values, or one outcome row with count ``0`` and a null
    ``subitem_id_column`` (for empty, rejected, or terminal-error outcomes).
    Staged rows are already flat and pack directly into Lance fragments at
    publication; ``subitem_count_column`` is dropped unless it also belongs to
    ``output_fields``.
    """

    subitem_id_column: str
    subitem_count_column: str


@attrs.frozen
class AppendSpec:
    """Recipe-owned work items, item results, appended rows, and result contract: the complete data contract.

    ``id_column`` names one work item. Every appended row carries it, so it is a
    non-null string in all three schemas. ``input_fields`` is the schema of the
    discovered work items, which processing reads; recovery saves a selection's
    items in Arrow IPC, preserving nested types and floating-point values.
    Discovered items may carry other metadata, such as a source table's;
    validation replaces it with the declared schema's. ``result_fields`` holds
    staged terminal results before publication: one row per item in 1-to-1 mode,
    or already-flat rows (one per subitem, or one count-0 outcome row) when
    ``fan_out`` is configured. ``output_fields`` is the schema of the rows this
    producer appends; the producer owns the table they form.
    ``result_contract`` holds only result-defining settings, snapshotted as JSON;
    it binds the table, scopes recovery compatibility, and identifies provenance.
    ``owner`` is the recipe kind, which publication records as ``kind``.

    ``validate_batch`` receives Arrow record batches of at most
    ``VALIDATION_BATCH_SIZE`` staged rows in their canonical types. Every row
    claims to be terminal; reject any that is not. In 1-to-1 mode, ``expand``
    turns a table of validated item results into the rows to append, in
    ``output_fields``; every item must contribute at least one row, including
    empty outcomes and terminal errors, and ``expand`` may yield several tables
    to bound memory. In ``fan_out`` mode, staged rows are already flat, so
    ``expand`` must be omitted and publication packs them directly into Lance
    fragments after proving per-item completeness. Validation and expansion must
    depend only on the result contract: tables and workspaces are keyed by it,
    not by code, so changes require a result-contract version change.

    ``error_column`` optionally names a nullable string field shared by results
    and appended rows whose value marks a terminal error, such as a missing
    source. Publication counts items with terminal errors; canonical rows
    preserve their diagnostics. Which failures are terminal remains the recipe's
    decision; retryable failures must propagate without a result.

    Processing emits canonical ``result_fields`` rows, also exposed as
    ``ProcessingScope.result_schema``. The shared writer stages them unchanged;
    recipes do not manage storage types. Recovery identity includes the input,
    result, and output schemas and the declared ID, error, and fan-out settings
    automatically. The table binding also names ``id_column``, so current rows
    keep one meaning for their IDs.
    """

    owner: str
    id_column: str
    input_fields: pa.Schema
    result_fields: pa.Schema
    output_fields: pa.Schema
    _result_contract_json: str = attrs.field(alias="result_contract", converter=json_snapshot)
    validate_batch: Callable[[pa.RecordBatch], None]
    expand: Callable[[pa.Table], Iterable[pa.Table]] | None = None
    error_column: str | None = None
    fan_out: FanOutSpec | None = None

    def __attrs_post_init__(self) -> None:
        """Reject malformed append contracts before any processing begins."""
        if not self.owner:
            msg = "Append publication requires an owner"
            raise ValueError(msg)
        schemas = (self.input_fields, self.result_fields, self.output_fields)
        for schema in schemas:
            if len(schema.names) != len(set(schema.names)):
                msg = "Append schemas require unique field names"
                raise ValueError(msg)
            if self.id_column not in schema.names:
                msg = "Work items, item results, and appended rows must all carry the item ID"
                raise ValueError(msg)
        id_field = self.input_fields.field(self.id_column)
        if (
            not (pa.types.is_string(id_field.type) or pa.types.is_large_string(id_field.type))
            or id_field.nullable
            or any(not schema.field(self.id_column).equals(id_field) for schema in schemas)
        ):
            msg = "The item ID must be the same non-null string field in every append schema"
            raise ValueError(msg)
        self._validate_errors()
        self._validate_fan_out()

    def _validate_errors(self) -> None:
        if self.error_column is None:
            return
        names = self.result_fields.names
        if self.error_column == self.id_column or self.error_column not in names:
            msg = "The error column must be an item result field other than the item ID"
            raise ValueError(msg)
        error_field = self.result_fields.field(self.error_column)
        if not error_field.nullable or not (
            pa.types.is_string(error_field.type) or pa.types.is_large_string(error_field.type)
        ):
            msg = "The error column must be a nullable string; null marks a result without a terminal error"
            raise ValueError(msg)
        if self.error_column not in self.output_fields.names or not self.output_fields.field(self.error_column).equals(
            error_field
        ):
            msg = "The error column must also be preserved in the appended rows"
            raise ValueError(msg)

    def _validate_fan_out(self) -> None:
        if self.fan_out is None:
            if self.expand is None:
                msg = "Append publication requires expand unless fan_out is configured"
                raise ValueError(msg)
            return
        if self.expand is not None:
            msg = "Fan-out append stages already-flat rows and must not specify expand"
            raise ValueError(msg)
        self._validate_fan_out_names(self.fan_out)
        self._validate_fan_out_schemas(self.fan_out)

    def _validate_fan_out_names(self, fan_out: FanOutSpec) -> None:
        subitem_col = fan_out.subitem_id_column
        count_col = fan_out.subitem_count_column
        if not subitem_col or not count_col or subitem_col == count_col:
            msg = "Fan-out requires distinct non-empty subitem_id_column and subitem_count_column names"
            raise ValueError(msg)
        checkpoint_col = fanout_checkpoint_column(self.id_column)
        forbidden = {self.id_column, self.error_column, checkpoint_col, FANOUT_RESUME_COLUMN}
        if subitem_col in forbidden or count_col in forbidden:
            msg = (
                "Fan-out subitem_id_column and subitem_count_column must be distinct "
                "from item ID, error, and internal columns"
            )
            raise ValueError(msg)
        if FANOUT_RESUME_COLUMN in self.input_fields.names:
            msg = f"Fan-out input_fields cannot predefine reserved resume column {FANOUT_RESUME_COLUMN!r}"
            raise ValueError(msg)
        if checkpoint_col in self.result_fields.names or checkpoint_col in self.output_fields.names:
            msg = f"Fan-out schemas cannot predefine internal checkpoint column {checkpoint_col!r}"
            raise ValueError(msg)

    def _validate_fan_out_schemas(self, fan_out: FanOutSpec) -> None:
        subitem_col = fan_out.subitem_id_column
        count_col = fan_out.subitem_count_column
        if subitem_col not in self.result_fields.names:
            msg = "Fan-out result_fields must declare the subitem_id_column"
            raise ValueError(msg)
        subitem_field = self.result_fields.field(subitem_col)
        if not subitem_field.nullable or not (
            pa.types.is_string(subitem_field.type) or pa.types.is_large_string(subitem_field.type)
        ):
            msg = "Fan-out subitem_id_column must be a nullable string field"
            raise ValueError(msg)
        if count_col not in self.result_fields.names:
            msg = "Fan-out result_fields must declare the subitem_count_column"
            raise ValueError(msg)
        count_field = self.result_fields.field(count_col)
        if count_field.nullable or not pa.types.is_int64(count_field.type):
            msg = "Fan-out subitem_count_column must be a non-null int64 field in result_fields"
            raise ValueError(msg)
        projected_result = (
            self.result_fields
            if count_col in self.output_fields.names
            else self.result_fields.remove(self.result_fields.get_field_index(count_col))
        )
        if not projected_result.equals(self.output_fields, check_metadata=True):
            msg = (
                "Fan-out result_fields must match output_fields exactly "
                "(aside from an optional staging-only subitem_count_column)"
            )
            raise ValueError(msg)

    @property
    def result_contract(self) -> dict[str, Any]:
        """Return an independent copy of the result-defining settings."""
        return dict(json.loads(self._result_contract_json))

    @property
    def contract_digest(self) -> str:
        """Identify the result-defining settings in the table binding, provenance, and run summaries."""
        return canonical_digest(self.result_contract)


def _required_nulls(field: pa.Field, values: pa.ChunkedArray, path: str) -> Iterator[str]:
    if not field.nullable and values.null_count:
        yield path
    if pa.types.is_struct(field.type):
        present = values.drop_null()
        for index, child in enumerate(field.type):
            yield from _required_nulls(child, pc.struct_field(present, index), f"{path}.{child.name}")
    elif pa.types.is_list(field.type) or pa.types.is_large_list(field.type) or pa.types.is_fixed_size_list(field.type):
        yield from _required_nulls(field.type.value_field, pc.list_flatten(values), f"{path}[]")


def validate_required_fields(table: pa.Table, *, subject: str) -> None:
    """Check actual values, including required children of present structs and lists, not just Arrow nullability."""
    null_fields = [path for field in table.schema for path in _required_nulls(field, table[field.name], field.name)]
    if null_fields:
        msg = f"{subject} fields must be non-null: {null_fields}"
        raise ValueError(msg)


def canonical_results(staged: pa.Table, spec: AppendSpec) -> pa.Table:
    """Validate staged rows as terminal results in their canonical types.

    Processing applies this before Ray checkpoints a row's ID, so every
    checkpointed result can be published. Publication applies it again.
    """
    if not staged.schema.equals(spec.result_fields, check_metadata=True):
        msg = "Staged results do not match the append's result schema"
        raise ValueError(msg)
    if spec.fan_out is not None:
        validate_fanout_rows(
            staged,
            item_id_column=spec.id_column,
            subitem_id_column=spec.fan_out.subitem_id_column,
            subitem_count_column=spec.fan_out.subitem_count_column,
        )
        validate_required_fields(staged, subject="Fan-out result")
    for batch in staged.to_batches(max_chunksize=VALIDATION_BATCH_SIZE):
        spec.validate_batch(batch)
    return staged


def expanded_rows(results: pa.Table, spec: AppendSpec) -> Iterator[pa.Table]:
    """Turn validated staged results into rows matching ``spec.output_fields``.

    In 1-to-1 mode, expands each item result and requires at least one durable
    row per item (including empty outcomes and terminal errors). In fan-out
    mode, staged rows are already flat and are projected directly to
    ``output_fields`` (dropping ``subitem_count_column`` when staging-only).
    """
    if spec.fan_out is not None:
        yield results.select(spec.output_fields.names)
        return
    assert spec.expand is not None
    item_ids = results[spec.id_column].combine_chunks()
    covered: set[str] = set()
    expanded = False
    for rows in spec.expand(results):
        try:
            canonical = rows.select(spec.output_fields.names).cast(spec.output_fields)
        except (KeyError, pa.ArrowInvalid, pa.ArrowTypeError) as exc:
            msg = "Expanded rows do not match the producer's output fields"
            raise ValueError(msg) from exc
        if canonical.num_columns != rows.num_columns:
            msg = "Expanded rows contain fields the producer does not own"
            raise ValueError(msg)
        named = pc.is_in(canonical[spec.id_column], value_set=item_ids)
        if canonical.num_rows and not pc.all(named).as_py():
            msg = f"Expanded rows name a {spec.id_column} outside the expanded item results"
            raise ValueError(msg)
        expanded = True
        covered.update(pc.unique(canonical[spec.id_column]).to_pylist())
        yield canonical
    if covered != set(item_ids.to_pylist()):
        msg = "Every selected item must expand to at least one row, including empty outcomes and terminal errors"
        raise ValueError(msg)
    if not expanded:
        yield spec.output_fields.empty_table()


@attrs.frozen
class AppendBindings(RecoveryBindings):
    """Bind a spec to one invocation's table, staging root, and execution settings.

    The spec says what is produced; the bindings say where and how. Only ``spec``
    and the table's identity contribute to recovery compatibility. ``execution``
    holds the recipe's shared tuning, which never enters the manifest; storage
    credentials are resolved at runtime from its profile.
    """

    uri: str
    spec: AppendSpec
    staging_root: str
    execution: AppendExecutionConfig
