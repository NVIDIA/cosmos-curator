# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recipe-facing enrichment declarations: owned output fields, the data contract, and its bindings.

Recipes declare their outputs with ``owned_fields`` and describe their input,
result contract, and validation in an ``EnrichmentSpec``, which derives the
staged result schema. ``EnrichmentBindings`` binds the spec to one invocation's
table, staging root, and execution settings; ``run_enrichment`` does the rest.
"""

import json
from collections.abc import Callable, Sequence
from typing import Any

import attrs
import lance
import pyarrow as pa
import pyarrow.compute as pc

from cosmos_curator.next.core.lance_datasource import ROW_ADDRESS_FIELDS
from cosmos_curator.next.core.ray_checkpoints import VALIDATION_BATCH_SIZE
from cosmos_curator.next.core.recovery_bindings import RecoveryBindings
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.utils.identity import canonical_digest, json_snapshot

OWNER_METADATA = b"cosmos_curator.owner"
FIELD_SET_METADATA = b"cosmos_curator.field_set"


def owned_fields(fields: pa.Schema, *, owner: str, field_set: str) -> pa.Schema:
    """Declare output fields as registered: nullable while pending and marked with their owner.

    Registration compares field metadata exactly, so another recipe or field set
    cannot claim the same columns. ``owner`` is the recipe kind, which
    publication also records as the commit's ``kind``.
    """
    ownership = {OWNER_METADATA: owner.encode(), FIELD_SET_METADATA: field_set.encode()}
    return pa.schema(
        [field.with_nullable(nullable=True).with_metadata({**(field.metadata or {}), **ownership}) for field in fields]
    )


def _ownership(fields: pa.Schema) -> tuple[str, str]:
    """Return the one owner and field set that every output field declares."""
    declared = {
        ((field.metadata or {}).get(OWNER_METADATA), (field.metadata or {}).get(FIELD_SET_METADATA)) for field in fields
    }
    if len(declared) == 1:
        ((owner, field_set),) = declared
        if owner is not None and field_set is not None:
            return owner.decode(), field_set.decode()
    msg = "Enrichment output fields require one owner and field set; declare them with owned_fields"
    raise ValueError(msg)


@attrs.frozen
class EnrichmentSpec:
    """Recipe-owned input, output fields, result contract, and validation: the complete data contract.

    ``input_fields`` is the upstream schema the recipe requires. Registration
    validates it, and recovery protects the file layout of every listed field;
    processing reads a subset through ``read_schema``. ``output_fields`` are the
    nullable fields this writer owns, declared with ``owned_fields``.
    ``result_contract`` holds only result-defining settings, snapshotted as JSON;
    it scopes recovery compatibility and publication provenance.

    ``validate_batch`` receives Arrow record batches of at most
    ``VALIDATION_BATCH_SIZE`` rows, holding ``id_column`` and the output fields in
    their canonical types. Every row claims to be terminal; reject any that is not.
    The optional ``validate_input`` checks domain readiness of the complete pinned
    table after the shared ID check. Both validators must depend only on the result
    contract: validation evidence is keyed by the input and result contract, not by
    validator code, so a recipe that changes what either accepts must change its
    result contract so earlier evidence is not reused.

    A null input ID marks a row outside the work set, such as an upstream
    source outcome. Read tasks skip such rows while preserving physical offsets,
    and publication requires exact coverage of non-null IDs in each selected
    fragment. Fragment counts describe physical rows, including skipped rows;
    result IDs are always non-null.

    ``error_column`` optionally names a nullable string output field, or one
    nested in an output struct such as ``metadata.error_type``, whose value
    marks a terminal error. Publication counts the selected rows that hold one
    for the run summary; the diagnostics stay in the published values. Which
    failures are terminal remains the recipe's decision, and ``validate_batch``
    still validates them. The column only describes results, so it is not part
    of recovery identity.

    The derived ``result_schema`` holds canonical processing results:
    ``ROW_ADDRESS_FIELDS``, the non-null ID, and the owned output
    fields. The shared writer stages them unchanged; recipes use only the
    canonical schema exposed by ``ProcessingScope``.
    """

    id_column: str
    input_fields: pa.Schema
    output_fields: pa.Schema
    _result_contract_json: str = attrs.field(alias="result_contract", converter=json_snapshot)
    validate_batch: Callable[[pa.RecordBatch], None]
    validate_input: Callable[[lance.LanceDataset], None] | None = None
    error_column: str | None = None
    result_schema: pa.Schema = attrs.field(init=False, eq=False)

    def __attrs_post_init__(self) -> None:
        """Reject malformed publication contracts and derive result rows before any processing begins."""
        for schema in (self.input_fields, self.output_fields):
            if len(schema.names) != len(set(schema.names)):
                msg = "Enrichment schemas require unique field names"
                raise ValueError(msg)
        if self.id_column not in self.input_fields.names:
            msg = "The enrichment ID must be an input field"
            raise ValueError(msg)
        if not self.output_fields or any(not field.nullable for field in self.output_fields):
            msg = "Enrichment output fields must be nonempty and nullable while pending"
            raise ValueError(msg)
        if set(self.input_fields.names) & set(self.output_fields.names):
            msg = "Enrichment input and output fields must be disjoint"
            raise ValueError(msg)
        if {field.name for field in ROW_ADDRESS_FIELDS} & {*self.input_fields.names, *self.output_fields.names}:
            msg = "Enrichment input and output names must not overlap reserved row addresses"
            raise ValueError(msg)
        _ownership(self.output_fields)
        self._validate_error_column()
        # Frozen attrs classes assign derived fields once, through object.__setattr__.
        result = pa.schema(
            [
                *ROW_ADDRESS_FIELDS,
                self.input_fields.field(self.id_column).with_nullable(nullable=False),
                *self.output_fields,
            ]
        )
        object.__setattr__(self, "result_schema", result)

    def _validate_error_column(self) -> None:
        if self.error_column is None:
            return
        name, *path = self.error_column.split(".")
        unknown = "The error column must be an output field or a field nested in an output struct"
        if name not in self.output_fields.names:
            raise ValueError(unknown)
        field = self.output_fields.field(name)
        for child in path:
            if not pa.types.is_struct(field.type) or field.type.get_field_index(child) < 0:
                raise ValueError(unknown)
            field = field.type.field(child)
        if not field.nullable or not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
            msg = "The error column must be a nullable string; null marks a result without a terminal error"
            raise ValueError(msg)

    def count_errors(self, results: pa.Table) -> int:
        """Count the result rows whose ``error_column`` holds a terminal error; zero without one.

        ``results`` holds the output fields, such as canonical or staged results.
        A null parent struct holds no error.
        """
        if self.error_column is None:
            return 0
        name, *path = self.error_column.split(".")
        column = results[name].combine_chunks()
        for child in path:
            column = pc.struct_field(column, child)
        return int(len(column) - column.null_count)

    @property
    def owner(self) -> str:
        """Return the recipe that owns the output fields."""
        return _ownership(self.output_fields)[0]

    @property
    def field_set(self) -> str:
        """Return the field set the output fields form."""
        return _ownership(self.output_fields)[1]

    @property
    def result_contract(self) -> dict[str, Any]:
        """Return an independent copy of the result-defining settings."""
        return dict(json.loads(self._result_contract_json))

    @property
    def contract_digest(self) -> str:
        """Identify the result-defining settings in publication provenance and run summaries."""
        return canonical_digest(self.result_contract)

    def read_schema(self, columns: Sequence[str]) -> pa.Schema:
        """Project the ID, the named input columns, and ``ROW_ADDRESS_FIELDS`` for processing.

        Ray filters checkpointed IDs on the read operator, so the ID is always
        included. Only declared input fields can be read, so recovery protects
        every value the plan uses.
        """
        names = [self.id_column, *(name for name in columns if name != self.id_column)]
        if len(names) != len(set(names)):
            msg = "Read columns must be unique"
            raise ValueError(msg)
        undeclared = [name for name in names if name not in self.input_fields.names]
        if undeclared:
            msg = f"Read columns must be declared enrichment input fields: {undeclared}"
            raise ValueError(msg)
        return pa.schema([*(self.input_fields.field(name) for name in names), *ROW_ADDRESS_FIELDS])


def canonical_results(staged: pa.Table, spec: EnrichmentSpec) -> pa.Table:
    """Validate staged rows as terminal results and return their canonical ID and output columns.

    Processing applies this before Ray checkpoints a result's ID, so every
    checkpointed result can be published. Publication applies it again.
    """
    if not staged.schema.equals(spec.result_schema, check_metadata=True):
        msg = "Staged results do not match the enrichment's result schema"
        raise ValueError(msg)
    canonical = staged.select([spec.id_column, *spec.output_fields.names])
    # Terminal validation sees the same canonical columns as pending-fragment scans.
    for batch in canonical.to_batches(max_chunksize=VALIDATION_BATCH_SIZE):
        spec.validate_batch(batch)
    return canonical


@attrs.frozen
class EnrichmentBindings(RecoveryBindings):
    """Bind a spec to one invocation's table, staging root, and execution settings.

    The spec says what is produced; the bindings say where and how. Only ``spec``
    contributes to recovery compatibility alongside the pinned input's identity.
    ``execution`` holds the recipe's shared tuning, which never enters the
    manifest; storage credentials are resolved at runtime from its profile.
    """

    uri: str
    spec: EnrichmentSpec
    staging_root: str
    execution: EnrichmentExecutionConfig
