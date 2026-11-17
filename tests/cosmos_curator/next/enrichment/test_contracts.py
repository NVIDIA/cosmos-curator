# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recipe-facing enrichment declarations: specs, owned fields, staged results, and bindings."""

from functools import partial
from pathlib import Path

import attrs
import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.core import recovery_bindings
from cosmos_curator.next.core.ray_checkpoints import read_staged_table, write_staged_table
from cosmos_curator.next.core.recovery_workspace import _stage_results
from cosmos_curator.next.enrichment import contracts, inputs
from cosmos_curator.next.utils.identity import canonical_digest
from tests.cosmos_curator.next.enrichment.helpers import make_bindings


@pytest.mark.parametrize(
    "fault",
    [
        "missing_input_id",
        "duplicate_name",
        "empty_outputs",
        "required_output",
        "unowned_output",
        "mixed_owners",
        "overlapping_output",
        "reserved_name",
    ],
)
def test_invalid_contracts_fail_at_construction(spec: contracts.EnrichmentSpec, fault: str) -> None:
    """Reject malformed recipe contracts before a dataset, worker, or checkpoint is needed."""
    result = spec.output_fields.field("result")
    invalid = {
        "missing_input_id": ({"input_fields": pa.schema([spec.input_fields.field("uri")])}, "ID must be an input"),
        "duplicate_name": ({"output_fields": spec.output_fields.append(result)}, "unique field names"),
        "empty_outputs": ({"output_fields": pa.schema([])}, "nonempty and nullable"),
        "required_output": (
            {
                "output_fields": spec.output_fields.set(
                    0, spec.output_fields.field("result").with_nullable(nullable=False)
                )
            },
            "nonempty and nullable",
        ),
        "unowned_output": (
            {"output_fields": pa.schema([field.with_metadata({}) for field in spec.output_fields])},
            "one owner and field set",
        ),
        "mixed_owners": (
            {
                "output_fields": spec.output_fields.set(
                    0,
                    spec.output_fields.field("result").with_metadata(
                        {contracts.OWNER_METADATA: b"item-recipe", contracts.FIELD_SET_METADATA: b"other"}
                    ),
                )
            },
            "one owner and field set",
        ),
        "overlapping_output": (
            {"output_fields": spec.output_fields.append(spec.input_fields.field("uri"))},
            "must be disjoint",
        ),
        "reserved_name": (
            {"input_fields": spec.input_fields.append(pa.field("fragment_id", pa.int64()))},
            "reserved row addresses",
        ),
    }
    changes, message = invalid[fault]
    with pytest.raises(ValueError, match=message):
        attrs.evolve(spec, **changes)


@pytest.mark.parametrize(
    ("error_column", "message"),
    [
        ("uri", "output field or a field nested in an output struct"),
        ("metadata.missing", "output field or a field nested in an output struct"),
        ("result.error", "output field or a field nested in an output struct"),
        ("metadata.", "output field or a field nested in an output struct"),
        ("metadata", "nullable string"),
        ("result", "nullable string"),
        ("metadata.status", "nullable string"),
    ],
)
def test_error_column_names_a_nullable_string_output(
    spec: contracts.EnrichmentSpec, error_column: str, message: str
) -> None:
    """The column marking terminal errors is a nullable string among, or nested in, the owned outputs."""
    status = pa.field("status", pa.string(), nullable=False)
    metadata = pa.struct([status, pa.field("error", pa.string())])
    fields = contracts.owned_fields(
        pa.schema([("result", pa.int64()), ("metadata", metadata)]), owner="item-recipe", field_set="result"
    )
    with pytest.raises(ValueError, match=message):
        attrs.evolve(spec, output_fields=fields, error_column=error_column)
    assert attrs.evolve(spec, output_fields=fields, error_column="metadata.error").error_column == "metadata.error"


def test_errors_are_counted_from_the_declared_column(spec: contracts.EnrichmentSpec) -> None:
    """Only rows whose declared error field holds a value count; a null parent struct holds no error."""
    rows = [
        {"item_id": "a", "result": 1, "metadata": {"status": "success"}},
        {"item_id": "b", "result": None, "metadata": {"status": "error", "error": "unreadable"}},
        {"item_id": "c", "result": None, "metadata": None},
    ]
    results = pa.Table.from_pylist(rows, schema=pa.schema([spec.input_fields.field("item_id"), *spec.output_fields]))
    assert spec.count_errors(results) == 1
    assert attrs.evolve(spec, error_column=None).count_errors(results) == 0


def test_error_column_is_outside_recovery_identity(
    dataset: lance.LanceDataset, spec: contracts.EnrichmentSpec, tmp_path: Path
) -> None:
    """Declaring the error column only changes what publication counts, so saved work and proof still apply."""
    staging_root = str(tmp_path / "staging")
    declared = make_bindings(dataset.uri, spec, staging_root=staging_root)
    undeclared = make_bindings(dataset.uri, attrs.evolve(spec, error_column=None), staging_root=staging_root)
    selected = (0, 1)
    assert inputs.resolve_workspace(dataset, declared, selected=selected) == inputs.resolve_workspace(
        dataset, undeclared, selected=selected
    )
    assert inputs.input_fingerprint(dataset, declared) == inputs.input_fingerprint(dataset, undeclared)
    assert declared.spec.result_schema.equals(undeclared.spec.result_schema, check_metadata=True)


def test_staged_lists_read_back_in_their_canonical_types(tmp_path: Path) -> None:
    """Fixed-size and nested lists, including null rows and elements, stage without conversion."""
    items = pa.schema([pa.field("item_id", pa.string(), nullable=False)])
    labels = pa.struct([("tags", pa.list_(pa.string())), ("boxes", pa.large_list(pa.list_(pa.int32(), 4)))])
    fields = contracts.owned_fields(
        pa.schema([("vector", pa.list_(pa.float32(), 2)), ("labels", labels)]), owner="item-recipe", field_set="vector"
    )
    spec = contracts.EnrichmentSpec(
        id_column="item_id",
        input_fields=items,
        output_fields=fields,
        result_contract={},
        validate_batch=lambda _batch: None,
    )
    results = pa.Table.from_pylist(
        [
            {
                "fragment_id": 0,
                "row_offset": 0,
                "item_id": "a",
                "vector": [1.0, 0.0],
                "labels": {"tags": ["car"], "boxes": [[0, 0, 4, 4], None]},
            },
            {"fragment_id": 0, "row_offset": 1, "item_id": "b", "vector": None, "labels": None},
        ],
        schema=spec.result_schema,
    )
    staged = _stage_results(
        results, result_schema=spec.result_schema, validate=partial(contracts.canonical_results, spec=spec)
    )
    path = str(tmp_path / "staged.arrow")
    write_staged_table(staged, path)
    restored = read_staged_table(path)

    assert restored.equals(results, check_metadata=True)
    canonical = contracts.canonical_results(restored, spec)
    assert canonical.schema.equals(pa.schema([items.field("item_id"), *fields]), check_metadata=True)
    assert canonical["vector"].to_pylist() == [[1.0, 0.0], None]


def test_owned_fields_mark_registrable_outputs(spec: contracts.EnrichmentSpec) -> None:
    """Declared outputs become nullable, keep their own metadata, and name one owner and field set."""
    fields = contracts.owned_fields(
        pa.schema([pa.field("score", pa.float64(), nullable=False, metadata={b"unit": b"ratio"})]),
        owner="scorer",
        field_set="score_v1",
    )
    assert fields.field("score").nullable
    assert fields.field("score").metadata == {
        b"unit": b"ratio",
        contracts.OWNER_METADATA: b"scorer",
        contracts.FIELD_SET_METADATA: b"score_v1",
    }
    assert (spec.owner, spec.field_set) == ("item-recipe", "result")


def test_storage_environment_covers_the_table_staging_root_and_recipe_locations(
    dataset: lance.LanceDataset, spec: contracts.EnrichmentSpec, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recipes add only their own locations; the bindings always include the table and staging root."""
    calls = []

    def environment(*locations: str, storage_profile: str) -> dict[str, str]:
        calls.append((locations, storage_profile))
        return {"AWS_EXAMPLE": "value"}

    monkeypatch.setattr(recovery_bindings, "s3_compatibility_env_vars", environment)
    bindings = make_bindings(dataset.uri, spec, staging_root=str(tmp_path / "staging"))
    assert bindings.storage_env_vars("s3://media") == {"AWS_EXAMPLE": "value"}
    assert calls == [((dataset.uri, str(tmp_path / "staging"), "s3://media"), "default")]


def test_spec_snapshots_its_result_contract(spec: contracts.EnrichmentSpec) -> None:
    """Caller mutations cannot change the contract that defines results, provenance, and recovery."""
    contract = {"model": {"revision": "v1"}}
    snapshotted = attrs.evolve(spec, result_contract=contract)
    contract["model"]["revision"] = "v2"
    snapshotted.result_contract["model"]["revision"] = "v3"
    assert snapshotted.result_contract == {"model": {"revision": "v1"}}
    assert snapshotted.contract_digest == canonical_digest({"model": {"revision": "v1"}})
    assert attrs.evolve(snapshotted, validate_input=None).result_contract == snapshotted.result_contract
