# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed selections preserve exact values, isolate changes to their nested contract, and survive storage faults.

Interrupted creation and corrupt saved state are shared storage behavior, so they are
tested here once with nested items rather than in every recipe's conformance suite.
"""

import json
import struct
from pathlib import Path
from unittest.mock import Mock

import attrs
import pyarrow as pa
import pytest

from cosmos_curator.next.append import attempts, contracts, inputs
from cosmos_curator.next.append.selection import SelectionSnapshot
from cosmos_curator.next.core.recovery_workspace import RecoveryStateError, RecoveryWorkspace
from cosmos_curator.next.utils.identity import canonical_digest
from tests.cosmos_curator.next.append.helpers import make_items, select


def _nested_schema() -> pa.Schema:
    span = pa.struct(
        [
            pa.field("fps", pa.float64(), nullable=False, metadata={"unit": "frames/s"}),
            pa.field("offset", pa.float32()),
            pa.field("intrinsics", pa.list_(pa.field("value", pa.float64()), 3)),
        ]
    )
    return (
        make_items([])
        .schema.append(pa.field("spans", pa.large_list(pa.field("span", span, nullable=False))))
        .with_metadata({"selection": "nested"})
    )


def _nested_selection(bindings: contracts.AppendBindings) -> tuple[contracts.AppendBindings, pa.Table]:
    """Bind the nested schema and validate three items whose spans hold every nested shape."""
    schema = _nested_schema()
    bindings = attrs.evolve(bindings, spec=attrs.evolve(bindings.spec, input_fields=schema))
    spans = [{"fps": 29.97002997002997, "offset": -0.0, "intrinsics": [612.5, None, 0.5]}, {"fps": 24.0}]
    rows = [{"item_id": item_id, "uri": f"{item_id}.bin", "spans": spans} for item_id in ("c", "a", "b")]
    return bindings, inputs.validate_items(pa.Table.from_pylist(rows, schema=schema), bindings.spec)


def test_nested_values_and_float_bits_resume_exactly(bindings: contracts.AppendBindings) -> None:
    """IPC preserves metadata, null and empty lists, fixed lists, and signed zero/NaN float bits."""
    schema = _nested_schema()
    bindings = attrs.evolve(bindings, spec=attrs.evolve(bindings.spec, input_fields=schema))
    nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000042))[0]
    rows = [
        {
            "item_id": "a",
            "uri": "a.bin",
            "spans": [
                {"fps": 29.97002997002997, "offset": -0.0, "intrinsics": [612.3456789012345, nan, -0.0]},
                {"fps": float("inf"), "intrinsics": None},
            ],
        },
        {"item_id": "b", "uri": "b.bin", "spans": []},
        {"item_id": "c", "uri": "c.bin", "spans": None},
    ]
    items = pa.Table.from_pylist(rows, schema=schema)
    first = select(bindings, items)
    discover = Mock(side_effect=AssertionError("Saved selection must not rediscover"))
    resumed = attempts.reconcile_and_select_attempt(bindings, discover)
    assert resumed.workspace == first.workspace
    assert resumed.selection.schema.equals(schema, check_metadata=True)
    restored = resumed.selection.to_pylist()
    assert restored[1:] == rows[1:]
    for before, after in zip(rows[0]["spans"], restored[0]["spans"], strict=True):
        assert struct.pack("<d", before["fps"]) == struct.pack("<d", after["fps"])
        if before.get("offset") is not None:
            assert struct.pack("<f", before["offset"]) == struct.pack("<f", after["offset"])
        if before["intrinsics"] is not None:
            assert struct.pack("<3d", *before["intrinsics"]) == struct.pack("<3d", *after["intrinsics"])
        else:
            assert after["intrinsics"] is None
    discover.assert_not_called()


@pytest.mark.parametrize("change", ["type", "name", "nullable", "metadata"])
def test_nested_schema_changes_isolate_saved_work(bindings: contracts.AppendBindings, change: str) -> None:
    """Nested field types, names, nullability, and metadata all participate in workspace identity."""
    schema = _nested_schema()
    spec = attrs.evolve(bindings.spec, input_fields=schema)
    bindings = attrs.evolve(bindings, spec=spec)
    items = pa.Table.from_pylist([{"item_id": "a", "uri": "a.bin", "spans": []}], schema=schema)
    first = select(bindings, items)
    child = schema.field("spans").type.value_type[0]
    changed = {
        "type": child.with_type(pa.float32()),
        "name": child.with_name("frame_rate"),
        "nullable": child.with_nullable(nullable=True),
        "metadata": child.with_metadata({"unit": "changed"}),
    }[change]
    children = list(schema.field("spans").type.value_type)
    spans = pa.large_list(pa.field("span", pa.struct([changed, *children[1:]]), nullable=False))
    updated = schema.set(2, schema.field("spans").with_type(spans))
    next_bindings = attrs.evolve(bindings, spec=attrs.evolve(spec, input_fields=updated))
    second = select(next_bindings, pa.Table.from_pylist(items.to_pylist(), schema=updated))
    assert first.workspace is not None
    assert second.workspace is not None
    assert second.workspace.root != first.workspace.root
    assert Path(first.workspace.root, "selection.arrow").exists()


def test_discovered_metadata_takes_the_declared_schema(bindings: contracts.AppendBindings) -> None:
    """Items read from a table, such as another append's output, carry its metadata; selections save the declared."""
    schema = _nested_schema()
    bindings = attrs.evolve(bindings, spec=attrs.evolve(bindings.spec, input_fields=schema))
    spans = schema.field("spans").type
    fps, *rest = spans.value_type
    span = spans.value_field.with_type(pa.struct([fps.with_metadata({"unit": "read"}), *rest]))
    read = schema.set(2, schema.field("spans").with_type(pa.large_list(span))).with_metadata(
        {inputs.CONTRACT_METADATA: b"{}"}
    )
    rows = [{"item_id": "a", "uri": "a.bin", "spans": [{"fps": 24.0}]}]
    first = select(bindings, pa.Table.from_pylist(rows, schema=read))
    assert first.selection.schema.equals(schema, check_metadata=True)
    resumed = attempts.reconcile_and_select_attempt(bindings, Mock(side_effect=AssertionError("must resume")))
    assert resumed.selection.equals(first.selection, check_metadata=True)


@pytest.mark.parametrize("spans", [[None], [{"fps": None}], [{"fps": 24.0, "intrinsics": None}]])
def test_nested_required_fields_are_checked(bindings: contracts.AppendBindings, spans: list[object]) -> None:
    """Required struct fields/list elements reject nulls; nullable fixed lists remain valid."""
    schema = _nested_schema()
    spec = attrs.evolve(bindings.spec, input_fields=schema)
    items = pa.Table.from_pylist([{"item_id": "a", "uri": "a.bin", "spans": spans}], schema=schema)
    if spans == [{"fps": 24.0, "intrinsics": None}]:
        assert inputs.validate_items(items, spec).equals(items)
    else:
        with pytest.raises(ValueError, match="must be non-null"):
            inputs.validate_items(items, spec)


def test_prior_workspace_version_is_isolated(bindings: contracts.AppendBindings, items: pa.Table) -> None:
    """Version 5 selections remain untouched and cannot supply checkpoints to the new format."""
    dataset = inputs.open_target(bindings)
    snapshot = SelectionSnapshot.from_table(inputs.validate_items(items, bindings.spec))
    current = inputs.resolve_workspace(dataset, bindings, selection=snapshot)
    prior_namespace = {key: value for key, value in current.manifest.items() if key != "selection_sha256"}
    prior_namespace["workspace_version"] = 5
    prior = Path(bindings.staging_root, canonical_digest(prior_namespace))
    prior.mkdir(parents=True)
    manifest = json.dumps(prior_namespace | {"selected_items": items.to_pylist()})
    (prior / "workspace.json").write_text(manifest)
    saved = select(bindings, items)
    assert saved.workspace is not None
    assert saved.workspace.root != str(prior)
    assert (prior / "workspace.json").read_text() == manifest


def test_snapshot_write_is_immutable(tmp_path: Path, items: pa.Table) -> None:
    """A repeated write may verify the same bytes but never replace another selection."""
    snapshot = SelectionSnapshot.from_table(items)
    snapshot.write(str(tmp_path), storage_profile="default")
    snapshot.write(str(tmp_path), storage_profile="default")
    with pytest.raises(RecoveryStateError, match="different data"):
        SelectionSnapshot.from_table(items.slice(1)).write(str(tmp_path), storage_profile="default")
    assert (tmp_path / "selection.arrow").read_bytes() == snapshot.data


@pytest.mark.parametrize("boundary", ["snapshot-write", "snapshot-durable", "manifest-write", "manifest-durable"])
def test_selection_creation_interruptions(
    bindings: contracts.AppendBindings, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """Only a published manifest owns a selection; orphan snapshots never supply later work."""
    bindings, items = _nested_selection(bindings)
    profile = bindings.execution.storage_profile
    selected, later = items.slice(0, 1), items.slice(1)
    root = inputs.workspace_root(inputs.open_target(bindings), bindings)
    write_snapshot = SelectionSnapshot.write
    ensure_manifest = RecoveryWorkspace.ensure

    def interrupted_snapshot(snapshot: SelectionSnapshot, root: str, *, storage_profile: str) -> None:
        if boundary == "snapshot-write":
            Path(root).mkdir(parents=True, exist_ok=True)
            Path(root, "selection.arrow").write_bytes(b"incomplete snapshot")
        else:
            write_snapshot(snapshot, root, storage_profile=storage_profile)
        msg = "snapshot interrupted"
        raise OSError(msg)

    def interrupted_manifest(workspace: RecoveryWorkspace, *, storage_profile: str) -> None:
        # The complete snapshot must be readable before the manifest write begins.
        snapshot = SelectionSnapshot.load(workspace, storage_profile=storage_profile)
        assert snapshot.table().equals(selected, check_metadata=True)
        if boundary == "manifest-durable":
            ensure_manifest(workspace, storage_profile=storage_profile)
        msg = "manifest interrupted"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        if boundary.startswith("snapshot"):
            patch.setattr(SelectionSnapshot, "write", interrupted_snapshot)
        else:
            patch.setattr(RecoveryWorkspace, "ensure", interrupted_manifest)
        with pytest.raises(OSError, match="interrupted"):
            attempts.reconcile_and_select_attempt(bindings, lambda: selected)

    assert Path(root, "selection.arrow").exists()
    if boundary == "manifest-durable":
        discover = Mock(side_effect=AssertionError("Must resume the saved selection"))
        expected = selected
    else:
        assert not Path(root, "workspace.json").exists()
        # Incomplete cleanup may leave unrelated snapshots and checkpoint IDs too.
        Path(root, "orphan.arrow").write_bytes(b"old selection")
        Path(root, "checkpoints").mkdir()
        Path(root, "checkpoints", "old").write_text("old item")
        discover = Mock(return_value=later)
        expected = later
    resumed = attempts.reconcile_and_select_attempt(bindings, discover)
    assert resumed.selection.equals(expected, check_metadata=True)
    assert resumed.workspace is not None
    assert SelectionSnapshot.load(resumed.workspace, storage_profile=profile).table().equals(expected)
    assert not Path(root, "orphan.arrow").exists()
    assert not Path(root, "checkpoints").exists()


@pytest.mark.parametrize(
    "fault",
    ["missing", "truncated", "version", "null-digest", "int-digest", "other-digest", "schema", "null-id", "duplicate"],
)
def test_invalid_saved_selections_fail_before_processing(bindings: contracts.AppendBindings, fault: str) -> None:
    """Missing or corrupt selection state is retained and never triggers rediscovery."""
    bindings, items = _nested_selection(bindings)
    attempt = select(bindings, items)
    workspace = attempt.workspace
    assert workspace is not None
    path = Path(workspace.root, "selection.arrow")
    manifest = workspace.manifest
    if fault == "missing":
        path.unlink()
    elif fault == "truncated":
        path.write_bytes(path.read_bytes()[:-1])
    elif fault == "version":
        manifest["workspace_version"] = 5
    elif fault.endswith("-digest"):
        manifest["selection_sha256"] = {"null-digest": None, "int-digest": 1, "other-digest": "0" * 64}[fault]
    else:
        # The digest matches these items, so only revalidation can reject them.
        changed = attempt.selection
        if fault == "schema":
            changed = changed.append_column("unexpected", pa.nulls(changed.num_rows, type=pa.string()))
        elif fault == "null-id":
            index = changed.schema.get_field_index("item_id")
            changed = changed.set_column(index, changed.schema.field(index), pa.nulls(changed.num_rows, pa.string()))
        elif fault == "duplicate":
            changed = pa.concat_tables([changed, changed.slice(0, 1)])
        snapshot = SelectionSnapshot.from_table(changed)
        path.write_bytes(snapshot.data)
        manifest |= snapshot.reference
    Path(workspace.root, "workspace.json").write_text(json.dumps(manifest))
    discover = Mock(side_effect=AssertionError("Must not rediscover corrupt selections"))
    with pytest.raises(RecoveryStateError, match=r"Invalid item selection|does not match its recorded selection"):
        attempts.reconcile_and_select_attempt(bindings, discover)
    discover.assert_not_called()
    assert Path(workspace.root, "workspace.json").exists()
