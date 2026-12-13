# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpointed processing and append publication stay bound to one selection."""

import pickle
import threading
import weakref
from concurrent.futures import Future
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import attrs
import lance
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pytest
from ray.data.block import BlockAccessor
from ray.data.context import DataContext
from ray.data.datasource import WriteResult

from cosmos_curator.next.append import commit, contracts, execution, inputs
from cosmos_curator.next.core import recovery_workspace
from cosmos_curator.next.core.fanout_checkpoints import (
    FANOUT_RESUME_FIELD,
    FanOutCheckpointFilter,
    FanOutCheckpointManager,
    attach_default_resume_column,
    fanout_checkpoint_column,
)
from cosmos_curator.next.core.lance_transactions import CONTRACT_DIGEST_KEY, KIND_KEY
from cosmos_curator.next.core.ray_checkpoints import STAGED_FILE_EXTENSION, StagedResultsDatasink, write_staged_table
from cosmos_curator.next.core.recovery_workspace import RecoveryWorkspace
from cosmos_curator.next.core.run_report import RUN_PHASES
from cosmos_curator.next.utils.identity import canonical_digest
from tests.cosmos_curator.next.append.helpers import (
    make_items,
    make_results,
    publish_attempt,
    select,
    stage_locally,
    stage_results,
)


@pytest.fixture(autouse=True)
def _no_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test without an installed Ray Data checkpoint."""
    monkeypatch.setattr(DataContext.get_current(), "checkpoint_config", None)


@pytest.mark.parametrize("parallelism", [1, 2, 3, 5])
def test_selection_datasource_reads_every_item_once(items: pa.Table, parallelism: int) -> None:
    """Balanced read tasks cover the selection exactly, never more tasks than items."""
    datasource = execution.SelectionDatasource(items)
    tasks = datasource.get_read_tasks(parallelism)
    assert len(tasks) == min(parallelism, 3)
    assert max(task.metadata.num_rows for task in tasks) - min(task.metadata.num_rows for task in tasks) <= 1
    read = pa.concat_tables([table for task in tasks for table in task()])
    assert read.equals(items)
    assert datasource.estimate_inmemory_data_size() == items.nbytes
    with pytest.raises(ValueError, match="must be positive"):
        datasource.get_read_tasks(0)


def test_selection_read_tasks_are_named(items: pa.Table) -> None:
    """Ray formats its large-read-task warning with the read function's name."""
    for task in execution.SelectionDatasource(items).get_read_tasks(3):
        assert task.read_fn.__name__ == "_read_items"


@pytest.mark.parametrize("fan_out", [False, True], ids=["one-to-one", "fan-out"])
def test_read_tasks_carry_only_their_own_items(*, fan_out: bool) -> None:
    """Each task ships its slice alone, never the selection's buffers, and reads back with exact schema metadata."""
    schema = make_items([]).schema.with_metadata({"selection": "kept"})
    items = pa.Table.from_pylist([{"item_id": f"{i:03d}", "uri": "x" * 1024} for i in range(512)], schema=schema)
    if fan_out:
        items = attach_default_resume_column(items)
    tasks = execution.SelectionDatasource(items).get_read_tasks(items.num_rows)
    # One item needs about 2 KiB. Retaining the full resume column's offsets would add another 4 KiB per task.
    assert max(len(pickle.dumps(task.read_fn)) for task in tasks) < 4096
    read = pa.concat_tables([table for task in tasks for table in task()])
    assert read.equals(items, check_metadata=True)


@pytest.mark.usefixtures("no_ray_stats")
@pytest.mark.parametrize("fail_write", [False, True])
def test_processing_scope_owns_checkpoint_and_sink(
    bindings: contracts.AppendBindings, items: pa.Table, monkeypatch: pytest.MonkeyPatch, *, fail_write: bool
) -> None:
    """The item ID keys the checkpoint, the sink shares its filesystem, and only success records completion."""
    tuned = attrs.evolve(bindings, execution=bindings.execution.model_copy(update={"rows_per_checkpoint": 5}))
    attempt = select(tuned, items, max_items=2)
    assert attempt.workspace is not None
    plan = Mock()
    plan.map_batches.return_value = plan
    plan.repartition.return_value = plan
    if fail_write:
        plan.write_datasink.side_effect = RuntimeError("injected write failure")
    reads = []

    def read(datasource: execution.SelectionDatasource, **kwargs: object) -> Mock:
        reads.append((datasource, kwargs, DataContext.get_current().checkpoint_config))
        return plan

    monkeypatch.setattr(execution.ray.data, "read_datasource", read)
    with ExitStack() as stack:
        if fail_write:
            stack.enter_context(pytest.raises(RuntimeError, match="injected write failure"))
        with execution.checkpointed_processing(attempt) as processing:
            assert processing.result_schema is bindings.spec.result_fields
            processing.write(processing.read())

    ((datasource, kwargs, checkpoint),) = reads
    assert kwargs == {"override_num_blocks": 2, "num_cpus": None, "concurrency": None}
    rows = [row for task in datasource.get_read_tasks(4) for table in task() for row in table.to_pylist()]
    assert [row["item_id"] for row in rows] == ["a", "b"]
    assert checkpoint.id_column == "item_id"
    assert checkpoint.checkpoint_path == attempt.workspace.checkpoints
    plan.repartition.assert_called_once_with(target_num_rows_per_block=5, strict=True)
    ((datasink,), _) = plan.write_datasink.call_args
    assert isinstance(datasink, StagedResultsDatasink)
    assert checkpoint.filesystem is datasink.filesystem.unwrap()
    assert datasink.unresolved_path == attempt.workspace.results
    assert datasink.min_rows_per_write == 5
    assert DataContext.get_current().checkpoint_config is None
    assert attempt.processing_complete() is not fail_write


def test_processing_scope_exposes_frozen_selection_count(bindings: contracts.AppendBindings, items: pa.Table) -> None:
    """Expose the selected work-item count, not the full discovered input count."""
    attempt = select(bindings, items, max_items=2)
    with execution.checkpointed_processing(attempt) as processing:
        assert processing.selected_items == 2


def test_processing_can_start_the_largest_items_first(bindings: contracts.AppendBindings, items: pa.Table) -> None:
    """A recipe's size estimate orders reads without changing selection order; unknown sizes go last."""
    sized = items.append_column("size", pa.array([None, 5, 9] + [1] * (items.num_rows - 3), pa.int64()))
    spec = attrs.evolve(bindings.spec, input_fields=sized.schema)
    attempt = select(attrs.evolve(bindings, spec=spec), sized)
    datasource = None

    def read(source: execution.SelectionDatasource, **_kwargs: object) -> Mock:
        nonlocal datasource
        datasource = source
        return Mock()

    with patch.object(execution.ray.data, "read_datasource", read), execution.checkpointed_processing(attempt) as scope:
        scope.read(largest_first="size")
    assert datasource is not None
    order = [task() for task in datasource.get_read_tasks(sized.num_rows)]
    sizes = [next(iter(block))["size"][0].as_py() for block in order]
    assert sizes == [9, 5, None]
    assert attempt.selected == tuple(sorted(sized["item_id"].to_pylist()))


def test_processing_reads_one_block_per_selected_item(
    bindings: contracts.AppendBindings, items: pa.Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The block count follows the selection, never the CPUs present when the plan starts.

    A read may reserve its first stage's CPUs so Ray fuses the two, or bound its tiny unfused tasks.
    """
    attempt = select(bindings, items, max_items=2)
    reads: list[dict[str, object]] = []

    def read(_datasource: execution.SelectionDatasource, **kwargs: object) -> Mock:
        reads.append(kwargs)
        return Mock()

    monkeypatch.setattr(execution.ray.data, "read_datasource", read)
    with execution.checkpointed_processing(attempt) as processing:
        processing.read()
        processing.read(num_cpus=0.25)
        processing.read(concurrency=8)
    assert reads == [
        {"override_num_blocks": 2, "num_cpus": None, "concurrency": None},
        {"override_num_blocks": 2, "num_cpus": 0.25, "concurrency": None},
        {"override_num_blocks": 2, "num_cpus": None, "concurrency": 8},
    ]


@pytest.mark.usefixtures("no_ray_stats")
def test_processing_validates_results_before_ray_checkpoints_them(
    bindings: contracts.AppendBindings, items: pa.Table, results: pa.Table
) -> None:
    """A result publication would reject fails before the sink can checkpoint its item."""
    attempt = select(bindings, items)
    plan = Mock()
    plan.map_batches.return_value = plan
    plan.repartition.return_value = plan
    with execution.checkpointed_processing(attempt) as processing:
        assert processing.selected_items == items.num_rows
        processing.write(plan)
    ((validate,), options) = plan.map_batches.call_args
    # Default remote args after the strict repartition let Ray fuse validation into each group's write task.
    assert options == {"batch_format": "pyarrow", "batch_size": None, "zero_copy_batch": True}
    assert [call[0] for call in plan.method_calls] == ["repartition", "map_batches", "write_datasink"]
    assert validate(results).equals(results, check_metadata=True)
    assert validate(results.slice(0, 0)).num_rows == 0
    error_with_values = [{"item_id": "a", "values": [1], "error": "unreadable a"}]
    with pytest.raises(ValueError, match="Invalid test result"):
        validate(pa.Table.from_pylist(error_with_values, schema=bindings.spec.result_fields))
    with pytest.raises(ValueError, match="canonical result schema"):
        validate(results.drop_columns(["values"]))


def test_processing_requires_selected_items(
    bindings: contracts.AppendBindings, items: pa.Table, results: pa.Table
) -> None:
    """A completed table has no checkpoint scope to own."""
    publish_attempt(select(bindings, items), results)
    attempt = select(bindings, items)
    with ExitStack() as stack, pytest.raises(ValueError, match="selected items"):
        stack.enter_context(execution.checkpointed_processing(attempt))


@pytest.mark.parametrize("fault", ["missing", "duplicate", "extra"])
def test_incomplete_results_never_publish(
    bindings: contracts.AppendBindings, items: pa.Table, results: pa.Table, fault: str
) -> None:
    """Every selected item needs exactly one result before any fragment is staged or committed."""
    attempt = select(bindings, items)
    assert attempt.workspace is not None
    if fault == "missing":
        staged = results.filter(pc.not_equal(results["item_id"], "b"))
    elif fault == "duplicate":
        staged = pa.concat_tables([results, results.slice(0, 1)])
    else:
        staged = pa.concat_tables([results, make_results(bindings.spec, {"x": [1]})])
    Path(attempt.workspace.results).mkdir(parents=True)
    write_staged_table(staged, str(Path(attempt.workspace.results, f"staged.{STAGED_FILE_EXTENSION}")))
    with pytest.raises(ValueError, match="do not exactly cover the selected items"):
        publish_attempt(attempt)
    assert lance.dataset(bindings.uri).version == attempt.dataset.version
    assert Path(attempt.workspace.root, "workspace.json").exists()


@pytest.mark.parametrize("duplicated", [False, True])
def test_coverage_spans_every_staged_file(
    bindings: contracts.AppendBindings, items: pa.Table, results: pa.Table, *, duplicated: bool
) -> None:
    """Results staged across files cover each item once; an item staged in two files never publishes."""
    attempt = select(bindings, items)
    for index in range(results.num_rows):
        stage_results(attempt, results.slice(index, 1))
    if not duplicated:
        outcome = publish_attempt(attempt)
        assert (outcome.appended_rows, outcome.errors) == (4, 1)
        return
    stage_results(attempt, results.slice(0, 1))
    with pytest.raises(ValueError, match="do not exactly cover the selected items"):
        publish_attempt(attempt)
    assert lance.dataset(bindings.uri).version == attempt.dataset.version


@pytest.mark.parametrize("cleaned", [True, False])
def test_publication_records_provenance_and_removes_the_workspace(
    bindings: contracts.AppendBindings,
    results: pa.Table,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cleaned: bool,
) -> None:
    """Rows pack across items; cleanup follows verification and its failure is reported, not undone."""
    attempt = select(bindings, make_items(["a", "b", "c", "d"]))
    assert attempt.workspace is not None
    if not cleaned:
        monkeypatch.setattr(RecoveryWorkspace, "cleanup", lambda _self, **_kwargs: False)
    staged = pa.concat_tables([results, make_results(bindings.spec, {"d": [4]})])
    outcome = publish_attempt(attempt, staged)
    assert [fragment.count_rows() for fragment in outcome.dataset.get_fragments()] == [2, 2, 1]
    properties = outcome.dataset.read_transaction(outcome.dataset.version).transaction_properties
    assert properties == {
        KIND_KEY: "item-recipe",
        CONTRACT_DIGEST_KEY: canonical_digest({"version": 1}),
    }
    assert Path(attempt.workspace.root).exists() is not cleaned
    # Publication alone executes no plan and times no phase; ``run_append`` adds both.
    assert outcome.summary() == {
        "input_items": 4,
        "selected_items": 4,
        "remaining_items": 0,
        "processed_items": 0,
        "appended_rows": 5,
        "errors": 1,
        "cleanup_complete": cleaned,
        "contract_digest": canonical_digest({"version": 1}),
        "phase_seconds": dict.fromkeys(RUN_PHASES),
        "processing_stats": None,
    }
    assert execution.summary_message("item-recipe", outcome.summary()) == (
        "item-recipe: published 4 item(s) as 5 row(s) with 1 terminal error(s); 0 item(s) pending"
    )


def test_nothing_selected_publishes_nothing(
    bindings: contracts.AppendBindings, items: pa.Table, results: pa.Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table with every discovered item published reports its pinned version without committing."""
    publish_attempt(select(bindings, items), results)
    attempt = select(bindings, items)
    assert (attempt.selected, attempt.workspace) == ((), None)
    monkeypatch.setattr(execution, "stage_append_fragments", Mock(side_effect=AssertionError("Staged")))
    monkeypatch.setattr(commit, "commit_append", Mock(side_effect=AssertionError("Committed")))
    outcome = execution.publish_append(attempt)
    assert outcome.dataset.version == attempt.dataset.version
    assert (outcome.appended_rows, outcome.summary()["selected_items"]) == (0, 0)


@pytest.mark.parametrize("marker", [False, True])
def test_run_append_starts_ray_whenever_items_are_selected(
    bindings: contracts.AppendBindings,
    items: pa.Table,
    results: pa.Table,
    monkeypatch: pytest.MonkeyPatch,
    *,
    marker: bool,
) -> None:
    """A processing marker skips the plan but not Ray, which publication needs; a finished run needs neither."""
    events: list[object] = []
    if marker:
        stage_results(select(bindings, items), results)

    def process(processing: execution.ProcessingScope) -> None:
        checkpoint = DataContext.get_current().checkpoint_config
        events.append(("process", checkpoint and checkpoint.id_column))
        stage_results(processing._attempt, results)

    def stage(*args: object, **kwargs: object) -> list[object]:
        events.append("stage")
        return stage_locally(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(execution, "stage_append_fragments", stage)
    outcome = execution.run_append(
        bindings,
        lambda: items,
        start_ray=lambda _bindings: events.append("ray"),
        process=process,
    )
    processed = [] if marker else [("process", "item_id")]
    assert events == ["ray", *processed, "stage"]
    assert (outcome.summary()["appended_rows"], outcome.summary()["errors"]) == (4, 1)
    assert DataContext.get_current().checkpoint_config is None
    assert _timed_phases(outcome.summary()) == (
        ["selection", "ray_start", "publication"] if marker else list(RUN_PHASES)
    )

    rerun = execution.run_append(
        bindings,
        lambda: items,
        start_ray=Mock(side_effect=AssertionError("Ray must not start")),
        process=Mock(side_effect=AssertionError("Processing must not run")),
    )
    assert (rerun.summary()["selected_items"], rerun.summary()["errors"]) == (0, 0)
    assert _timed_phases(rerun.summary()) == ["selection", "publication"]


def _timed_phases(summary: dict[str, object]) -> list[str]:
    """Return the phases a run timed, requiring every run phase to be reported in order."""
    phases = summary["phase_seconds"]
    assert isinstance(phases, dict)
    assert list(phases) == list(RUN_PHASES)
    assert all(seconds is None or seconds >= 0 for seconds in phases.values())
    return [phase for phase, seconds in phases.items() if seconds is not None]


def test_run_append_reports_the_executed_plan(
    bindings: contracts.AppendBindings, items: pa.Table, results: pa.Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The summary carries the item results the plan staged, as Ray's write reports them, and its statistics."""
    stats: dict[str, object] = {"operators": []}
    monkeypatch.setattr(recovery_workspace, "execution_stats", Mock(return_value=stats))
    monkeypatch.setattr(execution, "stage_append_fragments", stage_locally)
    plan = Mock()
    plan.map_batches.return_value = plan
    plan.repartition.return_value = plan

    def write(datasink: StagedResultsDatasink, *, processing: execution.ProcessingScope) -> None:
        # Stand in for Ray: stage the results, then call the driver's datasink once with every task's rows.
        stage_results(processing._attempt, results, complete=False)
        datasink.on_write_complete(WriteResult(num_rows=results.num_rows, size_bytes=1, write_returns=[]))

    def process(processing: execution.ProcessingScope) -> None:
        plan.write_datasink.side_effect = partial(write, processing=processing)
        processing.write(plan)

    outcome = execution.run_append(bindings, lambda: items, start_ray=lambda _bindings: None, process=process)
    summary = outcome.summary()
    assert (summary["processed_items"], summary["processing_stats"]) == (3, stats)
    recovery_workspace.execution_stats.assert_called_once_with(plan)
    assert _timed_phases(summary) == list(RUN_PHASES)


def test_run_append_limits_only_a_new_selection(
    bindings: contracts.AppendBindings, items: pa.Table, results: pa.Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An item limit bounds new work and leaves the rest pending for a later run."""
    monkeypatch.setattr(execution, "stage_append_fragments", stage_locally)
    process = partial(lambda processing, staged: stage_results(processing._attempt, staged), staged=results)
    bindings = attrs.evolve(bindings, execution=bindings.execution.model_copy(update={"max_items": 2}))
    outcome = execution.run_append(bindings, lambda: items, start_ray=lambda _bindings: None, process=process)
    assert (outcome.summary()["selected_items"], outcome.summary()["remaining_items"]) == (2, 1)
    assert inputs.published_item_ids(outcome.dataset, bindings, items["item_id"].to_pylist()) == {"a", "b"}


@pytest.mark.parametrize("complete", [False, True])
def test_resume_never_discovers_sources(
    bindings: contracts.AppendBindings,
    items: pa.Table,
    results: pa.Table,
    monkeypatch: pytest.MonkeyPatch,
    *,
    complete: bool,
) -> None:
    """Processing and publication recovery use saved items even when source listing is unavailable."""
    saved = select(bindings, items)
    if complete:
        stage_results(saved, results)
    discover = Mock(side_effect=OSError("Source listing is unavailable"))
    process = Mock(side_effect=lambda processing: stage_results(processing._attempt, results))
    monkeypatch.setattr(execution, "stage_append_fragments", stage_locally)
    outcome = execution.run_append(bindings, discover, start_ray=lambda _: None, process=process)
    discover.assert_not_called()
    assert process.call_count == (0 if complete else 1)
    assert outcome.attempt.selected == saved.selected
    assert outcome.attempt.counts() == {"input_items": None, "selected_items": 3, "remaining_items": None}
    assert outcome.dataset.count_rows() == 4
    assert "discovery deferred; rerun to check for pending items" in execution.summary_message(
        "items", outcome.summary()
    )

    discover.side_effect = None
    discover.return_value = make_items(["a", "b", "c", "d"])
    staged = make_results(bindings.spec, {"d": [4]})
    next_run = execution.run_append(
        bindings,
        discover,
        start_ray=lambda _: None,
        process=lambda processing: stage_results(processing._attempt, staged),
    )
    discover.assert_called_once()
    assert next_run.attempt.counts() == {"input_items": 4, "selected_items": 1, "remaining_items": 0}


def test_staging_never_starts_a_default_ray_runtime(
    bindings: contracts.AppendBindings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expanding and staging fragments requires the recipe's Ray runtime."""
    monkeypatch.setattr(execution.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(execution, "read_staged_results", Mock(side_effect=AssertionError("Read staged results")))
    with pytest.raises(RuntimeError, match="Start Ray with the recipe's runtime"):
        execution.stage_append_fragments(["results.arrow"], filesystem=pafs.LocalFileSystem(), bindings=bindings)


def _fanout_bindings(tmp_path: Path, *, rows_per_fragment: int = 2) -> contracts.AppendBindings:
    output_fields = pa.schema(
        [
            pa.field("item_id", pa.string(), nullable=False),
            pa.field("span_id", pa.string(), nullable=True),
            pa.field("value", pa.int64()),
            pa.field("error", pa.string()),
        ]
    )
    result_fields = output_fields.append(pa.field("total_spans", pa.int64(), nullable=False))
    spec = contracts.AppendSpec(
        owner="fanout-recipe",
        id_column="item_id",
        input_fields=make_items([]).schema,
        result_fields=result_fields,
        output_fields=output_fields,
        result_contract={"version": 1},
        validate_batch=lambda _batch: None,
        error_column="error",
        fan_out=contracts.FanOutSpec(subitem_id_column="span_id", subitem_count_column="total_spans"),
    )
    return contracts.AppendBindings(
        uri=str(tmp_path / "fanout.lance"),
        spec=spec,
        staging_root=str(tmp_path / "fanout-staging"),
        execution=execution.contracts.AppendExecutionConfig(commit_attempts=1, rows_per_fragment=rows_per_fragment),
    )


def _fanout_rows(spec: contracts.AppendSpec, rows: list[dict[str, object]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=spec.result_fields)


@pytest.mark.usefixtures("no_ray_stats")
def test_fanout_processing_scope_installs_fanout_checkpoint_hooks_and_resume_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fan-out reads include a typed null resume field and staged results omit the checkpoint key."""
    bindings = _fanout_bindings(tmp_path)
    attempt = select(bindings, make_items(["a", "b"]))
    plan = Mock()
    plan.map_batches.return_value = plan
    plan.repartition.return_value = plan
    reads = []

    def read(datasource: execution.SelectionDatasource, **kwargs: object) -> Mock:
        reads.append((datasource, kwargs, DataContext.get_current().checkpoint_config))
        return plan

    monkeypatch.setattr(execution.ray.data, "read_datasource", read)
    with execution.checkpointed_processing(attempt) as processing:
        processing.write(processing.read())

    ((datasource, _kwargs, checkpoint),) = reads
    assert checkpoint.id_column == fanout_checkpoint_column("item_id")
    assert checkpoint.checkpoint_manager_cls is FanOutCheckpointManager
    assert checkpoint.checkpoint_filter_cls is FanOutCheckpointFilter

    read_table = pa.concat_tables([table for task in datasource.get_read_tasks(2) for table in task()])
    assert read_table.schema.equals(bindings.spec.input_fields.append(FANOUT_RESUME_FIELD), check_metadata=True)
    assert read_table["fanout_resume"].to_pylist() == [None, None]

    ((stage_fn,), _) = plan.map_batches.call_args
    sample = _fanout_rows(
        bindings.spec,
        [{"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 1}],
    )
    prepared = stage_fn(sample)
    assert fanout_checkpoint_column("item_id") in prepared.schema.names

    ((datasink,), _) = plan.write_datasink.call_args
    assert isinstance(datasink, StagedResultsDatasink)
    sink = pa.BufferOutputStream()
    datasink.write_block_to_file(BlockAccessor.for_block(prepared), sink)
    assert pa.ipc.open_file(sink.getvalue()).read_all().equals(sample, check_metadata=True)


def test_fanout_coverage_publishes_flat_rows_and_reports_processed_rows(tmp_path: Path) -> None:
    """Complete fan-out staged files publish directly to Lance without total_spans and count distinct error items."""
    bindings = _fanout_bindings(tmp_path, rows_per_fragment=2)
    items = make_items(["a", "b", "c"])
    attempt = select(bindings, items)
    # Two failed spans in separate files still count as one failed item.
    stage_results(
        attempt,
        _fanout_rows(
            bindings.spec,
            [
                {"item_id": "a", "span_id": "a:0", "value": None, "error": "decode", "total_spans": 2},
                {"item_id": "b", "span_id": None, "value": None, "error": None, "total_spans": 0},
            ],
        ),
        complete=False,
    )
    stage_results(
        attempt,
        _fanout_rows(
            bindings.spec,
            [
                {"item_id": "a", "span_id": "a:1", "value": None, "error": "caption", "total_spans": 2},
                {"item_id": "c", "span_id": None, "value": None, "error": "missing", "total_spans": 0},
            ],
        ),
    )
    outcome = publish_attempt(attempt)
    assert (outcome.appended_rows, outcome.errors) == (4, 2)
    assert [fragment.count_rows() for fragment in outcome.dataset.get_fragments()] == [2, 2]
    assert "total_spans" not in outcome.dataset.schema.names
    summary = outcome.summary()
    assert "processed_rows" in summary
    assert "processed_items" not in summary


@pytest.mark.parametrize(
    ("file_batches", "message"),
    [
        (
            [[{"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 2}]],
            "missing 1 item",
        ),
        (
            [
                [
                    {"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 2},
                    {"item_id": "b", "span_id": None, "value": None, "error": None, "total_spans": 0},
                ]
            ],
            "has 1 of 2 span_id",
        ),
        (
            [
                [{"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 2}],
                [
                    {"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 2},
                    {"item_id": "b", "span_id": None, "value": None, "error": None, "total_spans": 0},
                ],
            ],
            "Duplicate span_id 'a:0'",
        ),
        (
            [
                [{"item_id": "a", "span_id": "a:0", "total_spans": 1}],
                [
                    {"item_id": "a", "span_id": "a:1", "total_spans": 1},
                    {"item_id": "b", "span_id": None, "total_spans": 0},
                ],
            ],
            "exceeding total_spans=1",
        ),
        (
            [
                [{"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 2}],
                [
                    {"item_id": "a", "span_id": "a:1", "value": 2, "error": None, "total_spans": 3},
                    {"item_id": "b", "span_id": None, "value": None, "error": None, "total_spans": 0},
                ],
            ],
            "Inconsistent total_spans",
        ),
        (
            [
                [
                    {"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 1},
                    {"item_id": "b", "span_id": None, "value": None, "error": None, "total_spans": 0},
                ],
                [{"item_id": "b", "span_id": None, "value": None, "error": None, "total_spans": 0}],
            ],
            "Duplicate empty/error outcome for item_id 'b'",
        ),
        (
            [
                [
                    {"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 1},
                    {"item_id": "b", "span_id": "b:0", "value": 2, "error": None, "total_spans": 0},
                ]
            ],
            "total_spans=0 with non-null span_id",
        ),
        (
            [
                [
                    {"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 1},
                    {"item_id": "b", "span_id": None, "value": None, "error": None, "total_spans": 1},
                ]
            ],
            "total_spans=1 with null span_id",
        ),
        (
            [
                [
                    {"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 1},
                    {"item_id": "b", "span_id": None, "value": None, "error": None, "total_spans": 0},
                    {"item_id": "extra", "span_id": None, "value": None, "error": None, "total_spans": 0},
                ]
            ],
            "unexpected 'extra'",
        ),
    ],
    ids=[
        "missing-source",
        "missing-span",
        "duplicate-span-across-files",
        "extra-span-after-completion",
        "inconsistent-total-spans",
        "duplicate-empty-outcome",
        "zero-total-with-span",
        "positive-total-with-null-span",
        "unselected-source",
    ],
)
def test_fanout_coverage_rejects_incomplete_or_contradictory_staged_files(
    tmp_path: Path, file_batches: list[list[dict[str, object]]], message: str
) -> None:
    """Every fan-out coverage defect blocks publication and keeps the workspace intact."""
    bindings = _fanout_bindings(tmp_path)
    attempt = select(bindings, make_items(["a", "b"]))
    assert attempt.workspace is not None
    results_dir = Path(attempt.workspace.results)
    results_dir.mkdir(parents=True)
    for index, batch in enumerate(file_batches):
        write_staged_table(
            _fanout_rows(bindings.spec, batch),
            str(results_dir / f"part-{index}.{STAGED_FILE_EXTENSION}"),
        )
    with pytest.raises(ValueError, match=message):
        publish_attempt(attempt)
    assert lance.dataset(bindings.uri).version == attempt.dataset.version
    assert Path(attempt.workspace.root, "workspace.json").exists()


def test_staged_coverage_reader_bounds_in_flight_tables_when_an_early_read_stalls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Completed staged reads are consumed out of order without buffering more than the concurrency window."""
    monkeypatch.setattr(execution, "_COVERAGE_READ_CONCURRENCY", 2)
    release_first = threading.Event()
    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_read(path: str, **_kwargs: object) -> pa.Table:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            if path == "p0":
                assert release_first.wait(timeout=5)
            return pa.table({"item_id": [path]})
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(execution, "_staged_columns", fake_read)
    iterator = execution._iter_staged_columns(
        ["p0", "p1", "p2", "p3"], filesystem=pafs.LocalFileSystem(), columns=["item_id"]
    )
    seen = [next(iterator)["item_id"][0].as_py(), next(iterator)["item_id"][0].as_py()]
    assert "p0" not in seen
    assert max_active <= 2
    release_first.set()
    seen.extend(table["item_id"][0].as_py() for table in iterator)
    assert sorted(seen) == ["p0", "p1", "p2", "p3"]
    assert max_active <= 2


def test_staged_coverage_reader_releases_consumed_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    """When several reads finish together, refilling the window must release each consumed table."""
    live = weakref.WeakValueDictionary[str, pa.Table]()

    def completed_read(_pool: object, _read: object, path: str) -> Future[pa.Table]:
        table = pa.table({"item_id": [path]})
        live[path] = table
        future: Future[pa.Table] = Future()
        future.set_result(table)
        return future

    monkeypatch.setattr(execution, "_COVERAGE_READ_CONCURRENCY", 2)
    monkeypatch.setattr(execution.ThreadPoolExecutor, "submit", completed_read)
    files = ["p0", "p1", "p2", "p3"]
    seen = []
    for table in execution._iter_staged_columns(files, filesystem=pafs.LocalFileSystem(), columns=["item_id"]):
        assert len(live) <= 2
        seen.append(table["item_id"][0].as_py())
    assert sorted(seen) == files
