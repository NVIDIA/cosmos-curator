# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run an append attempt's Ray Data processing and publish its rows in one atomic Lance append.

``run_append`` is the shared run sequence. It creates or validates the target
table, resumes an attempt or discovers and selects new work, starts the recipe's
Ray runtime when items are selected, runs the recipe's plan inside
``checkpointed_processing`` unless processing already completed, and publishes.
The processing scope owns both ends of that checkpointed plan: it reads the
frozen selection and stages validated results inside one native Ray checkpoint
(either one result per item, or 1-to-N flat rows when ``AppendSpec.fan_out`` is
configured). ``publish_append`` proves coverage, expands or projects staged rows
into packed fragments with Ray Data, appends successful, empty, and error
outcomes together, then removes the verified workspace.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import partial, update_wrapper
from itertools import islice
from typing import cast

import attrs
import lance
import pyarrow as pa
import pyarrow.fs as pafs
import ray
from lance.fragment import FragmentMetadata
from ray.data.block import BlockMetadata
from ray.data.context import DataContext
from ray.data.datasource import Datasource, ReadTask

from cosmos_curator.next.append import commit, contracts
from cosmos_curator.next.append.attempts import AppendAttempt, reconcile_and_select_attempt
from cosmos_curator.next.core.fanout_checkpoints import (
    FanOutItemProgress,
    attach_default_resume_column,
    fanout_checkpoint_plan,
)
from cosmos_curator.next.core.ray_checkpoints import STAGED_FILE_EXTENSION, read_staged_results, read_staged_table
from cosmos_curator.next.core.recovery_workspace import CheckpointWriter, RecoveryWorkspace, checkpoint_writer
from cosmos_curator.next.core.run_report import ProcessingReport, RunTimer, empty_phase_seconds
from cosmos_curator.next.utils.arrow_utils import arrow_filesystem, filesystem_path

# Staged files the driver reads at once to prove coverage. Each costs an open and
# one read, so object-storage latency, not bandwidth, bounds the check.
_COVERAGE_READ_CONCURRENCY = 32


def _task_payload(items: pa.Table) -> bytes:
    """Serialize one task's items as an Arrow IPC stream, copying only their slice of the selection.

    Exact-size bytes release the stream's spare growth capacity, which would otherwise stay held for every task.
    """
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, items.schema) as writer:
        writer.write_table(items)
    return bytes(sink.getvalue())


def _read_items(payload: bytes) -> Iterator[pa.Table]:
    yield pa.ipc.open_stream(payload).read_all()


class SelectionDatasource(Datasource):
    """Expose an attempt's selected items at Ray's native checkpoint-filter boundary.

    Each read task carries its own items as Arrow IPC bytes, so workers read no
    recovery state and items keep their exact schema and values. A pickled Arrow
    slice would carry the whole selection's buffers instead.
    """

    def __init__(self, items: pa.Table) -> None:
        """Capture the frozen selection without reading any media."""
        super().__init__()  # type: ignore[no-untyped-call]
        self._items = items

    def estimate_inmemory_data_size(self) -> int:
        """Estimate the in-memory size of the complete work items."""
        return int(self._items.nbytes)

    def get_read_tasks(
        self, parallelism: int, per_task_row_limit: int | None = None, data_context: DataContext | None = None
    ) -> list[ReadTask]:
        """Split the selection into at most ``parallelism`` balanced tasks; the scope requests one per item."""
        del data_context
        if parallelism < 1:
            msg = "Read parallelism must be positive"
            raise ValueError(msg)
        total = self._items.num_rows
        count = min(parallelism, total)
        tasks = []
        for index in range(count):
            start, stop = index * total // count, (index + 1) * total // count
            payload = _task_payload(self._items.slice(start, stop - start))
            tasks.append(
                ReadTask(
                    # Ray names a read task over 1 MiB by its read_fn.__name__, which a bare partial lacks.
                    update_wrapper(partial(_read_items, payload), _read_items),
                    BlockMetadata(num_rows=stop - start, size_bytes=None, input_files=None, exec_stats=None),
                    schema=self._items.schema,
                    per_task_row_limit=per_task_row_limit,
                )
            )
        return tasks


@attrs.frozen
class ProcessingScope:
    """Both ends of one checkpointed plan from an attempt's selected items to staged results.

    Recipes use ``selected_items``, ``read``, ``write``, and ``result_schema``;
    ``checkpointed_processing`` owns the attempt and the checkpoint writer behind
    them. ``run_append`` reports the executed plan's ``report``.
    """

    _attempt: AppendAttempt
    _writer: CheckpointWriter

    @property
    def selected_items(self) -> int:
        """Return the number of work items frozen in this attempt's selection."""
        return int(self._attempt.selection.num_rows)

    @property
    def result_schema(self) -> pa.Schema:
        """Return the canonical recipe result schema; the writer owns its storage representation."""
        return self._writer.result_schema

    def read(
        self, *, num_cpus: float | None = None, concurrency: int | None = None, largest_first: str | None = None
    ) -> ray.data.Dataset:
        """Read the selected work items, with checkpoint filtering before expensive work.

        Each item is its own read block, so per-item stages parallelize across
        workers that join later; Ray's default would derive the block count from
        the CPUs present when the plan starts. Pass the first stage's
        ``num_cpus`` when that task stage sets no other remote args: Ray then
        fuses each read into it instead of running a read task per block.
        Otherwise each item's read is its own tiny task, and ``concurrency``
        bounds how many run at once. Unbounded, they claim every free CPU at
        startup, ahead of the stages that do the plan's work.

        In fan-out mode, pass each row's ``fanout_resume`` to
        ``filter_uncheckpointed_subitems``. It is null for untouched items
        and holds the count and committed IDs for partially completed items.

        ``largest_first`` names a numeric input field estimating each item's
        work. Ray Data starts items in read order, so reading the largest first
        keeps long items from trailing at the end of a run; items without an
        estimate go last. Selection and recovery keep item-ID order.
        """
        selection = self._attempt.selection
        if largest_first is not None:
            selection = selection.sort_by([(largest_first, "descending")])
        if self._attempt.bindings.spec.fan_out is not None:
            # Ray omits the checkpoint filter on a fresh run. Both plans need the same read schema.
            selection = attach_default_resume_column(selection)
        return cast(
            "ray.data.Dataset",
            ray.data.read_datasource(
                SelectionDatasource(selection),
                override_num_blocks=selection.num_rows,
                num_cpus=num_cpus,
                concurrency=concurrency,
            ),
        )

    def write(self, results: ray.data.Dataset) -> None:
        """Validate and stage canonical results, checkpoint them, then record processing completion.

        Rows must match ``result_schema`` (one per item in 1-to-1 mode, or flat
        subitem/outcome rows in fan-out mode); a checkpointed result can always be
        published.
        """
        self._writer.write(results)

    @property
    def report(self) -> ProcessingReport | None:
        """Return the results the executed plan staged and its per-operator statistics, or ``None`` before it runs."""
        return self._writer.report


@contextmanager
def checkpointed_processing(attempt: AppendAttempt) -> Iterator[ProcessingScope]:
    """Construct and execute one plan from ``scope.read`` to ``scope.write`` inside a Ray checkpoint.

    In 1-to-1 mode the checkpoint keys on ``spec.id_column``. In fan-out mode it
    uses ``FanOutCheckpointManager`` and ``FanOutCheckpointFilter`` over a
    synthetic struct checkpoint column stripped before writing staged Arrow IPC
    files. The checkpoint is retained until publication is verified.
    """
    workspace = attempt.workspace
    if workspace is None or not attempt.selection.num_rows:
        msg = "Processing requires an attempt with selected items and a recovery workspace"
        raise ValueError(msg)
    bindings = attempt.bindings
    spec = bindings.spec
    checkpoint_column = spec.id_column
    hooks = None
    if spec.fan_out is not None:
        checkpoint_column, hooks = fanout_checkpoint_plan(
            item_id_column=spec.id_column,
            subitem_id_column=spec.fan_out.subitem_id_column,
            subitem_count_column=spec.fan_out.subitem_count_column,
        )
    with checkpoint_writer(
        workspace,
        id_column=checkpoint_column,
        result_schema=spec.result_fields,
        validate=partial(contracts.canonical_results, spec=spec),
        execution=bindings.execution,
        hooks=hooks,
    ) as writer:
        yield ProcessingScope(attempt, writer)


def staged_result_files(workspace: RecoveryWorkspace, *, filesystem: pafs.FileSystem) -> list[str]:
    """List the workspace's staged result files as filesystem paths, in a stable order."""
    entries = filesystem.get_file_info(
        pafs.FileSelector(filesystem_path(workspace.results), recursive=True, allow_not_found=True)
    )
    return sorted(
        entry.path
        for entry in entries
        if entry.type == pafs.FileType.File and entry.path.endswith(f".{STAGED_FILE_EXTENSION}")
    )


@attrs.frozen
class AppendOutcome:
    """The table after an attempt, what it appended, and whether its recovery workspace was removed.

    ``errors`` counts this selection's items with terminal errors. Their
    diagnostics remain in the canonical rows after cleanup and history pruning.
    ``run_append`` adds each run phase's wall seconds and, when this invocation
    executed the processing plan, what the plan staged.
    """

    attempt: AppendAttempt
    dataset: lance.LanceDataset = attrs.field(eq=False)
    cleanup_complete: bool
    appended_rows: int = 0
    errors: int = 0
    phase_seconds: Mapping[str, float | None] = attrs.field(factory=empty_phase_seconds, eq=False)
    processing: ProcessingReport | None = attrs.field(default=None, eq=False)

    def summary(self) -> dict[str, object]:
        """Report the shared run-summary vocabulary; recipes add their own fields."""
        processed_key = "processed_rows" if self.attempt.bindings.spec.fan_out is not None else "processed_items"
        return {
            **self.attempt.counts(),
            processed_key: 0 if self.processing is None else self.processing.rows,
            "appended_rows": self.appended_rows,
            "errors": self.errors,
            "cleanup_complete": self.cleanup_complete,
            "contract_digest": self.attempt.bindings.spec.contract_digest,
            "phase_seconds": dict(self.phase_seconds),
            "processing_stats": None if self.processing is None else self.processing.stats,
        }


def summary_message(kind: str, summary: Mapping[str, object]) -> str:
    """Render the one-line CLI result shared by append recipes."""
    remaining = summary["remaining_items"]
    pending = (
        "discovery deferred; rerun to check for pending items" if remaining is None else f"{remaining} item(s) pending"
    )
    return (
        f"{kind}: published {summary['selected_items']} item(s) as {summary['appended_rows']} row(s) "
        f"with {summary['errors']} terminal error(s); {pending}"
    )


def _staged_columns(path: str, *, filesystem: pafs.FileSystem, columns: Sequence[str]) -> pa.Table:
    with filesystem.open_input_file(path) as file:
        return read_staged_table(file, columns=columns)


def _iter_staged_columns(
    files: Sequence[str], *, filesystem: pafs.FileSystem, columns: Sequence[str]
) -> Iterator[pa.Table]:
    """Read staged files concurrently with a bounded window of in-flight tables."""
    if not files:
        return
    read = partial(_staged_columns, filesystem=filesystem, columns=columns)
    pending_files = iter(files)
    with ThreadPoolExecutor(max_workers=_COVERAGE_READ_CONCURRENCY, thread_name_prefix="staged-coverage") as pool:
        in_flight: set[Future[pa.Table]] = {
            pool.submit(read, path) for path in islice(pending_files, _COVERAGE_READ_CONCURRENCY)
        }
        try:
            while in_flight:
                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                # Pop each future so its table can be released before the window refills.
                while done:
                    yield done.pop().result()
                    next_path = next(pending_files, None)
                    if next_path is not None:
                        in_flight.add(pool.submit(read, next_path))
        finally:
            for future in in_flight:
                future.cancel()


def _require_fanout_coverage(
    files: Sequence[str], *, filesystem: pafs.FileSystem, spec: contracts.AppendSpec, selected: tuple[str, ...]
) -> int:
    """Prove every selected item has one empty/error outcome or exact unique subitems matching its count."""
    fan_out = spec.fan_out
    assert fan_out is not None
    columns = [spec.id_column, fan_out.subitem_id_column, fan_out.subitem_count_column]
    if spec.error_column is not None:
        columns.append(spec.error_column)
    progress = {
        item_id: FanOutItemProgress(item_id, spec.id_column, fan_out.subitem_id_column, fan_out.subitem_count_column)
        for item_id in selected
    }
    error_items: set[str] = set()
    mismatch = f"Staged {spec.id_column} results do not exactly cover the selected items"
    for staged in _iter_staged_columns(files, filesystem=filesystem, columns=columns):
        ids = staged[spec.id_column]
        subitem_ids = staged[fan_out.subitem_id_column].to_pylist()
        counts = staged[fan_out.subitem_count_column].to_pylist()
        for item_id, subitem_id, count in zip(ids.to_pylist(), subitem_ids, counts, strict=True):
            if item_id not in progress:
                msg = f"{mismatch}: unexpected {item_id!r}"
                raise ValueError(msg)
            progress[item_id].record(subitem_id, count)
        if spec.error_column is not None:
            error_items.update(ids.filter(staged[spec.error_column].is_valid()).to_pylist())

    missing = sum(item.expected_count is None for item in progress.values())
    if missing:
        msg = f"{mismatch}: missing {missing} item(s)"
        raise ValueError(msg)
    for item in progress.values():
        if item.subitem_ids is not None:
            msg = (
                f"{mismatch}: {item.item_id!r} has {len(item.subitem_ids)} of {item.expected_count} "
                f"{fan_out.subitem_id_column} row(s)"
            )
            raise ValueError(msg)
    return len(error_items)


def _require_coverage(
    files: Sequence[str], *, filesystem: pafs.FileSystem, spec: contracts.AppendSpec, selected: tuple[str, ...]
) -> int:
    """Check exact staged item coverage file by file and count terminal errors without retaining messages.

    Files are read whole and concurrently; only their ID, fan-out coverage, and
    error columns are kept.
    """
    if spec.fan_out is not None:
        return _require_fanout_coverage(files, filesystem=filesystem, spec=spec, selected=selected)
    columns = [spec.id_column, *([spec.error_column] if spec.error_column is not None else [])]
    remaining = set(selected)
    errors = 0
    for staged in _iter_staged_columns(files, filesystem=filesystem, columns=columns):
        ids = staged[spec.id_column].to_pylist()
        if None in ids or len(ids) != len(set(ids)) or not set(ids) <= remaining:
            msg = f"Staged {spec.id_column} results do not exactly cover the selected items"
            raise ValueError(msg)
        remaining.difference_update(ids)
        if spec.error_column is not None:
            errors += staged.num_rows - staged[spec.error_column].null_count
    if remaining:
        msg = f"Staged {spec.id_column} results do not exactly cover the selected items"
        raise ValueError(msg)
    return errors


def _appended_rows(staged: pa.Table, *, spec: contracts.AppendSpec) -> Iterator[pa.Table]:
    """Validate a block of staged results on a worker and turn it into appended rows."""
    yield from contracts.expanded_rows(contracts.canonical_results(staged, spec), spec)


def stage_append_fragments(
    files: Sequence[str],
    *,
    filesystem: pafs.FileSystem,
    bindings: contracts.AppendBindings,
) -> list[FragmentMetadata]:
    """Validate staged results, expand or project them, pack rows into fragments, and collect only descriptors.

    The bindings supply validation, expansion (or flat fan-out projection), the
    target, and fragment sizing. Rows from different items share fragments; only
    the last fragment may hold fewer than ``rows_per_fragment`` rows.
    """
    if not ray.is_initialized():
        # Ray Data would otherwise start a default local runtime without the
        # recipe's resources or storage environment.
        msg = "Start Ray with the recipe's runtime before publishing selected items"
        raise RuntimeError(msg)
    staged = read_staged_results(list(files), filesystem=filesystem)
    rows = staged.map_batches(partial(_appended_rows, spec=bindings.spec), batch_format="pyarrow", batch_size=None)
    packed = rows.repartition(target_num_rows_per_block=bindings.execution.rows_per_fragment, strict=True)
    descriptors = packed.map_batches(
        partial(commit.stage_fragment, bindings=bindings), batch_format="pyarrow", batch_size=None
    )
    fragments: list[FragmentMetadata] = []
    for batch in descriptors.iter_batches(batch_format="pyarrow", batch_size=None, prefetch_batches=0):
        fragments.extend(
            FragmentMetadata.from_json(fragment) for fragment in cast("pa.Table", batch)["fragment"].to_pylist()
        )
    return fragments


def publish_append(attempt: AppendAttempt) -> AppendOutcome:
    """Append every selected item's outcome atomically, then remove its workspace.

    Publication records the owner as ``kind`` and the result contract digest as
    provenance. Rows carry completion and diagnostics, including for empty/error
    outcomes. An attempt without selected items has nothing to publish. Cleanup
    is best effort and runs only after canonical verification.
    """
    bindings = attempt.bindings
    spec = bindings.spec
    if not attempt.selection.num_rows:
        return AppendOutcome(attempt, attempt.dataset, cleanup_complete=True)
    workspace = attempt.workspace
    if workspace is None:
        msg = "Publication requires the attempt's recovery workspace"
        raise ValueError(msg)
    execution = bindings.execution
    filesystem = arrow_filesystem(workspace.root, storage_profile=execution.storage_profile)
    files = staged_result_files(workspace, filesystem=filesystem)
    errors = _require_coverage(files, filesystem=filesystem, spec=spec, selected=attempt.selected)
    fragments = stage_append_fragments(
        files,
        filesystem=filesystem,
        bindings=bindings,
    )
    published = commit.commit_append(fragments, selected=attempt.selected, dataset=attempt.dataset, bindings=bindings)
    cleaned = workspace.cleanup(storage_profile=execution.storage_profile)
    appended_rows = sum(fragment.num_rows for fragment in fragments)
    return AppendOutcome(attempt, published, cleaned, appended_rows, errors)


def run_append(
    bindings: contracts.AppendBindings,
    discover: Callable[[], pa.Table | contracts.DeferredItems],
    *,
    start_ray: Callable[[contracts.AppendBindings], None],
    process: Callable[[ProcessingScope], None],
) -> AppendOutcome:
    """Open the target, resume saved work or select pending items, process what is missing, and publish once.

    ``discover`` returns work items in ``input_fields`` or ``DeferredItems`` to load
    full rows after selection. Resumption needs neither discovery nor loading
    and reports unknown input and remaining counts.
    ``start_ray`` initializes the recipe's Ray runtime whenever items are
    selected, even when a valid processing marker skips ``process``: publication
    prepares and stages fragments with Ray Data. It receives the bindings, whose
    ``storage_env_vars`` cover the table and staging root. ``process`` builds and
    executes the recipe's plan from ``scope.read`` to ``scope.write``. An attempt
    without selected items starts no Ray. ``execution.max_items`` bounds only a
    new selection. The outcome reports each run phase's wall seconds and, when
    this invocation executed the plan, the results it staged and Ray's
    per-operator statistics.
    """
    timer = RunTimer()
    with timer.phase("selection"):
        attempt = reconcile_and_select_attempt(bindings, discover)
    report = None
    if attempt.selection.num_rows:
        with timer.phase("ray_start"):
            start_ray(bindings)
        if not attempt.processing_complete():
            with timer.phase("processing"), checkpointed_processing(attempt) as processing:
                process(processing)
            report = processing.report
    with timer.phase("publication"):
        outcome = publish_append(attempt)
    return attrs.evolve(outcome, phase_seconds=timer.seconds, processing=report)
