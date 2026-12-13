# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real local Ray fresh-cluster integration tests for 1-to-N fan-out checkpoint recovery."""

from functools import partial
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import attrs
import lance
import pyarrow as pa
import pytest
import ray
from ray.data.checkpoint import CheckpointConfig
from ray.data.checkpoint.checkpoint_writer import CheckpointWriter
from ray.data.context import DataContext

from cosmos_curator.next.append import contracts
from cosmos_curator.next.append.attempts import reconcile_and_select_attempt
from cosmos_curator.next.append.config import AppendExecutionConfig
from cosmos_curator.next.append.execution import ProcessingScope, checkpointed_processing, run_append
from cosmos_curator.next.core.fanout_checkpoints import (
    FANOUT_RESUME_COLUMN,
    attach_fanout_checkpoint_column,
    fanout_checkpoint_column,
    filter_uncheckpointed_subitems,
)
from cosmos_curator.next.core.ray_checkpoints import STAGED_FILE_EXTENSION, read_staged_table, write_staged_table
from cosmos_curator.next.utils.identity import canonical_json
from tests.cosmos_curator.next.append.conformance import RecipeUnderTest
from tests.cosmos_curator.next.append.fresh_cluster import assert_fresh_cluster_resume, checkpoint_first_item
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver, start_local_cluster

_MODULE = "tests.cosmos_curator.next.append.test_ray_fanout_recovery"

_INPUT_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("source_uri", pa.string(), nullable=False),
        pa.field("planned_spans", pa.int64(), nullable=False),
        pa.field("fail_source", pa.bool_(), nullable=False),
    ]
)
_OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("span_id", pa.string(), nullable=True, metadata={b"role": b"span"}),
        pa.field("caption", pa.string(), nullable=True),
        pa.field("error_stage", pa.string(), nullable=True),
    ]
)
_RESULT_SCHEMA = _OUTPUT_SCHEMA.append(pa.field("total_spans", pa.int64(), nullable=False))


def _validate_fanout_batch(batch: pa.RecordBatch) -> None:
    for row in batch.to_pylist():
        if row["error_stage"] is not None and row["total_spans"] != 0:
            msg = f"Failed source {row['source_id']} must not emit spans"
            raise ValueError(msg)


def _bindings(
    root: Path, *, name: str = "clips", rows_per_checkpoint: int = 2, rows_per_fragment: int = 3
) -> contracts.AppendBindings:
    spec = contracts.AppendSpec(
        owner="streaming-video-test",
        id_column="source_id",
        input_fields=_INPUT_SCHEMA,
        result_fields=_RESULT_SCHEMA,
        output_fields=_OUTPUT_SCHEMA,
        result_contract={"pipeline_version": 1},
        validate_batch=_validate_fanout_batch,
        error_column="error_stage",
        fan_out=contracts.FanOutSpec(subitem_id_column="span_id", subitem_count_column="total_spans"),
    )
    return contracts.AppendBindings(
        uri=str(root / f"{name}.lance"),
        spec=spec,
        staging_root=str(root / f"{name}-staging"),
        execution=AppendExecutionConfig(
            rows_per_checkpoint=rows_per_checkpoint,
            rows_per_fragment=rows_per_fragment,
            commit_attempts=2,
        ),
    )


def _discovered_sources() -> pa.Table:
    return pa.table(
        {
            "source_id": ["s0_done", "s1_empty", "s2_error", "s3_partial", "s4_untouched"],
            "source_uri": [f"s3://example-bucket/s{i}.mp4" for i in range(5)],
            "planned_spans": [3, 0, 0, 4, 2],
            "fail_source": [False, False, True, False, False],
        },
        schema=_INPUT_SCHEMA,
    )


def _append_log(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def _cut_and_fanout(
    batch: pa.Table,
    *,
    cut_log: str,
    emit_only: dict[str, list[int]] | None = None,
    drift_mode: str | None = None,
) -> pa.Table:
    """Simulate download + cut + 1-to-N fan-out, checking resume drift and skipping committed spans."""
    fanout_schema = pa.schema(
        [
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("span_id", pa.string(), nullable=True),
            pa.field("total_spans", pa.int64(), nullable=False),
            pa.field("error_stage", pa.string(), nullable=True),
        ]
    )
    out_rows: list[dict[str, object]] = []
    for row in batch.to_pylist():
        source_id = str(row["source_id"])
        _append_log(Path(cut_log), source_id)
        planned_count = 0 if row["fail_source"] else int(row["planned_spans"])
        if drift_mode == "count":
            planned_count += 1
        prefix = "shifted" if drift_mode == "id" else "span"
        span_ids = [f"{source_id}:{prefix}-{i}" for i in range(planned_count)]
        keep_indices = filter_uncheckpointed_subitems(source_id, span_ids, resume=row[FANOUT_RESUME_COLUMN])
        if not span_ids:
            error = "probe" if row["fail_source"] else None
            out_rows.append({"source_id": source_id, "span_id": None, "total_spans": 0, "error_stage": error})
            continue

        if emit_only is not None and source_id in emit_only:
            allowed = set(emit_only[source_id])
            keep_indices = tuple(i for i in keep_indices if i in allowed)

        out_rows.extend(
            {
                "source_id": source_id,
                "span_id": span_ids[idx],
                "total_spans": len(span_ids),
                "error_stage": None,
            }
            for idx in keep_indices
        )
    return pa.Table.from_pylist(out_rows, schema=fanout_schema)


def _expensive_downstream(batch: pa.Table, *, downstream_log: str) -> pa.Table:
    """Simulate independent per-span transcode/embed/caption stages flowing directly to the sink."""
    out_rows: list[dict[str, object]] = []
    for row in batch.to_pylist():
        source_id = str(row["source_id"])
        span_id = row["span_id"]
        if span_id is not None:
            _append_log(Path(downstream_log), f"{source_id}|{span_id}")
        out_rows.append(
            {
                "source_id": source_id,
                "span_id": span_id,
                "caption": None if span_id is None else f"caption-for-{span_id}",
                "error_stage": row["error_stage"],
                "total_spans": int(row["total_spans"]),
            }
        )
    return pa.Table.from_pylist(out_rows, schema=_RESULT_SCHEMA)


def _run_plan(
    scope: ProcessingScope,
    *,
    cut_log: Path,
    downstream_log: Path,
    emit_only: dict[str, list[int]] | None = None,
    drift_mode: str | None = None,
) -> None:
    items = scope.read(concurrency=4)
    spans = items.map_batches(
        _cut_and_fanout,
        fn_kwargs={"cut_log": str(cut_log), "emit_only": emit_only, "drift_mode": drift_mode},
        batch_size=1,
        batch_format="pyarrow",
    )
    results = spans.map_batches(
        _expensive_downstream,
        fn_kwargs={"downstream_log": str(downstream_log)},
        batch_size=1,
        batch_format="pyarrow",
    )
    scope.write(results)


def run_shared_phase(root_str: str, phase: str) -> None:
    """Run the same fresh-cluster scenario as an adopting recipe, with item and subitem work logs."""
    root = Path(root_str)
    cut_log, downstream_log = root / "cut.log", root / "downstream.log"
    bindings = _bindings(root)

    def process(scope: ProcessingScope, _config: contracts.AppendBindings) -> None:
        _run_plan(scope, cut_log=cut_log, downstream_log=downstream_log)

    def run_config(config: contracts.AppendBindings) -> dict[str, object]:
        return run_append(
            config,
            Mock(side_effect=AssertionError("Must resume without discovery")),
            start_ray=lambda _: None,
            process=lambda scope: process(scope, config),
        ).summary()

    pipeline = ModuleType("streaming_video")
    pipeline.run_config = run_config
    recipe = RecipeUnderTest(
        pipeline=pipeline,
        resolve_bindings=lambda config: config,
        discover=lambda _: _discovered_sources(),
        retune=lambda _: _bindings(root, rows_per_checkpoint=1, rows_per_fragment=4),
        recontract=Mock(side_effect=AssertionError("Must preserve the contract")),
    )
    if phase == "checkpoint":
        checkpoint_first_item(recipe, bindings, process=process, num_cpus=4)
        return

    sources = _discovered_sources().to_pylist()
    summary = assert_fresh_cluster_resume(
        recipe,
        bindings,
        process=process,
        num_cpus=4,
        work_logs=lambda: {"cut": cut_log.read_text().splitlines(), "spans": downstream_log.read_text().splitlines()},
        expected_work={
            "cut": [row["source_id"] for row in sources],
            "spans": [
                f"{row['source_id']}|{row['source_id']}:span-{i}"
                for row in sources
                for i in range(row["planned_spans"])
            ],
        },
    )
    assert (summary["selected_items"], summary["appended_rows"], summary["errors"]) == (5, 11, 1)


def _run_mid_source_interrupt(root: Path) -> None:
    bindings = _bindings(root, rows_per_checkpoint=2, rows_per_fragment=3)
    attempt = reconcile_and_select_attempt(bindings, _discovered_sources)
    workspace = attempt.workspace
    assert workspace is not None
    cut_log = root / "phase1-cut.log"
    downstream_log = root / "phase1-downstream.log"
    start_local_cluster(4, io_slots=0)
    try:
        # Process only s0_done (all 3), s1_empty (0), s2_error (0), and 2 of 4 spans of s3_partial.
        # Leave s4_untouched completely unprocessed.
        partial_selection = attempt.selection.slice(0, 4)
        with checkpointed_processing(attrs.evolve(attempt, selection=partial_selection)) as scope:
            _run_plan(
                scope,
                cut_log=cut_log,
                downstream_log=downstream_log,
                emit_only={"s3_partial": [0, 2]},
            )
        assert DataContext.get_current().checkpoint_config is None
    finally:
        ray.shutdown()

    # Verify no staged file leaked the internal checkpoint column.
    checkpoint_col = fanout_checkpoint_column("source_id")
    staged_files = list(Path(workspace.results).glob(f"*.{STAGED_FILE_EXTENSION}"))
    assert staged_files
    for staged_file in staged_files:
        table = read_staged_table(str(staged_file))
        assert checkpoint_col not in table.schema.names
        assert table.schema.equals(_RESULT_SCHEMA, check_metadata=True)

    # Ray pads task indices to at least six digits. Retrying task 100000 can also roll back task 1000000.
    orphan_rows = pa.Table.from_pylist(
        [
            {
                "source_id": "s3_partial",
                "span_id": f"s3_partial:span-{index}",
                "caption": "stale-uncommitted",
                "error_stage": None,
                "total_spans": 4,
            }
            for index in (1, 3)
        ],
        schema=_RESULT_SCHEMA,
    )
    orphan_with_key = attach_fanout_checkpoint_column(
        orphan_rows, item_id_column="source_id", subitem_id_column="span_id", subitem_count_column="total_spans"
    )
    writer = CheckpointWriter.create(
        CheckpointConfig(
            id_column=checkpoint_col,
            checkpoint_path=workspace.checkpoints,
            delete_checkpoint_on_success=False,
        )
    )
    retry_id = "orphaned_write_100000"
    keys = orphan_with_key[checkpoint_col].combine_chunks()
    for index, checkpoint_id in enumerate((retry_id, f"{retry_id}0")):
        pending = writer.write_pending_checkpoint(keys.slice(index, 1), checkpoint_id)
        assert pending is not None
        orphan_path = Path(workspace.results, f"{checkpoint_id}.{STAGED_FILE_EXTENSION}")
        write_staged_table(orphan_rows.slice(index, 1), str(orphan_path))
        writer.commit_checkpoint(pending)
        assert Path(pending.committed_path).exists()
    pending = writer.write_pending_checkpoint(keys.slice(0, 1), retry_id)
    assert pending is not None
    assert Path(pending.pending_path).exists()

    # Remove completion marker as if the driver died mid-run.
    Path(workspace.completion).unlink()


def _run_mid_source_resume(root: Path) -> None:
    # Add a nullable disjoint column before resume and retune checkpoint/fragment sizes.
    base_bindings = _bindings(root, rows_per_checkpoint=1, rows_per_fragment=4)
    lance.dataset(base_bindings.uri).add_columns(pa.schema([pa.field("disjoint_col", pa.string())]))
    discover_forbidden = Mock(side_effect=AssertionError("Resumed selection must not re-discover sources"))

    cut_log = root / "phase2-cut.log"
    downstream_log = root / "phase2-downstream.log"
    start_local_cluster(4, io_slots=0)
    try:
        # First run processing alone, then delete the marker and let run_append verify 0-reprocess resume.
        resumed_attempt = reconcile_and_select_attempt(base_bindings, discover_forbidden)
        assert resumed_attempt.workspace is not None
        with checkpointed_processing(resumed_attempt) as scope:
            _run_plan(scope, cut_log=cut_log, downstream_log=downstream_log)
            assert scope.report is not None
            assert scope.report.rows == 4

        # Every file Ray removes must be replayed, including the longer task name.
        assert not list(Path(resumed_attempt.workspace.checkpoints).glob("orphaned_write_*.parquet"))
        assert not list(Path(resumed_attempt.workspace.results).glob(f"orphaned_write_*.{STAGED_FILE_EXTENSION}"))

        # Verify completed sources were never re-read and committed spans were skipped.
        assert sorted(cut_log.read_text().splitlines()) == ["s3_partial", "s4_untouched"]
        assert sorted(downstream_log.read_text().splitlines()) == [
            "s3_partial|s3_partial:span-1",
            "s3_partial|s3_partial:span-3",
            "s4_untouched|s4_untouched:span-0",
            "s4_untouched|s4_untouched:span-1",
        ]

        # Delete processing marker and run full run_append: every source is now complete, so nothing re-runs!
        Path(resumed_attempt.workspace.completion).unlink()
        zero_cut = root / "phase2-zero-cut.log"
        zero_downstream = root / "phase2-zero-downstream.log"
        outcome = run_append(
            base_bindings,
            discover_forbidden,
            start_ray=lambda _bindings: None,
            process=lambda s: _run_plan(s, cut_log=zero_cut, downstream_log=zero_downstream),
        )
        assert not zero_cut.exists()
        assert not zero_downstream.exists()
        summary = outcome.summary()
        assert summary["selected_items"] == 5
        assert summary["processed_rows"] == 0
        assert summary["appended_rows"] == 11
        assert summary["errors"] == 1
        assert summary["cleanup_complete"] is True
        assert not Path(resumed_attempt.workspace.root).exists()
        assert "total_spans" not in outcome.dataset.schema.names
        assert "disjoint_col" in outcome.dataset.schema.names

        # Compare published Lance rows with a clean reference run.
        clean_bindings = _bindings(root, name="clean", rows_per_checkpoint=3, rows_per_fragment=5)
        clean_outcome = run_append(
            clean_bindings,
            _discovered_sources,
            start_ray=lambda _bindings: None,
            process=lambda s: _run_plan(
                s, cut_log=root / "clean-cut.log", downstream_log=root / "clean-downstream.log"
            ),
        )
        cols = _OUTPUT_SCHEMA.names
        resumed_rows = outcome.dataset.to_table(columns=cols)
        clean_rows = clean_outcome.dataset.to_table(columns=cols)
        assert resumed_rows.schema.equals(clean_rows.schema, check_metadata=True)
        assert sorted(map(canonical_json, resumed_rows.to_pylist())) == sorted(
            map(canonical_json, clean_rows.to_pylist())
        )
    finally:
        ray.shutdown()


def run_mid_source_phase(root_str: str, phase: str) -> None:
    """Drive phase 1 (mid-source interruption) or phase 2 (fresh-cluster resume & clean parity)."""
    root = Path(root_str)
    if phase == "interrupt":
        _run_mid_source_interrupt(root)
        return
    if phase == "resume":
        _run_mid_source_resume(root)
        return
    msg = f"Unknown phase: {phase}"
    raise ValueError(msg)


def run_drift_phase(root_str: str, phase: str) -> None:
    """Commit one of three spans, then try both kinds of drift against that checkpoint."""
    root = Path(root_str)
    bindings = _bindings(root, name="drift", rows_per_checkpoint=1)
    start_local_cluster(4, io_slots=0)
    try:
        if phase == "interrupt":
            sources = pa.Table.from_pylist(
                [
                    {
                        "source_id": "s_drift",
                        "source_uri": "s3://example-bucket/s.mp4",
                        "planned_spans": 3,
                        "fail_source": False,
                    }
                ],
                schema=_INPUT_SCHEMA,
            )
            attempt = reconcile_and_select_attempt(bindings, lambda: sources)
            assert attempt.workspace is not None
            with checkpointed_processing(attempt) as scope:
                _run_plan(
                    scope,
                    cut_log=root / "drift-p1-cut.log",
                    downstream_log=root / "drift-p1-down.log",
                    emit_only={"s_drift": [1]},
                )
            Path(attempt.workspace.completion).unlink()
            return

        discover_forbidden = Mock(side_effect=AssertionError("Must resume saved workspace"))
        for drift_mode, expected_msg in (
            ("count", "Subitem count drifted"),
            ("id", "Checkpointed subitem IDs drifted"),
        ):
            with pytest.raises(Exception, match=expected_msg):
                run_append(
                    bindings,
                    discover_forbidden,
                    start_ray=lambda _bindings: None,
                    process=partial(
                        _run_plan,
                        cut_log=root / f"drift-{drift_mode}-p2-cut.log",
                        downstream_log=root / f"drift-{drift_mode}-p2-down.log",
                        drift_mode=drift_mode,
                    ),
                )
            assert DataContext.get_current().checkpoint_config is None
            assert lance.dataset(bindings.uri).count_rows() == 0
    finally:
        ray.shutdown()


@pytest.mark.integration
def test_shared_scenario_resumes_a_checkpointed_multirow_item(tmp_path: Path) -> None:
    """The first completed item spans multiple checkpoints and downstream steps owe work per span."""
    for phase in ("checkpoint", "resume"):
        run_in_fresh_driver(f"{_MODULE}:run_shared_phase", str(tmp_path), phase)


@pytest.mark.integration
def test_fresh_cluster_resumes_mid_source_fanout_and_matches_clean_run(tmp_path: Path) -> None:
    """Mid-source interruption cleans pending writes, skips done sources & spans, and matches a clean run."""
    for phase in ("interrupt", "resume"):
        run_in_fresh_driver(f"{_MODULE}:run_mid_source_phase", str(tmp_path), phase)


@pytest.mark.integration
def test_fresh_cluster_fails_loudly_on_cut_nondeterminism_drift(tmp_path: Path) -> None:
    """Span count or ID drift across retries fails loudly without publishing partial rows."""
    for phase in ("interrupt", "resume"):
        run_in_fresh_driver(f"{_MODULE}:run_drift_phase", str(tmp_path), phase)
