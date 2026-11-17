# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution statistics condense Ray Data's summary into one tuning entry per operator."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.compute as pc
import pytest
import ray
from ray.data.context import ShuffleStrategy

from cosmos_curator.next.core import ray_stats
from cosmos_curator.next.core.config import CheckpointedExecutionConfig
from cosmos_curator.next.core.recovery_workspace import RecoveryWorkspace, checkpoint_writer
from cosmos_curator.next.core.run_report import ProcessingReport

# Fields Ray does not measure for an older shuffle strategy's sort or shuffle, one operator with sub-stages.
_TASK_FIELDS = ("tasks", "transform_time_s")


def _distribution(values: list[float]) -> SimpleNamespace:
    """Stand in for Ray's ``StatsSummary`` of one measured quantity."""
    return SimpleNamespace(sum=sum(values), count=len(values), max=max(values))


def _operator(
    *,
    block_seconds: list[float],
    task_rows: list[int],
    rows_in: int | None,
    transform_seconds: list[float] | None = None,
) -> SimpleNamespace:
    """Stand in for Ray's ``OperatorStatsSummary`` with only the attributes the report reads."""
    return SimpleNamespace(
        wall_time=_distribution(block_seconds),
        block_transform_time=None if transform_seconds is None else _distribution(transform_seconds),
        task_rows=_distribution([float(rows) for rows in task_rows]),
        total_input_num_rows=rows_in,
        output_num_rows=_distribution([float(sum(task_rows))]),
        output_size_bytes=_distribution([float(10 * sum(task_rows))]),
    )


def _summary(
    name: str,
    operators: list[SimpleNamespace],
    *,
    parents: list[SimpleNamespace],
    metrics: dict[str, Any] | None = None,
) -> SimpleNamespace:
    """Stand in for Ray's ``DatasetStatsSummary`` of one physical operator, timed by the driver."""
    return SimpleNamespace(
        base_name=name,
        operators_stats=operators,
        parents=parents,
        extra_metrics=metrics or {},
        dataset_bytes_spilled=0,
        time_total_s=8.0,
    )


def _tasks(finished: int, worker_seconds: float) -> dict[str, Any]:
    """Stand in for the task metrics Ray's driver keeps for an operator."""
    return {"num_tasks_finished": finished, "task_worker_completion_time_s": worker_seconds}


def test_operators_are_reported_upstream_first_with_tuning_signals() -> None:
    """Each physical operator reports its volume, time, concurrency, backpressure, and peak task memory once."""
    source = _summary("Input", [], parents=[])
    # Workers time whole tasks, including input fetches outside the blocks' timings.
    read = _summary(
        "ReadLance->Map(download)",
        [_operator(block_seconds=[1.0, 1.0, 2.0], task_rows=[1, 2], rows_in=0, transform_seconds=[1.0, 1.0, 1.0])],
        parents=[source],
        metrics=_tasks(2, 5.0)
        | {
            "task_submission_backpressure_time": 2.5,
            "task_output_backpressure_time": 0.25,
            "average_task_scheduling_time_s": 0.125,
            "max_uss_bytes": {"num_samples": 3, "max": 1_500_000_000.0},
            "obj_store_mem_spilled": 7,
        },
    )
    # Two branches share the read; it is reported once, before both.
    left = _summary(
        "Map(left)", [_operator(block_seconds=[1.0], task_rows=[3], rows_in=3)], parents=[read], metrics=_tasks(1, 1.0)
    )
    right = _summary(
        "MapBatches(Embedder)",
        [_operator(block_seconds=[4.0, 4.0], task_rows=[3], rows_in=3, transform_seconds=[3.0, 3.5])],
        parents=[read],
        metrics=_tasks(1, 8.0),
    )
    # Ray's driver counts only some of these sub-stages' tasks, and its workers time none of them.
    shuffle = _summary(
        "Shuffle",
        [
            _operator(block_seconds=[0.5], task_rows=[6], rows_in=6),
            _operator(block_seconds=[0.5, 0.5], task_rows=[2, 4], rows_in=6),
        ],
        parents=[left, right],
        metrics=_tasks(1, 0.0),
    )

    report = ray_stats.summarize_stats(shuffle)

    assert report is not None
    assert (report["elapsed_s"], report["spilled_bytes"]) == (8.0, 0)
    operators = report["operators"]
    assert isinstance(operators, list)
    assert [entry["operator"] for entry in operators] == [
        "ReadLance->Map(download)",
        "Map(left)",
        "MapBatches(Embedder)",
        "Shuffle",
    ]
    assert operators[0] == {
        "operator": "ReadLance->Map(download)",
        "tasks": 2,
        "rows_in": 0,
        "rows_out": 3,
        "bytes_out": 30,
        "task_time_s": 5.0,
        "transform_time_s": 3.0,
        "mean_concurrency": 0.625,
        "submission_backpressure_s": 2.5,
        "output_backpressure_s": 0.25,
        "mean_scheduling_s": 0.125,
        "peak_task_memory_bytes": 1_500_000_000,
        "spilled_bytes": 7,
    }
    embedder = operators[2]
    assert (embedder["task_time_s"], embedder["transform_time_s"], embedder["mean_concurrency"]) == (8.0, 6.5, 1.0)
    assert operators[1]["transform_time_s"] is None
    assert embedder["peak_task_memory_bytes"] is None
    # An all-to-all operator's sub-stages form one entry: input of the first, output of the last, timed by their
    # blocks. Task-based fields are null rather than a partial count.
    assert {key: operators[3][key] for key in ("rows_in", "rows_out", "task_time_s", "mean_concurrency")} == {
        "rows_in": 6,
        "rows_out": 6,
        "task_time_s": 1.5,
        "mean_concurrency": 0.188,
    }
    assert [operators[3][key] for key in _TASK_FIELDS] == [None, None]


def test_default_shuffle_tasks_are_counted_by_the_driver_and_timed_by_workers() -> None:
    """Ray's default shuffle runs a map operator and a reduce operator, which can also run the next step's function.

    Their blocks carry no task index, and the reduce emits blocks it never timed, so
    the driver's count and the workers' time stand in. The map side reports no worker
    time, so its blocks time it. Ray times no transform chain in either.
    """
    # An in-memory input keeps no task metrics.
    source = _summary("FromItems", [_operator(block_seconds=[0.25], task_rows=[8], rows_in=0)], parents=[])
    shuffle_map = _summary(
        "HashShuffleMap(keys=('key',), partitions=4)",
        [_operator(block_seconds=[0.5, 0.5], task_rows=[8], rows_in=8, transform_seconds=[0, 0])],
        parents=[source],
        metrics=_tasks(2, 0.0),
    )
    reduce = _summary(
        "HashShuffleReduce(keys=('key',), partitions=4)->MapBatches(dedup_group)",
        [_operator(block_seconds=[1e-5] * 4, task_rows=[8], rows_in=8, transform_seconds=[0] * 4)],
        parents=[shuffle_map],
        metrics=_tasks(4, 6.0),
    )

    report = ray_stats.summarize_stats(reduce)

    assert report is not None
    operators = report["operators"]
    assert isinstance(operators, list)
    task_fields = ("tasks", "task_time_s", "transform_time_s", "mean_concurrency")
    assert [[entry[key] for key in task_fields] for entry in operators] == [
        [None, 0.25, None, 0.031],
        [2, 1.0, None, 0.125],
        [4, 6.0, None, 0.75],
    ]


def test_a_summary_without_operators_reports_nothing() -> None:
    """A dataset that never executed has nothing to tune."""
    assert ray_stats.summarize_stats(_summary("Input", [], parents=[])) is None


def test_unreadable_statistics_never_fail_the_run(
    capfd: pytest.CaptureFixture[str], loguru_records: list[dict[str, Any]]
) -> None:
    """A Ray upgrade that renames a summary attribute costs the report, never the run."""
    dataset = Mock()
    dataset.get_stats_summary.side_effect = AttributeError("'OperatorStatsSummary' object has no attribute 'udf_time'")
    sink = ray_stats.logger.add(sys.stderr, level="WARNING")
    try:
        assert ray_stats.execution_stats(dataset) is None
    finally:
        ray_stats.logger.remove(sink)
    (warning,) = [record["message"] for record in loguru_records if record["level"].name == "WARNING"]
    assert "Ray Data execution statistics are unavailable" in warning
    assert "udf_time" in warning
    assert "udf_time" in capfd.readouterr().err


_ITEMS = pa.schema([pa.field("id", pa.int64(), nullable=False), pa.field("value", pa.int64(), nullable=False)])


def _double(batch: pa.Table) -> pa.Table:
    return pa.table({"id": batch["id"], "value": pc.multiply(batch["id"], 2)}, schema=_ITEMS)


class _Identity:
    def __call__(self, batch: pa.Table) -> pa.Table:
        # A shuffle may relax nullability; staging requires the canonical schema exactly.
        return pa.Table.from_arrays([batch["id"], batch["value"]], schema=_ITEMS)


def _write_items(workspace: RecoveryWorkspace) -> ProcessingReport | None:
    """Run a task step, an older-strategy hash shuffle, and an actor step into checkpointed staging, as recipes do."""
    execution = CheckpointedExecutionConfig(rows_per_checkpoint=5)
    with checkpoint_writer(
        workspace, id_column="id", result_schema=_ITEMS, validate=lambda table: table, execution=execution
    ) as writer:
        items = ray.data.range(20, override_num_blocks=4).map_batches(_double, batch_format="pyarrow")
        items.context.shuffle_strategy = ShuffleStrategy.HASH_SHUFFLE
        grouped = items.groupby("id").map_groups(lambda group: group, batch_format="pyarrow")
        writer.write(
            grouped.map_batches(
                _Identity, batch_format="pyarrow", compute=ray.data.ActorPoolStrategy(min_size=1, max_size=1)
            )
        )
    return writer.report


@pytest.mark.integration
def test_checkpoint_writer_reports_ray_statistics(ray_local: None, tmp_path: Path) -> None:
    """The pinned Ray reports every field of a real checkpointed plan's operators; a rerun stages nothing new.

    Ray's summary types are internal, so this is the test that fails when a Ray
    upgrade changes them, instead of the run report silently losing its statistics.
    """
    del ray_local
    workspace = RecoveryWorkspace(str(tmp_path / "workspace"), {"test": "ray-stats"})
    workspace.ensure(storage_profile="default")

    report = _write_items(workspace)

    assert report is not None
    assert report.rows == 20
    assert report.stats is not None
    # Recipes log and print the summary as JSON, so nothing from Ray may keep a NumPy type.
    assert json.loads(json.dumps({"rows": report.rows, "stats": report.stats})) == {
        "rows": 20,
        "stats": report.stats,
    }
    assert all(value is not None for value in report.stats.values())
    operators = report.stats["operators"]
    assert isinstance(operators, list)
    names = [entry["operator"] for entry in operators]
    shuffles = [entry for entry in operators if entry["operator"].startswith("Shuffle")]
    assert len(shuffles) == 1, names
    assert any("_double" in name for name in names), names
    assert any("_Identity" in name for name in names), names
    assert names[-1].endswith("Write"), names
    for entry in operators:
        assert entry["task_time_s"] > 0, entry
        if entry in shuffles:
            assert [entry[key] for key in _TASK_FIELDS] == [None, None], entry
            assert (entry["rows_in"], entry["rows_out"]) == (20, 20), entry
        else:
            missing = [key for key, value in entry.items() if value is None]
            assert not missing, entry
            assert entry["tasks"] > 0, entry
    assert operators[-1]["rows_in"] == 20

    rerun = _write_items(workspace)
    assert rerun is not None
    assert rerun.rows == 0


_GROUPS = 4
_GROUP_SECONDS = 0.05


def _keyed(batch: pa.Table) -> pa.Table:
    return batch.append_column("key", pa.array(batch["id"].to_numpy() % _GROUPS))


def _slow_group(group: pa.Table) -> pa.Table:
    time.sleep(_GROUP_SECONDS)
    return group


@pytest.mark.integration
def test_default_shuffle_reports_the_grouped_function_time(ray_local: None) -> None:
    """Ray's default shuffle fuses a CPU ``map_groups`` function into its reduce, whose blocks Ray never times.

    The driver's task count and the workers' task time still cover the function, so a
    recipe grouping on the default strategy, such as video-dedup on CPU, sees where its work goes.
    """
    del ray_local
    items = ray.data.range(10 * _GROUPS, override_num_blocks=4).map_batches(_keyed, batch_format="pyarrow")
    items.context.shuffle_strategy = ShuffleStrategy.SHUFFLE_V2
    grouped = items.groupby("key", num_partitions=_GROUPS).map_groups(_slow_group, batch_format="pyarrow")

    stats = ray_stats.execution_stats(grouped.materialize())

    assert stats is not None
    assert json.loads(json.dumps(stats)) == stats
    operators = stats["operators"]
    assert isinstance(operators, list)
    names = [entry["operator"] for entry in operators]
    assert [name.split("(")[0] for name in names] == ["ReadRange->MapBatches", "HashShuffleMap", "HashShuffleReduce"]
    read, shuffle_map, reduce = operators
    assert names[-1].endswith("->MapBatches(_slow_group)"), names
    assert not [key for key, value in read.items() if value is None], read
    for entry in (shuffle_map, reduce):
        assert (entry["rows_in"], entry["rows_out"]) == (10 * _GROUPS, 10 * _GROUPS), entry
        assert entry["tasks"] > 0, entry
        assert entry["task_time_s"] is not None, entry
        assert entry["transform_time_s"] is None, entry
    # One reduce task per partition; every group's call counts toward the reduce's task time.
    assert reduce["tasks"] == _GROUPS
    assert reduce["task_time_s"] >= _GROUPS * _GROUP_SECONDS
    assert reduce["mean_concurrency"] > 0
