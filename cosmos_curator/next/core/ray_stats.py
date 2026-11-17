# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-operator execution statistics for tuning Ray Data plans.

``execution_stats`` condenses Ray Data's statistics for an executed dataset into a
JSON-ready report: the plan's ``elapsed_s`` and spilled bytes, and one entry per
physical operator, upstream first, under Ray Data's operator names. The "Reading
execution statistics" section of ``docs/curator/design/ray-data.md`` defines the
fields and how to read them.

Ray times blocks with each worker's monotonic clock, which differs between nodes,
so the report takes ``elapsed_s`` from the driver and reports no per-operator
time windows. Task counts come from the driver and task times from the workers;
block timings stand in where workers report none. A field Ray does not measure
is null, such as a shuffle's transform time or an older shuffle strategy's task
counts.

The report is diagnostic, so collecting it never fails a run. It reads Ray
Data's developer stats API and the attributes of Ray's internal summary types,
which change between Ray releases; an unreadable summary yields ``None`` with a
warning. A real-Ray integration test asserts every field instead, so a Ray
upgrade that breaks the report fails CI rather than silently dropping it.
"""

from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

import ray.data
from loguru import logger

if TYPE_CHECKING:
    from ray.data._internal.stats import DatasetStatsSummary, StatsSummary

_PRECISION = 3


def _seconds(value: float | None) -> float | None:
    return None if value is None else round(float(value), _PRECISION)


def _total(stats: Iterable["StatsSummary | None"]) -> float | None:
    """Sum the totals of the distributions an operator's sub-stages measured."""
    totals = [float(stat.sum) for stat in stats if stat is not None]
    return sum(totals) if totals else None


def _metric(metrics: Mapping[str, Any], name: str) -> float | None:
    value = metrics.get(name)
    return None if value is None else float(value)


def _bytes(metrics: Mapping[str, Any], name: str) -> int | None:
    value = metrics.get(name)
    return None if value is None else int(value)


def _peak(metrics: Mapping[str, Any], name: str) -> int | None:
    distribution = metrics.get(name)
    if not isinstance(distribution, Mapping) or not distribution.get("num_samples"):
        return None
    maximum = distribution.get("max")
    return None if maximum is None else int(maximum)


def _upstream_first(summary: "DatasetStatsSummary") -> Iterator["DatasetStatsSummary"]:
    """Yield each summary that ran operators once, after the summaries it consumed."""
    seen: set[int] = set()

    def visit(node: "DatasetStatsSummary") -> Iterator["DatasetStatsSummary"]:
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent in node.parents:
            yield from visit(parent)
        if node.operators_stats:
            yield node

    yield from visit(summary)


def _operator_entry(node: "DatasetStatsSummary", *, plan_seconds: float) -> dict[str, object]:
    """Report one physical operator, combining the sub-stages of an all-to-all operator."""
    operators = node.operators_stats
    metrics = node.extra_metrics
    block_time = _total(op.wall_time for op in operators)
    if len(operators) == 1:
        # The driver counts tasks and the workers time them: the default shuffle's blocks carry no task index,
        # and its reduce emits blocks it never timed, even when a fused next step's function runs there.
        finished = metrics.get("num_tasks_finished")
        tasks = None if finished is None else int(finished)
        task_time = _metric(metrics, "task_worker_completion_time_s") or block_time
        # Ray records zero for a transform chain it does not time, as in a shuffle.
        transform_time = _total([operators[0].block_transform_time]) or None
    else:
        # Sub-stages mark an older shuffle strategy's sort or shuffle, whose tasks Ray does not count.
        tasks, task_time, transform_time = None, block_time, None
    rows_in = operators[0].total_input_num_rows
    rows_out, bytes_out = operators[-1].output_num_rows, operators[-1].output_size_bytes
    return {
        "operator": node.base_name,
        "tasks": tasks,
        "rows_in": None if rows_in is None else int(rows_in),
        "rows_out": None if rows_out is None else int(rows_out.sum),
        "bytes_out": None if bytes_out is None else int(bytes_out.sum),
        "task_time_s": _seconds(task_time),
        "transform_time_s": _seconds(transform_time),
        "mean_concurrency": _seconds(task_time / plan_seconds) if task_time is not None and plan_seconds > 0 else None,
        "submission_backpressure_s": _seconds(_metric(metrics, "task_submission_backpressure_time")),
        "output_backpressure_s": _seconds(_metric(metrics, "task_output_backpressure_time")),
        "mean_scheduling_s": _seconds(_metric(metrics, "average_task_scheduling_time_s")),
        "peak_task_memory_bytes": _peak(metrics, "max_uss_bytes"),
        "spilled_bytes": _bytes(metrics, "obj_store_mem_spilled"),
    }


def summarize_stats(summary: "DatasetStatsSummary") -> dict[str, object] | None:
    """Condense a Ray Data stats summary, or return ``None`` when no operator ran.

    ``summary.time_total_s`` is the driver's time from the start of execution to
    its final statistics, the one duration that compares clocks of a single host.
    """
    nodes = list(_upstream_first(summary))
    if not nodes:
        return None
    plan_seconds = float(summary.time_total_s)
    return {
        "elapsed_s": _seconds(plan_seconds),
        "spilled_bytes": int(summary.dataset_bytes_spilled),
        "operators": [_operator_entry(node, plan_seconds=plan_seconds) for node in nodes],
    }


def execution_stats(dataset: ray.data.Dataset) -> dict[str, object] | None:
    """Report an executed dataset's per-operator statistics, or ``None`` when they are unavailable.

    Call it after the dataset executes, for example after ``write_datasink`` or ``materialize``.
    """
    try:
        return summarize_stats(dataset.get_stats_summary())
    except Exception as exc:  # noqa: BLE001 -- statistics are diagnostic and must not fail a run
        logger.warning("Ray Data execution statistics are unavailable: {!r}", exc)
        return None
