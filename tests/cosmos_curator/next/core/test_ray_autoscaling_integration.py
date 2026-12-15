# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""IO-limited download pools shrink under backpressure and grow when demand returns."""

import time
from pathlib import Path
from typing import Any, ClassVar

import pytest
import ray
from ray.data import ActorPoolStrategy
from ray.data._internal.execution.backpressure_policy import (
    ENABLED_BACKPRESSURE_POLICIES,
    ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY,
    BackpressurePolicy,
)
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.execution.interfaces import PhysicalOperator
from ray.data._internal.execution.streaming_executor import StreamingExecutor

from cosmos_curator.next.core.ray_autoscaling import (
    configure_download_actor_autoscaling,
    configure_model_actor_autoscaling,
)


def _wait_for_file(path: Path) -> None:
    deadline = time.monotonic() + 90
    while not path.exists():
        assert time.monotonic() < deadline, f"Controller did not release {path.name}"
        time.sleep(0.02)


class _Download:
    def __init__(self, root: str) -> None:
        self._root = Path(root)

    def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
        # Finish two of the first four tasks. At zero utilization Ray could shrink the pool on its own.
        _wait_for_file(self._root / ("first_pair" if row["id"] < 2 else "finish"))
        return row


class _PauseDownloads(BackpressurePolicy):
    """Keep the backlog queued while letting the first pair's outputs drain."""

    def can_add_input(self, op: PhysicalOperator) -> bool:
        return op.name != "Map(_Download)" or op.metrics.num_inputs_received < 4 or _ObservePool.shrank


class _ObservePool(ExecutionCallback):
    root: ClassVar[Path]
    saw_pending_with_idle: ClassVar[bool] = False
    shrank: ClassVar[bool] = False
    grew_again: ClassVar[bool] = False

    def __init__(self) -> None:
        self._deadline = time.monotonic() + 60

    def on_execution_step(self, executor: StreamingExecutor) -> None:
        for op, state in (executor._topology or {}).items():
            if op.name != "Map(_Download)":
                continue
            info = op.get_actor_info()
            if info.active == 4 and info.pending == 1:
                self.root.joinpath("first_pair").touch()
            if info.pending and info.idle and state.total_enqueued_input_blocks():
                type(self).saw_pending_with_idle = True
            if self.saw_pending_with_idle and info.active == 2 and info.running == 3 and info.pending == 0:
                type(self).shrank = True
            if self.shrank and info.active >= 4:
                type(self).grew_again = True
                self.root.joinpath("finish").touch()
            assert self.grew_again or time.monotonic() < self._deadline, f"Pool did not shrink and regrow: {info}"


@pytest.mark.integration
@pytest.mark.parametrize("combined", [False, True], ids=["download-only", "combined-with-model"])
def test_download_pool_shrinks_with_pending_actor_and_regrows(
    curator_io_cluster: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, combined: bool
) -> None:
    """A fifth unschedulable IO actor must not pin four live actors under backpressure."""
    del curator_io_cluster
    monkeypatch.setattr(_ObservePool, "root", tmp_path, raising=False)
    monkeypatch.setattr(_ObservePool, "saw_pending_with_idle", False)
    monkeypatch.setattr(_ObservePool, "shrank", False)
    monkeypatch.setattr(_ObservePool, "grew_again", False)
    # One row per task, in order, so the first two rows are among the four initial downloads.
    source = ray.data.range(16, override_num_blocks=16)
    source.context.execution_options.preserve_order = True
    source.context.enable_progress_bars = False
    source.context.autoscaling_config.actor_pool_util_downscaling_threshold = 0.5
    source.context.set_config(
        ENABLED_BACKPRESSURE_POLICIES_CONFIG_KEY, [*ENABLED_BACKPRESSURE_POLICIES, _PauseDownloads]
    )
    # Observe before ReleasePendingDownloadActors cancels the pending actor on the same step.
    source.context.custom_execution_callback_classes.append(_ObservePool)
    configure_download_actor_autoscaling(source.context)
    if combined:
        configure_model_actor_autoscaling(source.context)
    downloads = source.map(
        _Download,
        fn_constructor_args=(str(tmp_path),),
        compute=ActorPoolStrategy(min_size=1, initial_size=5, max_tasks_in_flight_per_actor=1),
        # The shared test cluster has sixteen IO slots: four actors can start,
        # while the fifth remains pending until an existing actor releases them.
        resources={"curator_io": 4},
        num_cpus=0.25,
        memory=128 * 1024**2,
        max_concurrency=1,
    )
    try:
        result = downloads.materialize()
        assert [row["id"] for row in result.take_all()] == list(range(16))
        assert _ObservePool.saw_pending_with_idle
        assert _ObservePool.shrank
        assert _ObservePool.grew_again
    finally:
        (tmp_path / "first_pair").touch()
        (tmp_path / "finish").touch()
