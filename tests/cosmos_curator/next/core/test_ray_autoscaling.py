# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actor-pool sizing and the plan-scoped autoscaling for model and download pools."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import (
    ActorPoolScalingRequest,
    AutoscalingActorConfig,
)
from ray.data._internal.actor_autoscaler.backlog_aware_actor_autoscaler import BacklogAwareActorAutoscaler
from ray.data._internal.execution.interfaces.execution_options import ExecutionResources
from ray.data._internal.execution.operators import actor_pool_map_operator
from ray.data._internal.execution.operators.actor_pool_map_operator import ActorPoolMapOperator, _ActorPool
from ray.data.context import DataContext

from cosmos_curator.next.core.ray_autoscaling import (
    ReleasePendingDownloadActors,
    actor_pool_ceiling,
    configure_download_actor_autoscaling,
    configure_model_actor_autoscaling,
)


@pytest.mark.parametrize(
    ("concurrency", "rows", "batch_size", "expected"),
    [
        ("auto", 1000, 32, 32),  # One actor per batch, rounded up.
        ("auto", 31, 32, 1),
        ("auto", 33, 32, 2),
        ("auto", 0, 32, 1),  # A pool of zero would stall the plan.
        (4, 1000, 32, 4),  # A configured count caps the pool lower.
        (100, 1000, 32, 32),  # The work caps a configured count too.
    ],
)
def test_actor_pool_ceiling_allows_one_actor_per_batch(
    concurrency: int | str, rows: int, batch_size: int, expected: int
) -> None:
    """A small run cannot load more models than it has batches; a large one is bounded by live resources."""
    assert actor_pool_ceiling(concurrency, rows=rows, batch_size=batch_size) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("concurrency", "rows", "batch_size", "message"),
    [
        (0, 10, 2, "concurrency must be a positive actor count or auto"),
        ("eager", 10, 2, "concurrency must be a positive actor count or auto"),
        ("auto", -1, 2, "rows must not be negative"),
        ("auto", 10, 0, "batch_size must be positive"),
    ],
)
def test_actor_pool_ceiling_rejects_invalid_inputs(
    concurrency: object, rows: int, batch_size: int, message: str
) -> None:
    """Direct callers get a clear error instead of a pool Ray cannot use."""
    with pytest.raises(ValueError, match=message):
        actor_pool_ceiling(concurrency, rows=rows, batch_size=batch_size)  # type: ignore[arg-type]


def test_model_autoscaling_configuration_is_scoped() -> None:
    """The settings land on the plan's context and never on the ambient one."""
    context = DataContext()
    original = (
        context.autoscaling_config.actor_pool_util_upscaling_threshold,
        context.autoscaling_config.actor_pool_util_downscaling_threshold,
    )
    scoped = context.copy()
    configure_model_actor_autoscaling(scoped)
    assert scoped.autoscaling_config.actor_pool_util_upscaling_threshold == 1.0
    assert scoped.autoscaling_config.actor_pool_max_upscaling_delta is None
    assert scoped.autoscaling_config.actor_pool_util_downscaling_threshold == 0.0
    assert (
        context.autoscaling_config.actor_pool_util_upscaling_threshold,
        context.autoscaling_config.actor_pool_util_downscaling_threshold,
    ) == original


def test_model_and_download_autoscaling_refuse_to_share_a_plan() -> None:
    """One plan has one autoscaling configuration, and the download pool needs Ray's downscaling threshold."""
    download_first = DataContext()
    configure_download_actor_autoscaling(download_first)
    with pytest.raises(ValueError, match="download pool"):
        configure_model_actor_autoscaling(download_first)

    model_first = DataContext()
    configure_model_actor_autoscaling(model_first)
    with pytest.raises(ValueError, match="model-pool autoscaling"):
        configure_download_actor_autoscaling(model_first)


@pytest.mark.parametrize("model_settings", [False, True])
def test_model_pools_keep_loaded_actors_while_work_is_in_flight(
    monkeypatch: pytest.MonkeyPatch, *, model_settings: bool
) -> None:
    """Ray's default threshold retires actors above the floor in a lull; the model settings wait for idleness."""
    now = [0.0]
    monkeypatch.setattr(actor_pool_map_operator, "time", SimpleNamespace(time=lambda: now[0]))
    monkeypatch.setattr(actor_pool_map_operator.ray, "get", lambda _: "test-node")
    usage = ExecutionResources(cpu=1, gpu=1)
    pool = _ActorPool(
        lambda *_: (Mock(), Mock(), usage),
        AutoscalingActorConfig(
            min_size=2,
            max_size=8,
            initial_size=2,
            max_tasks_in_flight_per_actor=2,
            max_actor_concurrency=1,
            per_actor_resource_usage=usage,
        ),
    )
    # Two actors above the floor, as for GPUs that joined after the plan started.
    pool.scale(ActorPoolScalingRequest.upscale(delta=4))
    for ref in pool.get_pending_actor_refs():
        pool.pending_to_running(ref)
    busy = pool.select_actors()
    pool.on_task_submitted(busy)
    now[0] = 11.0  # Past Ray's ten-second scale-down debounce.

    op = Mock(spec=ActorPoolMapOperator)
    op.data_context = DataContext()
    if model_settings:
        configure_model_actor_autoscaling(op.data_context)
    op.metrics.num_inputs_received = 100
    op.metrics.average_num_inputs_per_task = 1
    op.get_autoscaling_actor_pools.return_value = [pool]
    op.has_completed.return_value = False
    op._inputs_complete = False
    state = Mock()
    state.op = op
    state.total_enqueued_input_blocks.return_value = 0
    state._scheduling_status.under_resource_limits = True
    resources = Mock()
    resources.get_allocation.return_value = None
    resources.get_op_usage.return_value = None
    resources.get_budget.return_value = None
    autoscaler = BacklogAwareActorAutoscaler({op: state}, resources, config=op.data_context.autoscaling_config)

    for _ in range(3):
        autoscaler.try_trigger_scaling()
    assert pool.num_running_actors() == (4 if model_settings else 2)

    # A fully idle pool still shrinks to its floor, and never below it.
    pool.on_task_completed(busy)
    for _ in range(3):
        autoscaler.try_trigger_scaling()
    assert pool.num_running_actors() == 2


def test_download_autoscaling_configuration_is_scoped_and_idempotent() -> None:
    """Repeated configuration preserves other callbacks and never mutates the ambient context."""
    context = DataContext()
    original = list(context.custom_execution_callback_classes)
    original_max_delta = context.autoscaling_config.actor_pool_max_upscaling_delta
    scoped = context.copy()
    configure_download_actor_autoscaling(scoped)
    configure_download_actor_autoscaling(scoped)
    assert scoped.autoscaling_config.actor_pool_util_upscaling_threshold == 1.0
    assert scoped.autoscaling_config.actor_pool_max_upscaling_delta == 1
    assert scoped.custom_execution_callback_classes == [*original, ReleasePendingDownloadActors]
    assert context.autoscaling_config.actor_pool_max_upscaling_delta == original_max_delta
    assert context.custom_execution_callback_classes == original


def test_pending_actor_cleanup_preserves_cooldown_active_tasks_and_future_growth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise Ray's real pool and autoscaler with only Core actor creation mocked."""
    now = [0.0]
    monkeypatch.setattr(actor_pool_map_operator, "time", SimpleNamespace(time=lambda: now[0]))
    monkeypatch.setattr(actor_pool_map_operator.ray, "get", lambda _: "test-node")
    usage = ExecutionResources(cpu=0.25, memory=512 * 1024**2)
    pool = _ActorPool(
        lambda *_: (Mock(), Mock(), usage),
        AutoscalingActorConfig(
            min_size=1,
            max_size=float("inf"),
            initial_size=1,
            max_tasks_in_flight_per_actor=1,
            max_actor_concurrency=1,
            per_actor_resource_usage=usage,
        ),
    )
    pool.scale(ActorPoolScalingRequest.upscale(delta=17))
    for ref in pool.get_pending_actor_refs()[:16]:
        pool.pending_to_running(ref)
    for _ in range(7):
        pool.on_task_submitted(pool.select_actors())

    op = Mock(spec=ActorPoolMapOperator)
    op._ray_remote_args = {"resources": {"curator_io": 1}}
    op.data_context = DataContext()
    configure_download_actor_autoscaling(op.data_context)
    op.metrics.num_inputs_received = 100
    op.metrics.average_num_inputs_per_task = 1
    op.get_autoscaling_actor_pools.return_value = [pool]
    op.has_completed.return_value = False
    op._inputs_complete = False
    state = Mock()
    state.op = op
    state.total_enqueued_input_blocks.return_value = 100
    state._scheduling_status.under_resource_limits = True
    topology = {op: state}
    resources = Mock()
    resources.get_allocation.return_value = None
    resources.get_op_usage.return_value = None
    resources.get_budget.return_value = None
    autoscaler = BacklogAwareActorAutoscaler(topology, resources, config=op.data_context.autoscaling_config)
    callback = ReleasePendingDownloadActors()
    executor = Mock(_topology=topology)

    autoscaler.try_trigger_scaling()
    assert pool.current_size() == 17
    callback.on_execution_step(executor)
    assert pool.num_pending_actors() == 1  # The ten-second cooldown still applies.
    now[0] = 11.0
    callback.on_execution_step(executor)
    assert pool.num_pending_actors() == 0
    assert pool.num_running_actors() == 16
    for _ in range(5):
        autoscaler.try_trigger_scaling()
    assert pool.num_running_actors() == 13  # Seven tasks exceed the 0.5 threshold again.
    assert pool.num_active_actors() == pool.num_tasks_in_flight() == 7

    # A backlog of 100 tasks requests only one new actor; a late worker can start it.
    while pool.num_idle_actors():
        pool.on_task_submitted(pool.select_actors())
    autoscaler.try_trigger_scaling()
    callback.on_execution_step(executor)
    assert pool.num_pending_actors() == 1
    pool.pending_to_running(pool.get_pending_actor_refs()[0])
    assert pool.num_running_actors() == 14


@pytest.mark.parametrize(
    ("alive", "active", "pending", "size", "minimum", "util", "inputs", "io_slots"),
    [
        (0, 0, 3, 3, 1, 0.0, 1, 1),  # Starting or restarting actors are not idle capacity.
        (2, 2, 3, 5, 1, 0.4, 1, 1),  # Pending actors alone lower utilization; ready actors are busy.
        (2, 0, 1, 3, 3, 0.0, 1, 1),  # Do not scale below the configured minimum.
        (3, 2, 1, 4, 1, 0.75, 1, 1),  # Respect the configured utilization threshold.
        (2, 0, 1, 3, 1, 0.0, 0, 1),  # Do not interfere with initial provisioning.
        (2, 0, 1, 3, 1, 0.0, 1, 0),  # Model and other actor pools are outside this workaround.
        (2, 0, 0, 2, 1, 0.0, 1, 1),  # Ray already handles ordinary idle-actor retirement.
    ],
)
def test_pending_actor_cleanup_leaves_needed_capacity_alone(
    alive: int, active: int, pending: int, size: int, minimum: int, util: float, inputs: int, io_slots: int
) -> None:
    """Only an underutilized IO pool with spare ready capacity can cancel a pending actor."""
    pool = Mock()
    pool.num_alive_actors.return_value = alive
    pool.num_active_actors.return_value = active
    pool.num_pending_actors.return_value = pending
    pool.current_size.return_value = size
    pool.min_size.return_value = minimum
    pool.get_pool_util.return_value = util
    op = Mock(spec=ActorPoolMapOperator)
    op._ray_remote_args = {"resources": {"curator_io": io_slots}}
    op.data_context = DataContext()
    op.metrics.num_inputs_received = inputs
    op.get_autoscaling_actor_pools.return_value = [pool]
    ReleasePendingDownloadActors().on_execution_step(Mock(_topology={op: Mock()}))
    pool.scale.assert_not_called()
