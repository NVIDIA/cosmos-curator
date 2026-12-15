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


def test_model_and_download_autoscaling_compose_in_either_order() -> None:
    """Combined plans keep model downscaling protection, 1-actor IO ramp, and one cleanup callback."""
    download_first = DataContext()
    configure_download_actor_autoscaling(download_first)
    configure_model_actor_autoscaling(download_first)
    configure_download_actor_autoscaling(download_first)

    model_first = DataContext()
    configure_model_actor_autoscaling(model_first)
    configure_download_actor_autoscaling(model_first)
    configure_model_actor_autoscaling(model_first)

    for context in (download_first, model_first):
        assert context.autoscaling_config.actor_pool_util_upscaling_threshold == 1.0
        assert context.autoscaling_config.actor_pool_max_upscaling_delta == 1
        assert context.autoscaling_config.actor_pool_util_downscaling_threshold == 0.0
        assert context.custom_execution_callback_classes.count(ReleasePendingDownloadActors) == 1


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


@pytest.fixture
def pool_time(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Control Ray's scale-down cooldown and let mock actors become ready without starting Ray."""
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(actor_pool_map_operator, "time", SimpleNamespace(time=clock))
    monkeypatch.setattr(actor_pool_map_operator.ray, "get", lambda _: "test-node")
    return clock


def _make_model_pool() -> _ActorPool:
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
    return pool


def _make_download_pool(*, running: int, pending: int, minimum: int = 1) -> _ActorPool:
    usage = ExecutionResources(cpu=0.25, memory=512 * 1024**2)
    pool = _ActorPool(
        lambda *_: (Mock(), Mock(), usage),
        AutoscalingActorConfig(
            min_size=minimum,
            max_size=float("inf"),
            initial_size=minimum,
            max_tasks_in_flight_per_actor=1,
            max_actor_concurrency=1,
            per_actor_resource_usage=usage,
        ),
    )
    pool.scale(ActorPoolScalingRequest.upscale(delta=running + pending))
    for ref in pool.get_pending_actor_refs()[:running]:
        pool.pending_to_running(ref)
    return pool


def _make_pool_op(
    pool: _ActorPool, context: DataContext, *, io_slots: int = 0, enqueued_blocks: int = 0
) -> tuple[Mock, Mock]:
    """Build a mock ActorPoolMapOperator and OpState backed by a real Ray pool."""
    op = Mock(spec=ActorPoolMapOperator, actor_pool=pool)
    op._ray_remote_args = {"resources": {"curator_io": io_slots}} if io_slots else {}
    op.data_context = context
    op.metrics.num_inputs_received = 100
    op.metrics.average_num_inputs_per_task = 1
    op.get_autoscaling_actor_pools.return_value = [pool]
    op.has_completed.return_value = False
    op._inputs_complete = False
    state = Mock(op=op)
    state.total_enqueued_input_blocks.return_value = enqueued_blocks
    state._scheduling_status.under_resource_limits = True
    return op, state


@pytest.mark.parametrize("model_settings", [False, True], ids=["download-only", "model-first"])
@pytest.mark.parametrize("pending", [0, 1])
def test_download_cleanup_with_zero_plan_threshold(pool_time: Mock, pending: int, *, model_settings: bool) -> None:
    """Only explicit model settings override a zero download threshold."""
    context = DataContext()
    context.autoscaling_config.actor_pool_util_downscaling_threshold = 0.0
    if model_settings:
        configure_model_actor_autoscaling(context)
    configure_download_actor_autoscaling(context)
    pool = _make_download_pool(running=2, pending=pending)
    pool.on_task_submitted(pool.select_actors())
    op, state = _make_pool_op(pool, context, io_slots=1, enqueued_blocks=100)
    pool_time.return_value = 11.0
    ReleasePendingDownloadActors().on_execution_step(Mock(_topology={op: state}))
    assert pool.current_size() == (1 if model_settings else 2) + pending


@pytest.mark.parametrize(
    ("group_size", "pending", "minimum", "busy_group", "expected_live", "expected_pending"),
    [
        (2, 0, 1, "restarting", 1, 0),  # Both live actors are idle.
        (1, 0, 1, "restarting", 1, 0),  # Keep the last live actor.
        (2, 0, 2, "restarting", 2, 0),  # The minimum applies to live capacity.
        (2, 0, 1, "live", 2, 0),  # Only restarting actors are idle.
        (2, 1, 1, "restarting", 2, 0),  # Idle live actors cancel a pending actor despite restarting tasks.
        (2, 1, 1, "live", 2, 1),  # Busy live actors keep a pending actor even with idle restarting actors.
    ],
)
def test_combined_download_cleanup_during_restarts(
    pool_time: Mock,
    group_size: int,
    pending: int,
    minimum: int,
    busy_group: str,
    expected_live: int,
    expected_pending: int,
) -> None:
    """Release surplus pending or live capacity without disturbing tasks on restarting actors."""
    context = DataContext()
    configure_download_actor_autoscaling(context)
    configure_model_actor_autoscaling(context)
    pool = _make_download_pool(running=0, pending=2 * group_size + pending, minimum=minimum)
    actors = [pool.pending_to_running(ref) for ref in pool.get_pending_actor_refs()[: 2 * group_size]]
    live, restarting = actors[:group_size], actors[group_size:]
    for actor in live:
        actor._get_local_state.return_value = actor_pool_map_operator._ACTOR_STATE_ALIVE
    for actor in restarting:
        actor._get_local_state.return_value = actor_pool_map_operator._ACTOR_STATE_RESTARTING
    busy = live if busy_group == "live" else restarting
    for actor in busy:
        pool.on_task_submitted(actor)
    pool.refresh_actor_state()

    op, state = _make_pool_op(pool, context, io_slots=1)
    pool_time.return_value = 11.0
    ReleasePendingDownloadActors().on_execution_step(Mock(_topology={op: state}))
    assert pool.num_alive_actors() == expected_live
    assert pool.num_pending_actors() == expected_pending
    assert pool.num_restarting_actors() == len(restarting)
    assert pool.num_tasks_in_flight() == len(busy)


@pytest.mark.parametrize("model_settings", [False, True], ids=["download-settings", "combined-settings"])
def test_download_pool_shrinks_and_regrows_while_model_pool_follows_plan_threshold(
    pool_time: Mock, *, model_settings: bool
) -> None:
    """Downloads release slots at half utilization. Only the model policy protects busy GPU pools."""
    context = DataContext()
    context.autoscaling_config.actor_pool_util_downscaling_threshold = 0.5
    configure_download_actor_autoscaling(context)
    if model_settings:
        configure_model_actor_autoscaling(context)

    downloads = _make_download_pool(running=4, pending=1)
    active_downloads = []
    for _ in range(2):
        actor = downloads.select_actors()
        downloads.on_task_submitted(actor)
        active_downloads.append(actor)
    models = _make_model_pool()
    busy_model = models.select_actors()
    models.on_task_submitted(busy_model)

    io_op, io_state = _make_pool_op(downloads, context, io_slots=1, enqueued_blocks=100)
    model_op, model_state = _make_pool_op(models, context)
    topology = {io_op: io_state, model_op: model_state}
    resources = Mock(
        get_allocation=Mock(return_value=None),
        get_op_usage=Mock(return_value=None),
        get_budget=Mock(return_value=None),
    )
    autoscaler = BacklogAwareActorAutoscaler(topology, resources, config=context.autoscaling_config)
    callback = ReleasePendingDownloadActors()
    executor = Mock(_topology=topology)

    def step() -> None:
        autoscaler.try_trigger_scaling()
        callback.on_execution_step(executor)

    step()
    assert (downloads.current_size(), models.current_size()) == (5, 4)
    pool_time.return_value = 11.0  # Past Ray's ten-second scale-down cooldown.
    step()
    assert downloads.num_pending_actors() == 0
    assert downloads.num_running_actors() == 4

    # Two tasks meet the 0.5 threshold on four actors and exceed it on three.
    step()
    assert downloads.num_running_actors() == 3
    step()
    assert downloads.num_running_actors() == 3
    assert downloads.num_active_actors() == downloads.num_tasks_in_flight() == 2
    assert models.num_running_actors() == (4 if model_settings else 2)

    # Ray handles zero utilization without a second removal by the callback.
    for actor in active_downloads:
        downloads.on_task_completed(actor)
    models.on_task_completed(busy_model)
    step()
    assert downloads.num_running_actors() == 2

    # A backlog of 100 tasks requests only one new actor. A late worker can start it.
    while downloads.num_idle_actors():
        downloads.on_task_submitted(downloads.select_actors())
    step()
    assert downloads.num_pending_actors() == 1
    downloads.pending_to_running(downloads.get_pending_actor_refs()[0])
    assert downloads.num_running_actors() == 3
    step()
    assert models.num_running_actors() == models.min_size() == 2


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize(
    ("running", "active", "pending", "minimum", "inputs", "io_slots"),
    [
        (0, 0, 3, 1, 1, 1),  # No ready actors.
        (2, 2, 3, 1, 1, 1),  # Pending actors alone lower utilization. Ready actors are busy.
        (2, 0, 1, 3, 1, 1),  # Already at the minimum.
        (4, 3, 1, 1, 1, 1),  # Above the threshold with a pending actor.
        (4, 3, 0, 1, 1, 1),  # Above the threshold without one.
        (2, 0, 1, 1, 0, 1),  # Initial provisioning.
        (2, 0, 1, 1, 1, 0),  # Non-IO pool with a pending actor.
        (4, 1, 0, 1, 1, 0),  # Non-IO pool with idle actors.
        (2, 0, 0, 1, 1, 1),  # Ray already handles fully idle pools.
    ],
)
def test_download_cleanup_leaves_needed_capacity_alone(
    pool_time: Mock,
    running: int,
    active: int,
    pending: int,
    minimum: int,
    inputs: int,
    io_slots: int,
    *,
    combined: bool,
) -> None:
    """Only an underutilized IO pool with spare ready capacity can be scaled down by the callback."""
    context = DataContext()
    context.autoscaling_config.actor_pool_util_downscaling_threshold = 0.5
    configure_download_actor_autoscaling(context)
    if combined:
        configure_model_actor_autoscaling(context)
    pool = _make_download_pool(running=running, pending=pending, minimum=minimum)
    for _ in range(active):
        pool.on_task_submitted(pool.select_actors())
    op, state = _make_pool_op(pool, context, io_slots=io_slots)
    op.metrics.num_inputs_received = inputs
    pool_time.return_value = 11.0
    ReleasePendingDownloadActors().on_execution_step(Mock(_topology={op: state}))
    assert pool.current_size() == running + pending
