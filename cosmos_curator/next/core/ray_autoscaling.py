# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Size actor pools and scope their autoscaling to one plan's context.

Recipes pass these values to their own Ray Data calls. ``actor_pool_ceiling`` turns a
``Concurrency`` setting into a pool's maximum size.

``configure_model_actor_autoscaling`` lets model pools claim GPUs as they appear and
keeps loaded actors while their pool has work in flight.

``configure_download_actor_autoscaling`` bounds download scale-up and releases
surplus pending actors. Ray's backlog-aware autoscaler can request several actors
before any obtains a ``curator_io`` slot, and suppresses utilization-based scale-down
while pending actors are still justified by backlog. Keep media-plan growth at one
actor per decision and cancel a surplus pending actor only when ready actors already
have spare capacity.

The helpers compose in either order on one ``DataContext``. A combined plan keeps
the model downscaling threshold and the download scale-up limit. The callback
applies a separate downscaling threshold to ``curator_io`` pools. This workaround
depends on the pinned Ray executor and actor-pool interfaces.
"""

import math

from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import ActorPoolScalingRequest
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.execution.operators.actor_pool_map_operator import ActorPoolMapOperator
from ray.data._internal.execution.streaming_executor import StreamingExecutor
from ray.data.context import DataContext

from cosmos_curator.core.utils import environment
from cosmos_curator.next.core.config import Concurrency

_DOWNLOAD_THRESHOLD_KEY = "cosmos_curator.download_downscaling_threshold"


def actor_pool_ceiling(concurrency: Concurrency, *, rows: int, batch_size: int) -> int:
    """Return an actor pool's maximum size: at most one actor per batch of the rows this plan reads.

    ``auto`` lets the pool grow with the resources that workers bring, including
    workers that join late, up to that many actors; a number caps it lower. The
    ceiling is computed once, when the plan is built, so it does not shrink as
    batches finish. It only binds on small runs, where it keeps a large cluster
    from loading models that would get no work.

    Args:
        concurrency: The recipe's setting, a positive actor count or ``auto``.
        rows: Rows the plan will send to the pool, such as
            ``enrichment.ProcessingScope.selected_rows`` or
            ``append.ProcessingScope.selected_items``.
        batch_size: Rows per call of the pool's function.

    Returns:
        A positive maximum pool size. Never zero: a pool of zero actors stalls the
        plan instead of waiting for capacity.

    """
    if rows < 0:
        msg = f"rows must not be negative, got {rows}"
        raise ValueError(msg)
    if batch_size < 1:
        msg = f"batch_size must be positive, got {batch_size}"
        raise ValueError(msg)
    batches = max(1, math.ceil(rows / batch_size))
    if concurrency == "auto":
        return batches
    if not isinstance(concurrency, int) or concurrency < 1:
        msg = f"concurrency must be a positive actor count or auto, got {concurrency!r}"
        raise ValueError(msg)
    return min(concurrency, batches)


def configure_model_actor_autoscaling(context: DataContext) -> None:
    """Grow model pools as GPUs appear and keep loaded actors while their pool has work in flight.

    Apply it to the context of a plan whose actor pools load models. Above a pool's
    minimum size, Ray removes an idle actor whenever utilization falls to the
    downscaling threshold, 0.5 by default. A model actor removed in a lull, such as
    one added for a worker that joined after startup, reloads its model when work
    returns. A threshold of 0.0 keeps every actor while any task is in flight. A pool
    with nothing in flight still sheds idle actors toward its minimum, one per
    scheduling step, so a full stall upstream can drop replicas added after startup.

    A plan that also has downloads keeps their one-actor scale-up limit.
    """
    config = context.autoscaling_config
    config.actor_pool_util_upscaling_threshold = 1.0
    if ReleasePendingDownloadActors not in context.custom_execution_callback_classes:
        config.actor_pool_max_upscaling_delta = None
    config.actor_pool_util_downscaling_threshold = 0.0
    # Ray's configured threshold can also be zero on a download-only plan.
    context.set_config(_DOWNLOAD_THRESHOLD_KEY, 0.5)


def configure_download_actor_autoscaling(context: DataContext) -> None:
    """Limit scale-up to one actor per decision and release spare ``curator_io`` capacity."""
    config = context.autoscaling_config
    config.actor_pool_util_upscaling_threshold = 1.0
    config.actor_pool_max_upscaling_delta = 1
    if ReleasePendingDownloadActors not in context.custom_execution_callback_classes:
        context.custom_execution_callback_classes.append(ReleasePendingDownloadActors)


class ReleasePendingDownloadActors(ExecutionCallback):
    """Unblock scale-down for underutilized pools that reserve ``curator_io`` slots.

    In a download-only plan, Ray's autoscaler already retires idle running actors at
    the configured threshold, so this callback only cancels surplus pending actors.
    In a combined plan where ``configure_model_actor_autoscaling`` sets the plan-wide
    downscaling threshold to ``0.0`` to protect GPU model pools, this callback also
    retires idle running ``curator_io`` actors in ``(0.0, 0.5]`` so download pools
    still release unused I/O slots.
    """

    def on_execution_step(self, executor: StreamingExecutor) -> None:
        """Remove at most one surplus pending or idle ``curator_io`` actor per pool, respecting cooldown."""
        for op in executor._topology or ():  # noqa: SLF001 -- pinned Ray execution callback interface
            if not isinstance(op, ActorPoolMapOperator):
                continue
            resources = op._ray_remote_args.get("resources", {})  # noqa: SLF001 -- identify IO pools in pinned Ray
            if resources.get(environment.CURATOR_IO_RESOURCE_NAME, 0) <= 0 or op.metrics.num_inputs_received == 0:
                continue
            configured_threshold = op.data_context.autoscaling_config.actor_pool_util_downscaling_threshold
            download_threshold = op.data_context.get_config(_DOWNLOAD_THRESHOLD_KEY, configured_threshold)
            pool = op.actor_pool
            util = pool.get_pool_util()
            # Ray counts restarting actors with tasks as active. With one task per download
            # actor, a schedulable slot means a live actor is idle.
            if util > download_threshold or not pool.can_schedule_task():
                continue
            if pool.num_pending_actors() > 0:
                can_release = pool.current_size() > pool.min_size()
            else:
                can_release = util > configured_threshold and pool.num_alive_actors() > pool.min_size()
            if can_release:
                # Ray removes pending actors first and respects the cooldown after scale-up.
                pool.scale(ActorPoolScalingRequest.downscale(delta=-1, reason="download pool has idle capacity"))
