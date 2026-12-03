# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Size actor pools and scope their autoscaling to one plan's context.

Recipes pass these values to their own Ray Data calls. ``actor_pool_ceiling`` turns a
``Concurrency`` setting into a pool's maximum size. Ray applies one autoscaling
configuration to a whole plan, so a plan uses at most one of the two context helpers.

``configure_model_actor_autoscaling`` lets model pools claim GPUs as they appear and
keeps loaded actors while their pool has work in flight.

``configure_download_actor_autoscaling`` bounds download scale-up and releases
surplus pending actors. Ray 2.60's backlog-aware autoscaler can request several actors
before any obtains a curator_io slot. Keep media-plan growth at one actor per decision
so an IO-limited pool does not turn queued tasks into queued actor requests. Ray's
default autoscaler also refuses utilization-based scale-down while an actor is pending,
even when idle actors hold every curator_io slot. An execution callback removes a
pending actor only when ready actors already have spare capacity. Ray retains control
of cooldowns, idle-actor retirement, and scale-up. This workaround depends on the
pinned Ray executor and actor-pool interfaces.
"""

import math

from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import ActorPoolScalingRequest
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.execution.operators.actor_pool_map_operator import ActorPoolMapOperator
from ray.data._internal.execution.streaming_executor import StreamingExecutor
from ray.data.context import DataContext

from cosmos_curator.core.utils import environment
from cosmos_curator.next.core.config import Concurrency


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


_MODEL_DOWNSCALING_THRESHOLD = 0.0


def configure_model_actor_autoscaling(context: DataContext) -> None:
    """Grow model pools as GPUs appear and keep loaded actors while their pool has work in flight.

    Apply it to the context of a plan whose actor pools load models. The settings
    reach every actor pool in the plan, including CPU stages. Above a pool's minimum
    size, Ray removes an idle actor whenever utilization falls to the downscaling
    threshold, 0.5 by default. A model actor removed in a lull, such as one added for
    a worker that joined after startup, reloads its model when work returns. A
    threshold of 0.0 keeps every actor while any task is in flight. A pool with
    nothing in flight still sheds idle actors toward its minimum, one per scheduling
    step, so a full stall upstream can drop replicas added after startup. The 1.0
    upscaling threshold and uncapped step let a pool claim GPUs as soon as it has
    queued work.

    Raises:
        ValueError: If the plan already holds a download pool, whose settings need
            Ray's downscaling threshold to release idle I/O slots.

    """
    if ReleasePendingDownloadActors in context.custom_execution_callback_classes:
        msg = "A plan with a download pool keeps its download autoscaling; do not configure it for model pools"
        raise ValueError(msg)
    config = context.autoscaling_config
    config.actor_pool_util_upscaling_threshold = 1.0
    config.actor_pool_max_upscaling_delta = None
    config.actor_pool_util_downscaling_threshold = _MODEL_DOWNSCALING_THRESHOLD


def configure_download_actor_autoscaling(context: DataContext) -> None:
    """Scope reachable scale-up and pending-actor cleanup to a media plan's context.

    Raises:
        ValueError: If the plan already has the model-pool settings, whose
            downscaling threshold would stop idle download actors releasing I/O slots.

    """
    if context.autoscaling_config.actor_pool_util_downscaling_threshold == _MODEL_DOWNSCALING_THRESHOLD:
        msg = "A plan with model-pool autoscaling cannot also hold a download pool; Ray applies one setting per plan"
        raise ValueError(msg)
    context.autoscaling_config.actor_pool_util_upscaling_threshold = 1.0
    context.autoscaling_config.actor_pool_max_upscaling_delta = 1
    if ReleasePendingDownloadActors not in context.custom_execution_callback_classes:
        context.custom_execution_callback_classes.append(ReleasePendingDownloadActors)


class ReleasePendingDownloadActors(ExecutionCallback):
    """Unblock normal scale-down for idle pools that reserve curator_io slots."""

    def on_execution_step(self, executor: StreamingExecutor) -> None:
        """Cancel at most one surplus pending actor per pool, respecting Ray's cooldown."""
        for op in executor._topology or ():  # noqa: SLF001 -- pinned Ray execution callback interface
            if not isinstance(op, ActorPoolMapOperator):
                continue
            resources = op._ray_remote_args.get("resources", {})  # noqa: SLF001 -- identify IO pools in pinned Ray
            if resources.get(environment.CURATOR_IO_RESOURCE_NAME, 0) <= 0 or op.metrics.num_inputs_received == 0:
                continue
            threshold = op.data_context.autoscaling_config.actor_pool_util_downscaling_threshold
            for pool in op.get_autoscaling_actor_pools():
                if (
                    pool.num_pending_actors() > 0
                    and pool.num_alive_actors() > pool.num_active_actors()
                    and pool.current_size() > pool.min_size()
                    and pool.get_pool_util() <= threshold
                ):
                    # Ray removes pending actors first; force=False retains the
                    # cooldown after scale-up and leaves active tasks untouched.
                    pool.scale(
                        ActorPoolScalingRequest.downscale(
                            delta=-1, reason="idle download actors have spare capacity while an actor is pending"
                        )
                    )
