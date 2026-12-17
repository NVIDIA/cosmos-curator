# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Size actor pools, budget GPUs across stages, and scope autoscaling to one plan's context.

Recipes pass these values to their own Ray Data calls. ``actor_pool_ceiling`` turns a
``Concurrency`` setting and optional GPU budget into a pool's maximum size.
``allocate_gpu_budgets`` divides a plan's GPU capacity among stages and checks
whether their actors can fit together. Ray chooses the actual placement.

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
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction

import attrs
from ray.data._internal.actor_autoscaler.autoscaling_actor_pool import ActorPoolScalingRequest
from ray.data._internal.execution.execution_callback import ExecutionCallback
from ray.data._internal.execution.operators.actor_pool_map_operator import ActorPoolMapOperator
from ray.data._internal.execution.streaming_executor import StreamingExecutor
from ray.data.context import DataContext

from cosmos_curator.core.utils import environment
from cosmos_curator.next.core.config import Concurrency

_DOWNLOAD_THRESHOLD_KEY = "cosmos_curator.download_downscaling_threshold"
_MIN_GPUS_PER_ACTOR = 0.0001  # Smallest nonzero resource request Ray accepts.
_ONE = Fraction(1)


def _require_finite_number(name: str, value: object, *, allow_zero: bool = False) -> float:
    """Reject non-numeric, boolean, non-finite, or out-of-range values."""
    expected = "non-negative finite number" if allow_zero else "positive finite number"
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        msg = f"{name} must be a {expected}, got {value!r}"
        raise TypeError(msg)
    numeric = float(value)
    if not math.isfinite(numeric) or (numeric < 0 if allow_zero else numeric <= 0):
        msg = f"{name} must be a {expected}, got {value!r}"
        raise ValueError(msg)
    return numeric


def _require_strict_positive_int(name: str, value: object) -> int:
    """Reject non-integer, boolean, or non-positive values."""
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"{name} must be a positive integer, got {value!r}"
        raise TypeError(msg)
    if value < 1:
        msg = f"{name} must be positive, got {value}"
        raise ValueError(msg)
    return value


def _validate_gpus_per_actor(value: float) -> float:
    """Check the actor's GPU request before sizing or packing a pool."""
    gpus = _require_finite_number("gpus_per_actor", value)
    if gpus < _MIN_GPUS_PER_ACTOR:
        msg = f"gpus_per_actor must be at least {_MIN_GPUS_PER_ACTOR:g}, got {value!r}"
        raise ValueError(msg)
    if gpus > 1.0 and not gpus.is_integer():
        msg = f"gpus_per_actor above 1.0 must be a whole number of GPUs, got {value!r}"
        raise ValueError(msg)
    return gpus


def _gpu_fraction(value: float) -> Fraction:
    """Represent a configured GPU count as an exact base-10 rational to avoid binary float drift."""
    return Fraction(str(value))


def _float_at_least(exact: Fraction) -> float:
    """Convert an exact GPU allocation to float without rounding down below the allocated actor count."""
    value = float(exact)
    return math.nextafter(value, math.inf) if _gpu_fraction(value) < exact else value


def _gpu_actor_cap(max_gpus: float, gpus_per_actor: float) -> int:
    """Return how many whole actors of ``gpus_per_actor`` fit within ``max_gpus``."""
    actors = int(_gpu_fraction(max_gpus) // _gpu_fraction(gpus_per_actor))
    if actors < 1:
        msg = f"max_gpus ({max_gpus:g}) is smaller than gpus_per_actor ({gpus_per_actor:g})"
        raise ValueError(msg)
    return actors


def actor_pool_ceiling(
    concurrency: Concurrency,
    *,
    rows: int | None,
    batch_size: int,
    gpus_per_actor: float | None = None,
    max_gpus: float | None = None,
) -> int:
    """Return an actor pool's maximum size from work count, configured cap, and optional GPU budget.

    ``auto`` lets the pool grow with the resources that workers bring, including
    workers that join late, up to the tightest finite bound among batches of
    ``rows``, an explicit ``concurrency`` count, and ``max_gpus // gpus_per_actor``.
    Pass ``rows=None`` when an upstream 1-to-N fan-out makes the row count unknown
    at plan-build time; in that case at least one of an integer ``concurrency`` or
    ``max_gpus`` must bound the pool.

    Args:
        concurrency: The recipe's setting, a positive actor count or ``auto``.
        rows: Rows the plan will send to the pool, such as
            ``enrichment.ProcessingScope.selected_rows`` or
            ``append.ProcessingScope.selected_items``, or ``None`` when unknown.
        batch_size: Rows per call of the pool's function.
        gpus_per_actor: GPU share in ``[0.0001, 1]`` or a whole GPU count per actor.
            Required when ``max_gpus`` is set.
        max_gpus: Optional maximum GPUs this pool may claim across all replicas.

    Returns:
        A positive maximum pool size. Never zero: a pool of zero actors stalls the
        plan instead of waiting for capacity.

    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        msg = f"batch_size must be positive, got {batch_size}"
        raise ValueError(msg)

    bounds: list[int] = []
    if rows is not None:
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
            msg = f"rows must not be negative, got {rows}"
            raise ValueError(msg)
        bounds.append(max(1, math.ceil(rows / batch_size)))
    if concurrency != "auto":
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
            msg = f"concurrency must be a positive actor count or auto, got {concurrency!r}"
            raise ValueError(msg)
        bounds.append(concurrency)
    if gpus_per_actor is not None:
        gpus_per_actor = _validate_gpus_per_actor(gpus_per_actor)
    if max_gpus is not None:
        max_gpus = _require_finite_number("max_gpus", max_gpus)
        if gpus_per_actor is None:
            msg = "max_gpus requires gpus_per_actor"
            raise ValueError(msg)
        bounds.append(_gpu_actor_cap(max_gpus, gpus_per_actor))

    if not bounds:
        msg = "rows=None requires an integer concurrency or max_gpus bound"
        raise ValueError(msg)
    return min(bounds)


@attrs.frozen
class GpuStageRequest:
    """Resource shape and optional GPU budget for one GPU actor-pool stage in a shared plan.

    Attributes:
        name: Unique stage identifier returned as the key from ``allocate_gpu_budgets``.
        gpus_per_actor: GPU share in ``[0.0001, 1]`` or a whole GPU count per actor.
        max_gpus: Explicit GPU cap for this stage, or ``None`` to take a weighted share
            of remaining cluster GPUs.
        min_actors: Minimum actor count for GPU allocation. Recipes set the Ray
            pool's minimum size separately.
        weight: Relative share weight when multiple stages have ``max_gpus=None``.

    """

    name: str
    gpus_per_actor: float
    max_gpus: float | None = None
    min_actors: int = 1
    weight: float = 1.0

    def __attrs_post_init__(self) -> None:
        """Validate Ray GPU shape rules and budget consistency."""
        if not isinstance(self.name, str) or not self.name.strip():
            msg = f"stage name must be a nonblank string, got {self.name!r}"
            raise ValueError(msg)
        gpus = _validate_gpus_per_actor(self.gpus_per_actor)
        min_actors = _require_strict_positive_int("min_actors", self.min_actors)
        _require_finite_number("weight", self.weight)
        if self.max_gpus is not None:
            max_gpus = _require_finite_number("max_gpus", self.max_gpus)
            if _gpu_fraction(max_gpus) < min_actors * _gpu_fraction(gpus):
                msg = (
                    f"stage {self.name!r} max_gpus ({max_gpus:g}) cannot satisfy "
                    f"min_actors ({min_actors}) * gpus_per_actor ({gpus:g})"
                )
                raise ValueError(msg)


@attrs.frozen
class GpuStageBudget:
    """Startup GPU allocation and maximum GPU cap assigned to one GPU stage.

    Attributes:
        name: Stage identifier from the matching ``GpuStageRequest``.
        gpus_per_actor: GPUs reserved per actor.
        available_gpus: GPUs available for this stage's startup floor (such as
            ``replica_range(..., available_gpus=budget.available_gpus)``).
        max_gpus: Effective GPU ceiling for ``actor_pool_ceiling`` / ``replica_range``,
            or ``None`` when uncapped under ``total_gpus == 0`` or
            ``allow_oversubscribed_max=True``.

    """

    name: str
    gpus_per_actor: float
    available_gpus: float
    max_gpus: float | None


def _fits_in_gpus(counts: dict[GpuStageRequest, int], total_gpus: Fraction) -> bool:
    """Pack actors onto idle GPUs and at most one partially free GPU with Best-Fit Decreasing.

    The greedy check is exact for single or divisible fractional sizes and can
    reject tight mixes of other sizes.
    """
    demands: Counter[Fraction] = Counter()
    for stage, count in counts.items():
        if stage.gpus_per_actor >= 1:
            # Each whole GPU fills one bin before any fractional shares are placed.
            demands[_ONE] += count * int(stage.gpus_per_actor)
        else:
            demands[_gpu_fraction(stage.gpus_per_actor)] += count

    full_bins, partial_bin = divmod(total_gpus, _ONE)
    bins = Counter({_ONE: full_bins})
    if partial_bin:
        bins[partial_bin] += 1
    for size, count in sorted(demands.items(), reverse=True):
        remaining = count
        for capacity in sorted(bins):
            if capacity < size or not bins[capacity]:
                continue
            # With equal capacities, best fit fills one bin before starting the next.
            per_bin, remainder = divmod(capacity, size)
            take = min(remaining, bins[capacity] * per_bin)
            filled, extra = divmod(take, per_bin)
            if filled:
                bins[capacity] -= filled
                bins[remainder] += filled
            if extra:
                bins[capacity] -= 1
                bins[capacity - extra * size] += 1
            remaining -= take
            if not remaining:
                break
        else:
            return False
    return True


def _distribute_weighted(
    candidates: Sequence[tuple[GpuStageRequest, int | None, Fraction]],
    counts: dict[GpuStageRequest, int],
    total_gpus: Fraction,
) -> None:
    """Greedily add one actor at a time to the eligible stage furthest below its weighted share."""
    active = {stage: (cap, _gpu_fraction(stage.gpus_per_actor) / weight) for stage, cap, weight in candidates}

    def next_score(stage: GpuStageRequest) -> Fraction:
        _, cost_per_actor = active[stage]
        return (counts[stage] + 1) * cost_per_actor

    while active:
        stage = min(active, key=next_score)
        cap, _ = active[stage]
        next_count = counts[stage] + 1
        if (cap is not None and next_count > cap) or not _fits_in_gpus(counts | {stage: next_count}, total_gpus):
            # Counts only grow, so a blocked stage cannot become eligible later.
            del active[stage]
        else:
            counts[stage] = next_count


def _validate_unique_stage_names(stages: Sequence[GpuStageRequest]) -> None:
    """Reject duplicate stage names before building the budget mapping."""
    seen: set[str] = set()
    for stage in stages:
        if stage.name in seen:
            msg = f"duplicate GPU stage name: {stage.name!r}"
            raise ValueError(msg)
        seen.add(stage.name)


def allocate_gpu_budgets(
    stages: Sequence[GpuStageRequest],
    *,
    total_gpus: float,
    allow_oversubscribed_max: bool = False,
) -> dict[str, GpuStageBudget]:
    """Validate and allocate startup and maximum GPU budgets across multiple GPU stages.

    The packing check assumes whole idle GPUs and at most one partially free GPU.
    A cluster-wide sum of free fractions can overstate this capacity. Even on idle
    devices, Ray's placement order can fragment the available space.

    After all stages receive their minimums, explicit ``max_gpus`` budgets take
    priority. Uncapped stages share the rest by weight in whole-actor increments.
    By default, a positive budget that cannot fit the minimums or explicit caps
    raises ``ValueError``.

    For managed Ray, set ``allow_oversubscribed_max=True`` to preserve target caps
    while workers join. If the minimums fit, scale explicit startup allocations
    proportionally before sharing leftover capacity. If even the minimums exceed
    current capacity, treat startup as if no GPUs had registered yet. In this mode
    uncapped stages receive ``max_gpus=None``, so ``weight`` shapes only startup
    ``available_gpus`` (not relative growth on late-joining workers), and any
    downstream ``rows=None`` stage with ``concurrency="auto"`` still needs an
    explicit ``max_gpus`` or integer ``concurrency`` before calling
    ``actor_pool_ceiling`` or ``replica_range``.

    At zero GPUs, both modes return ``available_gpus=0.0`` and each stage's
    configured cap. Pools can still request their minimum actors and wait for workers.

    Args:
        stages: GPU actor-pool stages sharing one Ray Data plan.
        total_gpus: Number of idle GPUs plus any available fraction on one device.
        allow_oversubscribed_max: Allow minimums and target caps to rely on workers
            that have yet to register.

    Returns:
        Mapping from stage name to ``GpuStageBudget``.

    """
    total = _require_finite_number("total_gpus", total_gpus, allow_zero=True)
    _validate_unique_stage_names(stages)
    if not stages:
        return {}
    total_frac = _gpu_fraction(total)
    counts = {stage: stage.min_actors for stage in stages}
    if not _fits_in_gpus(counts, total_frac):
        if total > 0 and not allow_oversubscribed_max:
            required = ", ".join(f"{s.name}={s.min_actors}x{s.gpus_per_actor:g}" for s in stages)
            msg = f"Minimum GPU requirements ({required}) cannot fit in {total:g} available GPU(s)"
            raise ValueError(msg)
        return {
            stage.name: GpuStageBudget(
                stage.name,
                float(stage.gpus_per_actor),
                available_gpus=0.0,
                max_gpus=None if stage.max_gpus is None else float(stage.max_gpus),
            )
            for stage in stages
        }

    explicit_caps = {
        stage: _gpu_actor_cap(stage.max_gpus, stage.gpus_per_actor) for stage in stages if stage.max_gpus is not None
    }
    target_explicit = counts | explicit_caps
    if target_explicit == counts or _fits_in_gpus(target_explicit, total_frac):
        counts = target_explicit
    elif not allow_oversubscribed_max:
        configured = ", ".join(
            f"{s.name}={s.max_gpus:g}" if s.max_gpus is not None else f"{s.name}>={s.min_actors * s.gpus_per_actor:g}"
            for s in stages
        )
        msg = f"Explicit GPU stage budgets ({configured}) cannot fit in {total:g} available GPU(s)"
        raise ValueError(msg)
    else:
        explicit_candidates = [
            (stage, explicit_caps[stage], _gpu_fraction(stage.max_gpus))
            for stage in stages
            if stage.max_gpus is not None
        ]
        _distribute_weighted(explicit_candidates, counts, total_frac)

    auto_candidates = [(stage, None, _gpu_fraction(stage.weight)) for stage in stages if stage.max_gpus is None]
    _distribute_weighted(auto_candidates, counts, total_frac)

    budgets = {}
    for stage, count in counts.items():
        available_gpus = _float_at_least(count * _gpu_fraction(stage.gpus_per_actor))
        max_gpus = None if allow_oversubscribed_max else available_gpus
        if stage.max_gpus is not None:
            max_gpus = float(stage.max_gpus)
        budgets[stage.name] = GpuStageBudget(
            name=stage.name,
            gpus_per_actor=float(stage.gpus_per_actor),
            available_gpus=available_gpus,
            max_gpus=max_gpus,
        )
    return budgets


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
