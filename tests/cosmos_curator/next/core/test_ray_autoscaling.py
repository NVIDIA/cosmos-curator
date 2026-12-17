# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actor-pool sizing, multi-stage GPU budgeting, and plan-scoped autoscaling."""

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
    GpuStageBudget,
    GpuStageRequest,
    ReleasePendingDownloadActors,
    actor_pool_ceiling,
    allocate_gpu_budgets,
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
    ("concurrency", "rows", "batch_size", "gpus_per_actor", "max_gpus", "expected"),
    [
        ("auto", 1000, 32, 1.0, 4.0, 4),  # GPU budget caps auto concurrency.
        ("auto", 64, 32, 1.0, 4.0, 2),  # Work still caps below the GPU budget.
        ("auto", 0, 32, 1.0, 4.0, 1),  # Zero rows still yields a non-zero pool.
        (3, 1000, 32, 1.0, 4.0, 3),  # Concurrency cap tighter than GPU budget.
        (6, 1000, 32, 1.0, 4.0, 4),  # GPU budget tighter than concurrency cap.
        ("auto", None, 32, 1.0, 6.0, 6),  # Unknown fan-out bounded by max_gpus.
        (5, None, 32, None, None, 5),  # Unknown fan-out bounded by integer concurrency.
        (5, None, 32, 1.0, 3.0, 3),  # Unknown fan-out takes tighter of concurrency and max_gpus.
        ("auto", None, 1, 0.25, 1.0, 4),  # Fractional GPU actors pack cleanly.
        ("auto", None, 1, 0.1, 0.3, 3),  # Base-10 GPU math avoids binary float drift (0.3 // 0.1 == 3).
        ("auto", None, 32, 2.0, 5.0, 2),  # Partial multi-GPU replica does not count.
    ],
)
def test_actor_pool_ceiling_respects_gpu_budget_and_unknown_rows(
    concurrency: int | str,
    rows: int | None,
    batch_size: int,
    gpus_per_actor: float | None,
    max_gpus: float | None,
    expected: int,
) -> None:
    """GPU budgets and unknown 1-to-N fan-out counts take the tightest finite bound."""
    assert (
        actor_pool_ceiling(
            concurrency,  # type: ignore[arg-type]
            rows=rows,
            batch_size=batch_size,
            gpus_per_actor=gpus_per_actor,
            max_gpus=max_gpus,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("concurrency", "rows", "batch_size", "gpus_per_actor", "max_gpus", "error", "message"),
    [
        (0, 10, 2, None, None, ValueError, "concurrency must be a positive actor count or auto"),
        (True, 10, 2, None, None, ValueError, "concurrency must be a positive actor count or auto"),
        ("eager", 10, 2, None, None, ValueError, "concurrency must be a positive actor count or auto"),
        ("auto", -1, 2, None, None, ValueError, "rows must not be negative"),
        ("auto", True, 2, None, None, ValueError, "rows must not be negative"),
        ("auto", 10, 0, None, None, ValueError, "batch_size must be positive"),
        (5, None, 0, None, None, ValueError, "batch_size must be positive"),
        ("auto", 10, True, None, None, ValueError, "batch_size must be positive"),
        ("auto", None, 32, None, None, ValueError, "rows=None requires an integer concurrency or max_gpus bound"),
        ("auto", 10, 2, None, 2.0, ValueError, "max_gpus requires gpus_per_actor"),
        ("auto", 10, 2, 2.0, 1.0, ValueError, "max_gpus .* is smaller than gpus_per_actor"),
        ("auto", 10, 2, 0.0, 1.0, ValueError, "gpus_per_actor must be a positive finite number"),
        ("auto", 10, 2, 1e-8, 1.0, ValueError, r"gpus_per_actor must be at least 0\.0001"),
        ("auto", 10, 2, 1.5, 3.0, ValueError, "whole number of GPUs"),
        ("auto", 10, 2, 1.5, None, ValueError, "whole number of GPUs"),
        ("auto", 10, 2, 1.0, float("inf"), ValueError, "max_gpus must be a positive finite number"),
        ("auto", 10, 2, True, 1.0, TypeError, "gpus_per_actor must be a positive finite number"),
    ],
)
def test_actor_pool_ceiling_rejects_invalid_inputs(
    concurrency: object,
    rows: object,
    batch_size: object,
    gpus_per_actor: object,
    max_gpus: object,
    error: type[Exception],
    message: str,
) -> None:
    """Direct callers get a clear error instead of a pool Ray cannot use or an impossible GPU budget."""
    with pytest.raises(error, match=message):
        actor_pool_ceiling(
            concurrency,  # type: ignore[arg-type]
            rows=rows,  # type: ignore[arg-type]
            batch_size=batch_size,  # type: ignore[arg-type]
            gpus_per_actor=gpus_per_actor,  # type: ignore[arg-type]
            max_gpus=max_gpus,  # type: ignore[arg-type]
        )


def test_allocate_gpu_budgets_handles_empty_and_zero_gpu_startup() -> None:
    """Empty stage lists succeed, and 0 live GPUs (managed Ray startup) preserve explicit caps."""
    assert allocate_gpu_budgets([], total_gpus=8.0) == {}

    stages = [
        GpuStageRequest("transnetv2", gpus_per_actor=0.25, max_gpus=0.5),
        GpuStageRequest("embed", gpus_per_actor=1.0, max_gpus=1.0),
        GpuStageRequest("caption", gpus_per_actor=1.0, max_gpus=None),
    ]
    assert allocate_gpu_budgets(stages, total_gpus=0.0) == {
        "transnetv2": GpuStageBudget("transnetv2", gpus_per_actor=0.25, available_gpus=0.0, max_gpus=0.5),
        "embed": GpuStageBudget("embed", gpus_per_actor=1.0, available_gpus=0.0, max_gpus=1.0),
        "caption": GpuStageBudget("caption", gpus_per_actor=1.0, available_gpus=0.0, max_gpus=None),
    }


def test_managed_gpu_budgets_wait_for_enough_workers_to_fit_all_minimums() -> None:
    """The driver can build the same plan before, during, or after worker registration."""
    stages = [GpuStageRequest("embed", 1.0), GpuStageRequest("caption", 1.0, max_gpus=4.0)]
    for total in (0.0, 1.0):
        assert allocate_gpu_budgets(stages, total_gpus=total, allow_oversubscribed_max=True) == {
            "embed": GpuStageBudget("embed", 1.0, available_gpus=0.0, max_gpus=None),
            "caption": GpuStageBudget("caption", 1.0, available_gpus=0.0, max_gpus=4.0),
        }
    assert allocate_gpu_budgets(stages, total_gpus=2.0, allow_oversubscribed_max=True) == {
        "embed": GpuStageBudget("embed", 1.0, available_gpus=1.0, max_gpus=None),
        "caption": GpuStageBudget("caption", 1.0, available_gpus=1.0, max_gpus=4.0),
    }
    with pytest.raises(ValueError, match="Minimum GPU requirements"):
        allocate_gpu_budgets(stages, total_gpus=1.0)


def test_allocate_gpu_budgets_packs_fractional_and_whole_gpu_stages() -> None:
    """Fractional stages share physical GPUs; whole-GPU vLLM receives only remaining whole GPUs."""
    # Single 0.25-GPU stage occupies 1 physical GPU partially -> 8 - 1 - 1 = 6 whole GPUs left for vLLM.
    budgets = allocate_gpu_budgets(
        [
            GpuStageRequest("transnetv2", gpus_per_actor=0.25, max_gpus=0.25),
            GpuStageRequest("embed", gpus_per_actor=1.0, max_gpus=1.0),
            GpuStageRequest("caption", gpus_per_actor=1.0),
        ],
        total_gpus=8.0,
    )
    assert budgets == {
        "transnetv2": GpuStageBudget("transnetv2", gpus_per_actor=0.25, available_gpus=0.25, max_gpus=0.25),
        "embed": GpuStageBudget("embed", gpus_per_actor=1.0, available_gpus=1.0, max_gpus=1.0),
        "caption": GpuStageBudget("caption", gpus_per_actor=1.0, available_gpus=6.0, max_gpus=6.0),
    }

    # Three fractional stages summing to 1.0 pack onto 1 physical GPU -> 7 whole GPUs left for vLLM.
    packed = allocate_gpu_budgets(
        [
            GpuStageRequest("transnetv2", gpus_per_actor=0.25, max_gpus=0.25),
            GpuStageRequest("filter", gpus_per_actor=0.25, max_gpus=0.25),
            GpuStageRequest("embed", gpus_per_actor=0.5, max_gpus=0.5),
            GpuStageRequest("caption", gpus_per_actor=1.0),
        ],
        total_gpus=8.0,
    )
    assert packed["caption"] == GpuStageBudget("caption", gpus_per_actor=1.0, available_gpus=7.0, max_gpus=7.0)

    # Multi-GPU vLLM (tp=2) receives whole-replica multiples only (5 remaining whole GPUs -> 4 GPUs / 2 replicas).
    tp2 = allocate_gpu_budgets(
        [
            GpuStageRequest("transnetv2", gpus_per_actor=0.25, max_gpus=0.25),
            GpuStageRequest("embed", gpus_per_actor=1.0, max_gpus=1.0),
            GpuStageRequest("caption", gpus_per_actor=2.0),
        ],
        total_gpus=7.0,
    )
    assert tp2["caption"] == GpuStageBudget("caption", gpus_per_actor=2.0, available_gpus=4.0, max_gpus=4.0)

    # Fractional cluster availability (7.5 GPUs): two 0.25 actors fit in the 0.5 partial GPU, leaving 7 whole GPUs.
    partial = allocate_gpu_budgets(
        [
            GpuStageRequest("transnetv2", gpus_per_actor=0.25, max_gpus=0.5),
            GpuStageRequest("caption", gpus_per_actor=1.0),
        ],
        total_gpus=7.5,
    )
    assert partial["caption"] == GpuStageBudget("caption", gpus_per_actor=1.0, available_gpus=7.0, max_gpus=7.0)


def test_best_fit_fills_one_of_two_equal_remainders_first() -> None:
    """Both 0.2 actors go beside one 0.6, leaving room for all three 0.13 actors on the other GPU."""
    budgets = allocate_gpu_budgets(
        [
            GpuStageRequest("a", gpus_per_actor=0.6, min_actors=2, max_gpus=1.2),
            GpuStageRequest("b", gpus_per_actor=0.2, min_actors=2, max_gpus=0.4),
            GpuStageRequest("c", gpus_per_actor=0.13, min_actors=3, max_gpus=0.39),
        ],
        total_gpus=2.0,
    )
    assert budgets == {
        "a": GpuStageBudget("a", gpus_per_actor=0.6, available_gpus=1.2, max_gpus=1.2),
        "b": GpuStageBudget("b", gpus_per_actor=0.2, available_gpus=0.4, max_gpus=0.4),
        "c": GpuStageBudget("c", gpus_per_actor=0.13, available_gpus=0.39, max_gpus=0.39),
    }


def test_allocate_gpu_budgets_bfd_packs_divisible_mixes_and_stays_conservative() -> None:
    """BFD packs realistic divisible fractional shares cleanly and rejects razor-thin multi-size mixes."""
    divisible = allocate_gpu_budgets(
        [
            GpuStageRequest("a", gpus_per_actor=0.5, min_actors=1, max_gpus=0.5),
            GpuStageRequest("b", gpus_per_actor=0.25, min_actors=1, max_gpus=0.25),
            GpuStageRequest("c", gpus_per_actor=0.125, min_actors=2, max_gpus=0.25),
            GpuStageRequest("caption", gpus_per_actor=1.0),
        ],
        total_gpus=4.0,
    )
    assert divisible["caption"] == GpuStageBudget("caption", gpus_per_actor=1.0, available_gpus=3.0, max_gpus=3.0)

    # Zero-slack mixes that defeat greedy BFD (and are fragile under Ray's online placement) are rejected.
    tight_mix = [
        GpuStageRequest("s1", gpus_per_actor=0.6),
        GpuStageRequest("s2", gpus_per_actor=0.5),
        GpuStageRequest("s3", gpus_per_actor=0.3),
        GpuStageRequest("s4", gpus_per_actor=0.2, min_actors=3),
    ]
    with pytest.raises(ValueError, match="Minimum GPU requirements"):
        allocate_gpu_budgets(tight_mix, total_gpus=2.0)


@pytest.mark.parametrize(
    ("gpus_per_actor", "min_actors", "total_gpus"),
    [
        (0.0001, 1, 0.0001),  # Smallest GPU share Ray accepts.
        (0.3333333333333333, 9, 3.0),
        (1 / 6, 12, 2.0),
        (1 / 7, 14, 2.0),
        (1 / 9, 18, 2.0),
    ],
)
def test_allocate_gpu_budgets_preserves_actor_count_across_float_round_trip(
    gpus_per_actor: float,
    min_actors: int,
    total_gpus: float,
) -> None:
    """Float conversion on returned budgets never rounds down below the allocated actor count."""
    budget = allocate_gpu_budgets(
        [GpuStageRequest("stage", gpus_per_actor=gpus_per_actor, min_actors=min_actors)],
        total_gpus=total_gpus,
    )["stage"]
    assert budget.max_gpus is not None
    assert (
        actor_pool_ceiling(
            "auto",
            rows=None,
            batch_size=1,
            gpus_per_actor=budget.gpus_per_actor,
            max_gpus=budget.max_gpus,
        )
        == min_actors
    )
    assert (
        actor_pool_ceiling(
            "auto",
            rows=None,
            batch_size=1,
            gpus_per_actor=budget.gpus_per_actor,
            max_gpus=budget.available_gpus,
        )
        == min_actors
    )


def test_allocate_gpu_budgets_distributes_remaining_gpus_by_weight() -> None:
    """Unbudgeted stages share GPUs in whole-actor increments by weight without stranding partial GPU slots."""
    weighted = allocate_gpu_budgets(
        [
            GpuStageRequest("transnetv2", gpus_per_actor=0.25, weight=0.5),
            GpuStageRequest("embed", gpus_per_actor=1.0, weight=1.0),
            GpuStageRequest("caption", gpus_per_actor=1.0, weight=6.0),
        ],
        total_gpus=8.0,
    )
    # 6 whole GPUs to caption, 1 whole GPU to embed, and transnetv2 fills its 1 physical GPU (4 x 0.25 = 1.0).
    assert weighted == {
        "transnetv2": GpuStageBudget("transnetv2", gpus_per_actor=0.25, available_gpus=1.0, max_gpus=1.0),
        "embed": GpuStageBudget("embed", gpus_per_actor=1.0, available_gpus=1.0, max_gpus=1.0),
        "caption": GpuStageBudget("caption", gpus_per_actor=1.0, available_gpus=6.0, max_gpus=6.0),
    }

    equal_tp2 = allocate_gpu_budgets(
        [
            GpuStageRequest("embed", gpus_per_actor=1.0, weight=1.0),
            GpuStageRequest("caption", gpus_per_actor=2.0, weight=1.0),
        ],
        total_gpus=8.0,
    )
    assert equal_tp2["embed"].available_gpus == 4.0
    assert equal_tp2["caption"].available_gpus == 4.0


def test_weighted_allocation_skips_unplaceable_actor_and_breaks_ties_in_request_order() -> None:
    """The highest-weight pool cannot use the final GPU, so the first tied pool receives it."""
    budgets = allocate_gpu_budgets(
        [
            GpuStageRequest("caption", 2.0, weight=10.0),
            GpuStageRequest("embed", 1.0),
            GpuStageRequest("filter", 1.0),
        ],
        total_gpus=5.0,
    )
    assert budgets["caption"].available_gpus == 2.0
    assert budgets["embed"].available_gpus == 2.0
    assert budgets["filter"].available_gpus == 1.0


def test_allocate_gpu_budgets_rejects_deadlocking_and_oversubscribed_plans() -> None:
    """Physical bin-packing catches impossible fractional and whole-GPU combinations before Ray starts."""
    # Naive sum is 1.8 <= 2.0, but three 0.6-GPU actors require 3 physical GPUs.
    with pytest.raises(ValueError, match="Minimum GPU requirements"):
        allocate_gpu_budgets(
            [
                GpuStageRequest("s1", gpus_per_actor=0.6),
                GpuStageRequest("s2", gpus_per_actor=0.6),
                GpuStageRequest("s3", gpus_per_actor=0.6),
            ],
            total_gpus=2.0,
        )

    # Explicit budgets exceeding total_gpus fail fast by default.
    with pytest.raises(ValueError, match="Explicit GPU stage budgets"):
        allocate_gpu_budgets(
            [
                GpuStageRequest("embed", gpus_per_actor=1.0, max_gpus=4.0),
                GpuStageRequest("caption", gpus_per_actor=1.0, max_gpus=6.0),
            ],
            total_gpus=8.0,
        )

    # Managed-Ray late-worker sizing scales startup available_gpus to live GPUs while keeping target max_gpus.
    managed = allocate_gpu_budgets(
        [
            GpuStageRequest("transnetv2", gpus_per_actor=0.25, max_gpus=1.0),
            GpuStageRequest("embed", gpus_per_actor=1.0, max_gpus=1.0),
            GpuStageRequest("caption", gpus_per_actor=1.0, max_gpus=6.0),
        ],
        total_gpus=4.0,
        allow_oversubscribed_max=True,
    )
    assert managed == {
        "transnetv2": GpuStageBudget("transnetv2", gpus_per_actor=0.25, available_gpus=1.0, max_gpus=1.0),
        "embed": GpuStageBudget("embed", gpus_per_actor=1.0, available_gpus=1.0, max_gpus=1.0),
        "caption": GpuStageBudget("caption", gpus_per_actor=1.0, available_gpus=2.0, max_gpus=6.0),
    }


def test_allocate_gpu_budgets_oversubscribed_allocates_remaining_startup_to_uncapped() -> None:
    """In oversubscribed mode, leftover startup capacity goes to uncapped stages after explicit stages settle."""
    # On 4 live GPUs, a second 2-GPU caption actor does not fit beside the fractional pool,
    # so caption keeps 2 GPUs at startup (preserving max_gpus=4 for late workers) while
    # the uncapped 0.25-GPU pool claims the remaining 2 GPUs.
    mixed = allocate_gpu_budgets(
        [
            GpuStageRequest("caption", gpus_per_actor=2.0, max_gpus=4.0),
            GpuStageRequest("transnetv2", gpus_per_actor=0.25, max_gpus=None),
        ],
        total_gpus=4.0,
        allow_oversubscribed_max=True,
    )
    assert mixed == {
        "caption": GpuStageBudget("caption", gpus_per_actor=2.0, available_gpus=2.0, max_gpus=4.0),
        "transnetv2": GpuStageBudget("transnetv2", gpus_per_actor=0.25, available_gpus=2.0, max_gpus=None),
    }

    # Multiple uncapped stages share remaining startup GPUs by weight without losing their uncapped ceilings.
    weighted_uncapped = allocate_gpu_budgets(
        [
            GpuStageRequest("caption", gpus_per_actor=4.0, max_gpus=8.0),
            GpuStageRequest("embed", gpus_per_actor=1.0, max_gpus=None, weight=2.0),
            GpuStageRequest("filter", gpus_per_actor=1.0, max_gpus=None, weight=1.0),
        ],
        total_gpus=8.0,
        allow_oversubscribed_max=True,
    )
    assert weighted_uncapped == {
        "caption": GpuStageBudget("caption", gpus_per_actor=4.0, available_gpus=4.0, max_gpus=8.0),
        "embed": GpuStageBudget("embed", gpus_per_actor=1.0, available_gpus=3.0, max_gpus=None),
        "filter": GpuStageBudget("filter", gpus_per_actor=1.0, available_gpus=1.0, max_gpus=None),
    }


def test_gpu_stage_request_and_budget_validation() -> None:
    """Invalid GPU shapes, duplicate stage names, and impossible stage caps raise clear errors."""
    with pytest.raises(ValueError, match="stage name"):
        GpuStageRequest(" ", gpus_per_actor=1.0)
    with pytest.raises(ValueError, match=r"gpus_per_actor must be at least 0\.0001"):
        GpuStageRequest("filter", gpus_per_actor=1e-8)
    with pytest.raises(ValueError, match="whole number of GPUs"):
        GpuStageRequest("vllm", gpus_per_actor=1.5)
    with pytest.raises(ValueError, match="cannot satisfy min_actors"):
        GpuStageRequest("vllm", gpus_per_actor=2.0, min_actors=2, max_gpus=3.0)
    with pytest.raises(TypeError, match="min_actors must be a positive integer"):
        GpuStageRequest("vllm", gpus_per_actor=1.0, min_actors=True)
    with pytest.raises(ValueError, match="weight must be a positive finite number"):
        GpuStageRequest("vllm", gpus_per_actor=1.0, weight=0.0)
    with pytest.raises(ValueError, match="duplicate GPU stage name"):
        allocate_gpu_budgets(
            [GpuStageRequest("dup", gpus_per_actor=1.0), GpuStageRequest("dup", gpus_per_actor=1.0)],
            total_gpus=4.0,
        )
    with pytest.raises(ValueError, match="total_gpus must be a non-negative finite number"):
        allocate_gpu_budgets([GpuStageRequest("embed", gpus_per_actor=1.0)], total_gpus=-1.0)
    with pytest.raises(TypeError, match="total_gpus must be a non-negative finite number"):
        allocate_gpu_budgets([GpuStageRequest("embed", gpus_per_actor=1.0)], total_gpus=True)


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
