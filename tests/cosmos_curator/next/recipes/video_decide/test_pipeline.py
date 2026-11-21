# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decision plan wiring inside the shared checkpoint scope, without starting Ray or loading a model."""

from pathlib import Path
from unittest.mock import Mock, call

import pytest
from ray.data import ActorPoolStrategy
from ray.data.context import DataContext

from cosmos_curator.next.enrichment.attempts import reconcile_and_select_attempt
from cosmos_curator.next.enrichment.execution import checkpointed_processing
from cosmos_curator.next.enrichment.inputs import EnrichmentInput
from cosmos_curator.next.inference.decisions import DecisionReader
from cosmos_curator.next.recipes.video_decide import pipeline
from cosmos_curator.next.recipes.video_decide.config import ResolvedVideoDecideConfig
from cosmos_curator.next.recipes.video_decide.contracts import DecisionContract, terminal_batch


@pytest.mark.usefixtures("no_ray_stats")
def test_engine_pool_follows_the_selection_and_keeps_loaded_replicas(
    config: ResolvedVideoDecideConfig,
    enrichment_input: EnrichmentInput,
    contract: DecisionContract,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pool grows to one replica per batch of selected clips, starts on free GPUs, and keeps loaded replicas."""
    context = DataContext.get_current()
    monkeypatch.setattr(context, "checkpoint_config", None)
    plan = Mock()
    for method in ("map_batches", "repartition"):
        getattr(plan, method).return_value = plan

    def read(_datasource: object, **_kwargs: object) -> Mock:
        plan.context = context.copy()
        return plan

    monkeypatch.setattr(pipeline.ray.data, "read_datasource", read)
    monkeypatch.setattr(pipeline.ray, "available_resources", lambda: {"GPU": 1.0})
    monkeypatch.setattr(pipeline, "validate_model_directory", Mock(return_value=Path("/unused-model")))
    with checkpointed_processing(reconcile_and_select_attempt(enrichment_input)) as scope:
        pipeline.decide_clips(scope, config, contract)
        selected_rows = scope.selected_rows

    # The checkpoint writer adds its own regrouping and staging step after the recipe's.
    decision_blocks, _checkpoint_groups = plan.repartition.call_args_list
    assert decision_blocks == call(target_num_rows_per_block=config.execution.inference_batch_size, strict=True)
    (decide_args, decide), (terminal_args, _terminal), _stage = plan.map_batches.call_args_list
    assert decide_args == (DecisionReader,)
    assert terminal_args == (terminal_batch,)
    compute = decide["compute"]
    assert isinstance(compute, ActorPoolStrategy)
    # Four selected clips in batches of two allow two replicas; the one free GPU starts one.
    assert (selected_rows, config.execution.inference_batch_size) == (4, 2)
    assert (compute.min_size, compute.max_size) == (1, 2)
    assert decide["num_gpus"] == 1
    assert "max_restarts" not in decide  # Ray Data's unlimited defaults are the restart policy.
    assert "max_task_retries" not in decide
    # The plan's context keeps loaded replicas while work is in flight and claims GPUs as they appear.
    assert plan.context.autoscaling_config.actor_pool_util_downscaling_threshold == 0.0
    assert plan.context.autoscaling_config.actor_pool_util_upscaling_threshold == 1.0
