# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Schedule the shared transform's vLLM engine actor on a local cluster with logical GPUs.

The engine stage comes from Ray's own processor builder, so its actor pool,
GPU request, placement-group callback and runtime environment are the ones a
run gets; only the engine UDF is replaced, so neither vLLM, a model nor a GPU
device is needed. The replacement starts a process the way vLLM starts its
engine core, to show that process can read the replica's placement group.
"""

import multiprocessing
import os
from pathlib import Path
from typing import Any

import pytest
import ray
from ray.data import llm
from ray.util.placement_group import PlacementGroup, get_current_placement_group, placement_group_table

from cosmos_curator.next.core.ray_runtime import configure_ray_data_stability
from cosmos_curator.next.inference.vllm import VllmProcessorConfig, build_vllm_transform
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver, start_local_cluster

pytestmark = pytest.mark.integration

_ROWS = 4
# The CPU stages load a tokenizer from the model directory when their actors
# start; only the engine stage's placement is under test.
_CPU_STAGES = ("prepare_multimodal_stage", "chat_template_stage", "tokenize_stage", "detokenize_stage")


def _bundle_count_seen_by_a_new_driver(group: PlacementGroup) -> int:
    """Join Ray without an address, as vLLM's engine core does, and count the group's bundles."""
    ray.init()
    return len(placement_group_table(group)["bundles"])


class _EchoEngine:
    """Stand in for the engine UDF, returning every batch with what its engine core would see."""

    def __init__(self, **_kwargs: object) -> None:
        """Record how many bundles of the actor's placement group a process started from the actor reads."""
        self._bundles_seen: int | None = None
        group = get_current_placement_group()
        if group is None:
            return
        # vLLM starts its engine core with spawn inside the actor; the core
        # inherits the actor's environment and then reads this group.
        with multiprocessing.get_context("spawn").Pool(1) as pool:
            self._bundles_seen = pool.apply(_bundle_count_seen_by_a_new_driver, (group,))

    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Return the batch with the recorded bundle count on every row."""
        return {**batch, "bundles_seen": [self._bundles_seen] * len(batch["id"])}


def assert_engine_actors_schedule(model_dir: str) -> None:
    """Build each replica width through ``build_vllm_transform`` and Ray's builder, then run its engine stage."""
    build_processor = llm.build_processor

    def engine_stage_only(processor_config: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- mirrors the public Ray factory
        return build_processor(processor_config.model_copy(update=dict.fromkeys(_CPU_STAGES, False)), **kwargs)

    # Inherited by every process the cluster starts, it would let the engine
    # core's stand-in join this cluster whether or not the stage passes one.
    os.environ.pop("RAY_ADDRESS", None)
    try:
        start_local_cluster(4, io_slots=0, num_gpus=2)
        # As the vLLM recipes call it: a constructed high-memory detector would create a
        # second placement group for the two-GPU engine stage, which can take both GPUs.
        configure_ray_data_stability(disable_high_memory_detector=True)
        # Only the Ray executor, the default above one GPU, runs the actor in a
        # group; a one-GPU replica shows the harness itself schedules an actor.
        for tensor_parallel_size, expected_bundles_seen in ((1, None), (2, 2)):
            with pytest.MonkeyPatch.context() as monkeypatch:
                monkeypatch.setattr(llm, "build_processor", engine_stage_only)
                processor = build_vllm_transform(
                    VllmProcessorConfig(
                        model=model_dir,
                        tensor_parallel_size=tensor_parallel_size,
                        batch_size=2,
                        prepare_multimodal=False,
                    ),
                    preprocess=lambda row: row,
                    postprocess=lambda row: row,
                )
            stage = processor.get_stage_by_name("vLLMEngineStage")
            kwargs = stage.get_dataset_map_batches_kwargs(batch_size=2, data_column=processor.DATA_COLUMN)
            rows = ray.data.range(_ROWS).map_batches_internal(_EchoEngine, **kwargs).take_all()
            bundles_seen = [row["bundles_seen"] for row in rows]
            # The fresh driver runs without pytest's assertion rewriting, so the
            # message is the only place a failure shows what count the core saw.
            assert bundles_seen == [expected_bundles_seen] * _ROWS, (tensor_parallel_size, bundles_seen)
    finally:
        ray.shutdown()


def test_engine_actors_schedule_and_their_engine_cores_reach_the_replicas_group(tmp_path: Path) -> None:
    """Start the engine actor of a one- and a two-GPU replica once map actors get default logical memory.

    Above one GPU the actor runs inside the replica's placement group, where Ray
    Core refuses a request that fits no bundle, and the engine core it starts
    must join the same cluster to read that group.
    """
    run_in_fresh_driver(f"{__name__}:assert_engine_actors_schedule", str(tmp_path), timeout=240)
