# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score ready clips in Ray Data and fill their Lance columns via shared enrichment."""

import json
from functools import partial
from typing import Any, cast

import ray
import ray.data
from loguru import logger

from cosmos_curator.core.utils.pixi_runtime_envs import ray_data_gpu_runtime_env
from cosmos_curator.next.core.ray_autoscaling import actor_pool_ceiling, configure_model_actor_autoscaling
from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_progress,
    configure_ray_data_stability,
    ensure_ray_initialized,
)
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.enrichment.execution import ProcessingScope, run_enrichment
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.plugins import build_filter
from cosmos_curator.next.filters.stage import FrameFilterStage
from cosmos_curator.next.media.spans import seconds_to_nanoseconds
from cosmos_curator.next.recipes.clip_scores.bindings import resolve_bindings, scorer_contract_ids
from cosmos_curator.next.recipes.clip_scores.config import ResolvedClipScoresConfig
from cosmos_curator.next.recipes.clip_scores.contracts import READ_COLUMNS
from cosmos_curator.next.recipes.clip_scores.processing import finish_gpu_batch, prepare_gpu_batch, score_batch


def start_ray(bindings: EnrichmentBindings) -> None:
    """Start the runtime only when shared enrichment has selected work."""
    ensure_ray_initialized(runtime_env_vars=bindings.storage_env_vars())
    configure_ray_data_progress(progress=bindings.execution.progress)
    configure_ray_data_stability()


def score_clips(processing: ProcessingScope, config: ResolvedClipScoresConfig) -> None:
    """Stage terminal score groups after one decode per clip, before publication."""
    # Keep field-set identities in name order; only execution requires CPU-first.
    block = FilterBlockConfig(
        filters=tuple(sorted(config.scorers, key=lambda scorer: scorer.device == "gpu")), evaluate_all=True
    )
    for scorer in block.filters:
        build_filter(scorer).preflight()
    # Ray merges each read task's scanner batches into one block and sizes read tasks from the
    # CPUs present when the plan starts. Fixed blocks keep decode tasks the same size regardless,
    # including the clips a resume leaves after checkpoint filtering.
    rows = processing.read(READ_COLUMNS).repartition(
        target_num_rows_per_block=config.execution.rows_per_media_task, strict=True
    )
    # Ray Data reserves an even slice of half the cluster for every operator, including the
    # checkpoint writer's repartition and write steps, which never use more than a CPU. Decoding
    # needs nearly every CPU, so operators share one pool beyond the resources of a single task.
    rows.context.op_resource_reservation_ratio = 0.0
    result_kwargs = {"contracts": scorer_contract_ids(config), "result_schema": processing.result_schema}
    if block.gpu_filters():
        processing.write(_score_with_gpu(rows, config, block, result_kwargs, processing.selected_rows))
        return
    results = rows.map_batches(
        cast("Any", score_batch),
        batch_format="pyarrow",
        batch_size=config.execution.rows_per_media_task,
        zero_copy_batch=True,
        num_cpus=1,
        fn_kwargs={
            "block": block,
            "execution": config.execution,
            **result_kwargs,
        },
    )
    processing.write(results)


def _score_with_gpu(
    rows: ray.data.Dataset,
    config: ResolvedClipScoresConfig,
    block: FilterBlockConfig,
    result_kwargs: dict[str, Any],
    selected_rows: int,
) -> ray.data.Dataset:
    configure_model_actor_autoscaling(rows.context)
    # Size prepared-frame payload like video-cut's GPU decode reservation: O(1)
    # config cap, not a table scan whose max would reserve every task to one outlier.
    max_duration_ns = seconds_to_nanoseconds(config.execution.decode_memory_max_duration_s)
    gpu_filters = block.gpu_filters()
    frame_bytes = block.max_gpu_prepared_bytes(max_duration_ns)
    # The PyAV worker also needs memory for decode and CPU scoring.
    decode_memory_bytes = 2 * 1024**3
    prepared = rows.map_batches(
        cast("Any", prepare_gpu_batch),
        fn_kwargs={
            "block": block,
            "execution": config.execution,
        },
        batch_size=1,
        batch_format="pyarrow",
        zero_copy_batch=True,
        num_cpus=1,
        memory=decode_memory_bytes + frame_bytes,
    )
    for scorer in gpu_filters:
        prepared = prepared.map_batches(
            FrameFilterStage,
            # Match video-cut's FrameFilterStageExecutionConfig.batch_size for frames per model call.
            fn_constructor_kwargs={"filter_config": scorer, "block": block, "batch_size": 8},
            batch_size=1,
            batch_format="pyarrow",
            zero_copy_batch=True,
            compute=ray.data.ActorPoolStrategy(
                min_size=1,
                max_size=actor_pool_ceiling("auto", rows=selected_rows, batch_size=1),
                # Admit one queued block of prepared clips so Ray can prefetch it
                # while the actor evaluates the current block.
                max_tasks_in_flight_per_actor=2,
            ),
            # Below video-cut's whole CPU for the same stage: Ray gives an actor one OpenMP thread for any
            # num_cpus below 2, so the fraction keeps the actor's threads and frees scheduler CPUs for decoding.
            num_cpus=0.25,
            # Match video-cut's FrameFilterStageExecutionConfig.gpus so filter actors can share a GPU.
            num_gpus=0.25,
            # Prepared frames remain zero-copy object-store views and are
            # charged to the decode task, so this reservation is actor base memory.
            memory=2 * 1024**3,
            # The second admitted task overlaps input fetching, not model calls.
            max_concurrency=1,
            runtime_env=ray_data_gpu_runtime_env("default"),
        )
    return prepared.map_batches(
        cast("Any", finish_gpu_batch), batch_format="pyarrow", zero_copy_batch=True, fn_kwargs=result_kwargs
    )


def run_config(config: ResolvedClipScoresConfig) -> dict[str, object]:
    """Fill only the configured columns under the shared single-writer-per-field-set contract."""
    outcome = run_enrichment(
        resolve_bindings(config),
        start_ray=start_ray,
        process=partial(score_clips, config=config),
    )
    summary: dict[str, object] = {
        **outcome.summary(),
        "clips_lance_uri": config.input.clips_lance_uri,
        "clips_lance_version": int(outcome.dataset.version),
    }
    logger.info("clip-scores: {}", json.dumps(summary, sort_keys=True))
    return summary
