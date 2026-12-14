# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score ready clips in Ray Data and fill their Lance columns via shared enrichment."""

import json
from functools import partial
from typing import Any, cast

from loguru import logger

from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_progress,
    configure_ray_data_stability,
    ensure_ray_initialized,
)
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.enrichment.execution import ProcessingScope, run_enrichment
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.plugins import build_filter
from cosmos_curator.next.recipes.clip_scores.bindings import resolve_bindings, scorer_contract_ids
from cosmos_curator.next.recipes.clip_scores.config import ResolvedClipScoresConfig
from cosmos_curator.next.recipes.clip_scores.contracts import READ_COLUMNS
from cosmos_curator.next.recipes.clip_scores.processing import score_batch


def start_ray(bindings: EnrichmentBindings) -> None:
    """Start the runtime only when shared enrichment has selected work."""
    ensure_ray_initialized(runtime_env_vars=bindings.storage_env_vars())
    configure_ray_data_progress(progress=bindings.execution.progress)
    configure_ray_data_stability()


def score_clips(processing: ProcessingScope, config: ResolvedClipScoresConfig) -> None:
    """Stage terminal score groups after one decode per clip, before publication."""
    block = FilterBlockConfig(filters=config.scorers, evaluate_all=True)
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
    results = rows.map_batches(
        cast("Any", score_batch),
        batch_format="pyarrow",
        batch_size=config.execution.rows_per_media_task,
        zero_copy_batch=True,
        num_cpus=1,
        fn_kwargs={
            "block": block,
            "contracts": scorer_contract_ids(config),
            "execution": config.execution,
            "result_schema": processing.result_schema,
        },
    )
    processing.write(results)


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
