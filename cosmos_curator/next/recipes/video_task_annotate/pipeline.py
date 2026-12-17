# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run checkpointed clip annotation and atomically enrich the Lance clip table."""

import json
from functools import partial

import lance
from loguru import logger

from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_progress,
    configure_ray_data_stability,
    curator_io_resources,
    ensure_ray_initialized,
)
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.enrichment.execution import run_enrichment
from cosmos_curator.next.recipes.video_task_annotate.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_task_annotate.config import ResolvedVideoTaskAnnotateConfig
from cosmos_curator.next.recipes.video_task_annotate.contracts import require_matching_fields, resolve_contract
from cosmos_curator.next.recipes.video_task_annotate.inference import annotate_clips


def start_ray(bindings: EnrichmentBindings, config: ResolvedVideoTaskAnnotateConfig) -> None:
    """Start Ray with IO slots and the storage environment for media, clips, and staging."""
    ensure_ray_initialized(
        local_resources=curator_io_resources(),
        runtime_env_vars=bindings.storage_env_vars(config.input.media_root),
    )
    configure_ray_data_progress(progress=config.execution.progress)
    configure_ray_data_stability(disable_high_memory_detector=True)


def run_config(config: ResolvedVideoTaskAnnotateConfig) -> dict[str, object]:
    """Resume compatible annotation work and publish the selected results once."""
    contract = resolve_contract(config)
    bindings = resolve_bindings(config)
    dataset = lance.dataset(bindings.uri, storage_options=bindings.storage_options)
    require_matching_fields(dataset, contract=contract)

    outcome = run_enrichment(
        bindings,
        start_ray=partial(start_ray, config=config),
        process=partial(annotate_clips, config=config, contract=contract),
    )
    summary: dict[str, object] = {
        **outcome.summary(),
        "clips_lance_uri": config.input.clips_lance_uri,
        "clips_lance_version": int(outcome.dataset.version),
    }
    logger.info("video-task-annotate: {}", json.dumps(summary, sort_keys=True))
    return summary
