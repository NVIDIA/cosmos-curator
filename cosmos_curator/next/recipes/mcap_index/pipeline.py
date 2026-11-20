# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Discovered MCAPs -> durable indexes -> checkpointed outcomes -> one Lance append."""

from functools import partial
from typing import Any

import ray
from loguru import logger

from cosmos_curator.next.append.contracts import AppendBindings
from cosmos_curator.next.append.execution import ProcessingScope, run_append
from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_eager_actor_autoscaling,
    configure_ray_data_progress,
    configure_ray_data_stability,
    ensure_ray_initialized,
)
from cosmos_curator.next.recipes.mcap_index.bindings import resolve_bindings
from cosmos_curator.next.recipes.mcap_index.config import ResolvedMcapIndexConfig
from cosmos_curator.next.recipes.mcap_index.discovery import discover_items
from cosmos_curator.next.recipes.mcap_index.processing import IndexMcapFiles


def start_ray(bindings: AppendBindings, config: ResolvedMcapIndexConfig) -> None:
    """Initialize the standard recipe runtime with source and output storage credentials."""
    sources = config.input.uris or (config.input.path_prefix,)
    destinations = (config.output.index_root,)
    ensure_ray_initialized(
        runtime_env_vars=bindings.storage_env_vars(*(uri for uri in (*sources, *destinations) if uri is not None))
    )
    configure_ray_data_progress(progress=config.execution.progress)
    configure_ray_data_eager_actor_autoscaling()
    configure_ray_data_stability(
        disable_high_memory_detector=False, no_progress_timeout_s=config.execution.no_progress_timeout_s
    )


def index_files(scope: ProcessingScope, config: ResolvedMcapIndexConfig) -> None:
    """Filter checkpoints before source access and stage complete file outcomes."""
    results = scope.read().map_batches(
        IndexMcapFiles,
        fn_constructor_kwargs={"config": config},
        batch_format="pyarrow",
        batch_size=1,
        compute=ray.data.ActorPoolStrategy(
            min_size=config.execution.min_actors, max_size=config.execution.max_actors, max_tasks_in_flight_per_actor=1
        ),
        num_cpus=config.execution.num_cpus,
        memory=None if config.execution.actor_memory_gb is None else int(config.execution.actor_memory_gb * 1024**3),
        max_concurrency=1,
    )
    scope.write(results)


def run_config(config: ResolvedMcapIndexConfig) -> dict[str, Any]:
    """Resume the saved selection or discover and publish new file indexes."""
    outcome = run_append(
        resolve_bindings(config),
        partial(discover_items, config),
        start_ray=partial(start_ray, config=config),
        process=partial(index_files, config=config),
    )
    summary = {
        **outcome.summary(),
        "manifest_lance_uri": config.output.manifest_lance_uri,
        "manifest_lance_version": int(outcome.dataset.version),
    }
    logger.info("mcap-index: {}", summary)
    return summary
