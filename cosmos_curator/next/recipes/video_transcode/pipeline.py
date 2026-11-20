# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Latest Lance spans -> checkpointed clip metadata -> one Lance publication."""

import json
from functools import partial
from typing import Any, cast

from loguru import logger
from ray.data.context import ShuffleStrategy

from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_progress,
    configure_ray_data_stability,
    curator_io_resources,
    ensure_ray_initialized,
)
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.enrichment.execution import ProcessingScope, run_enrichment
from cosmos_curator.next.media.fetch import MediaFetch
from cosmos_curator.next.recipes.video_transcode.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_transcode.config import ExecutionConfig, ResolvedVideoTranscodeConfig
from cosmos_curator.next.recipes.video_transcode.contracts import READ_COLUMNS
from cosmos_curator.next.recipes.video_transcode.processing import (
    group_source_spans,
    transcode_source,
    upload_clips,
)


def start_ray(bindings: EnrichmentBindings, config: ResolvedVideoTranscodeConfig) -> None:
    """Start Ray with IO slots and the storage environment for media, spans, and staging."""
    ensure_ray_initialized(
        local_resources=curator_io_resources(),
        runtime_env_vars=bindings.storage_env_vars(config.input.media_root),
    )
    configure_ray_data_progress(progress=config.execution.progress)
    # Whole-source payloads retain logical memory reservations and backpressure.
    configure_ray_data_stability(disable_high_memory_detector=True)


def source_media_fetch(execution: ExecutionConfig) -> MediaFetch:
    """Require the source size recorded by video-cut before encoding any of its spans."""
    return MediaFetch(
        uri_column="source_uri",
        expected_size_column="source_size_bytes",
        storage_profile=execution.storage_profile,
        max_attempts=execution.storage_attempts,
        concurrency=execution.media_concurrency,
    )


def transcode_spans(processing: ProcessingScope, config: ResolvedVideoTranscodeConfig) -> None:
    """Execute one checkpointed plan with span filtering before source grouping."""
    execution = config.execution
    # Sort shuffle uses the read block count to size its partitions.
    spans = processing.read(READ_COLUMNS, override_num_blocks=execution.source_partitions)
    # Hash-shuffle actors retain CPU/memory reservations until the whole
    # execution ends. Sort tasks release theirs before downloads begin.
    spans.context.shuffle_strategy = ShuffleStrategy.SORT_SHUFFLE_PULL_BASED
    sources = spans.groupby("source_id").map_groups(
        group_source_spans,
        batch_format="pyarrow",
        num_cpus=0.25,
    )
    # Break size ties so equal-sized sources can occupy separate sort partitions.
    sources = sources.sort(["source_size_bytes", "source_id"], descending=[True, False])
    downloaded = source_media_fetch(execution).apply(sources)
    encoded = downloaded.flat_map(
        cast("Any", transcode_source),
        fn_kwargs={"config": config},
        num_cpus=execution.transcode_cpus,
        memory=int(execution.transcode_memory_gib * 1024**3),
    )
    # Clip production and Ray backpressure pace uploads without download slots.
    uploaded = encoded.map_batches(
        cast("Any", upload_clips),
        batch_format="pyarrow",
        batch_size=None,
        zero_copy_batch=True,
        fn_kwargs={"config": config, "result_schema": processing.result_schema},
        num_cpus=0.25,
    )
    processing.write(uploaded)


def run_config(config: ResolvedVideoTranscodeConfig) -> dict[str, object]:
    """Resume compatible clip work, publish once, and clean verified recovery state."""
    bindings = resolve_bindings(config)
    outcome = run_enrichment(
        bindings,
        start_ray=partial(start_ray, config=config),
        process=partial(transcode_spans, config=config),
    )
    summary: dict[str, object] = {
        **outcome.summary(),
        "clips_lance_uri": config.input.spans_lance_uri,
        "clips_lance_version": int(outcome.dataset.version),
    }
    logger.info("video-transcode: {}", json.dumps(summary, sort_keys=True))
    return summary
