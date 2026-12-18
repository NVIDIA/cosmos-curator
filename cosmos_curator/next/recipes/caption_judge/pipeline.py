# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpointed pairwise clip caption judging into a canonical Lance judgment table."""

import json
from collections import Counter
from functools import partial

import lance
import pyarrow.compute as pc
from loguru import logger

from cosmos_curator.core.utils.config.config import resolve_endpoint_profile
from cosmos_curator.next.append.contracts import AppendBindings
from cosmos_curator.next.append.execution import ProcessingScope, run_append
from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_progress,
    configure_ray_data_stability,
    curator_io_resources,
    ensure_ray_initialized,
)
from cosmos_curator.next.recipes.caption_judge.bindings import resolve_bindings
from cosmos_curator.next.recipes.caption_judge.config import ResolvedCaptionJudgeConfig
from cosmos_curator.next.recipes.caption_judge.contracts import judge_contract_digest
from cosmos_curator.next.recipes.caption_judge.discovery import discover_items
from cosmos_curator.next.recipes.caption_judge.judge import judge_items

_READ_CONCURRENCY = 4


def start_ray(bindings: AppendBindings, config: ResolvedCaptionJudgeConfig) -> None:
    """Start Ray with IO slots and storage credentials for input tables, media, and output."""
    ensure_ray_initialized(
        local_resources=curator_io_resources(),
        runtime_env_vars=bindings.storage_env_vars(
            config.input.baseline.clips_lance_uri,
            config.input.candidate.clips_lance_uri,
        ),
    )
    configure_ray_data_progress(progress=config.execution.progress)
    # Whole-clip MP4 payloads are bounded by curator_io and actor pool caps.
    configure_ray_data_stability(
        disable_high_memory_detector=True, no_progress_timeout_s=config.execution.ray_no_progress_timeout_s
    )


def process_items(processing: ProcessingScope, config: ResolvedCaptionJudgeConfig) -> None:
    """Fetch media and invoke the judge for differing caption pairs; pass pre-classified items through."""
    # Validate the endpoint profile eagerly on the driver before scheduling Ray actors.
    resolve_endpoint_profile(config.execution.endpoint_profile)
    digest = judge_contract_digest(config)
    items = processing.read(concurrency=_READ_CONCURRENCY)
    processing.write(
        judge_items(
            items,
            config=config,
            digest=digest,
            result_schema=processing.result_schema,
            max_rows=processing.selected_items,
        )
    )


def _aggregate_counts(dataset: lance.LanceDataset) -> tuple[dict[str, int], dict[str, int]]:
    """Count the whole published table without collecting a Python value per clip."""
    status_counts: Counter[str] = Counter()
    winner_counts: Counter[str] = Counter()
    for batch in dataset.scanner(columns=["status", "winner"]).to_batches():
        for column, totals in (("status", status_counts), ("winner", winner_counts)):
            for count in pc.value_counts(batch[column]).to_pylist():
                if count["values"] is not None:
                    totals[count["values"]] += count["counts"]
    return dict(sorted(status_counts.items())), dict(sorted(winner_counts.items()))


def run_config(config: ResolvedCaptionJudgeConfig) -> dict[str, object]:
    """Resume compatible caption-judge work or discover and publish newly judged clip rows."""
    outcome = run_append(
        resolve_bindings(config),
        partial(discover_items, config),
        start_ray=partial(start_ray, config=config),
        process=partial(process_items, config=config),
    )
    status_counts, winner_counts = _aggregate_counts(outcome.dataset)
    summary: dict[str, object] = {
        **outcome.summary(),
        "judgments_lance_uri": config.output.judgments_lance_uri,
        "judgments_lance_version": int(outcome.dataset.version),
        "status_counts": status_counts,
        "winner_counts": winner_counts,
    }
    logger.info("caption-judge: {}", json.dumps(summary, sort_keys=True))
    return summary
