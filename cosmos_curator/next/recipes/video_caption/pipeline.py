# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Checkpointed clip captioning followed by one atomic Lance enrichment commit.

Usage::

    python -m cosmos_curator.next.recipes.video_caption.pipeline config.yaml
"""

import argparse
import json
import logging
from collections.abc import Sequence
from functools import partial

from loguru import logger

from cosmos_curator.core.utils.config.config import resolve_endpoint_profile
from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_progress,
    configure_ray_data_stability,
    curator_io_resources,
    ensure_ray_initialized,
)
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.enrichment.execution import ProcessingScope, run_enrichment
from cosmos_curator.next.recipes.video_caption.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_caption.config import (
    EndpointCaptionModelConfig,
    EndpointVideoCaptionExecutionConfig,
    ResolvedVideoCaptionConfig,
    VideoCaptionExecutionConfig,
)
from cosmos_curator.next.recipes.video_caption.contracts import (
    DEFAULT_PROMPT,
    QWEN3_8_INFERENCE,
    READ_COLUMNS,
    CaptionModelSpec,
    EndpointCaptionSpec,
    build_terminal_result_row,
    caption_contract_digest,
    endpoint_caption_contract_digest,
    resolve_endpoint_spec,
    resolve_model_spec,
    validate_model_directory,
)
from cosmos_curator.next.recipes.video_caption.endpoint import caption_rows_via_endpoint
from cosmos_curator.next.recipes.video_caption.inference import CaptionRequest, MediaColumns, caption_rows


def start_ray(bindings: EnrichmentBindings, config: ResolvedVideoCaptionConfig) -> None:
    """Start Ray with IO slots and the storage environment for media, clips, and staging."""
    ensure_ray_initialized(
        local_resources=curator_io_resources(),
        # The media root stands in for the per-row clip URIs, which are read
        # from the table and so are not enumerable here.
        runtime_env_vars=bindings.storage_env_vars(config.input.media_root),
    )
    configure_ray_data_progress(progress=config.execution.progress)
    configure_ray_data_stability(disable_high_memory_detector=True)


def caption_clips(processing: ProcessingScope, config: ResolvedVideoCaptionConfig, spec: CaptionModelSpec) -> None:
    """Stream fetched clips through local vLLM to durable terminal captions."""
    assert isinstance(config.execution, VideoCaptionExecutionConfig)
    execution = config.execution
    model_dir = validate_model_directory(spec)
    digest = caption_contract_digest(spec, max_model_len=execution.max_model_len)
    request = CaptionRequest(
        media=MediaColumns(uri="clip_uri", size="clip_size_bytes"),
        identity_columns=("clip_id",),
        prompt_template=DEFAULT_PROMPT,
        build_terminal_row=partial(build_terminal_result_row, spec=spec, digest=digest),
        result_schema=processing.result_schema,
        inference=QWEN3_8_INFERENCE,
    )
    clips = processing.read(READ_COLUMNS)
    processing.write(caption_rows(clips, request, execution, model_dir, max_rows=processing.selected_rows))


def caption_clips_via_endpoint(
    processing: ProcessingScope,
    config: ResolvedVideoCaptionConfig,
    spec: EndpointCaptionSpec,
) -> None:
    """Stream fetched clips through CPU endpoint actors to durable terminal captions."""
    assert isinstance(config.execution, EndpointVideoCaptionExecutionConfig)
    execution = config.execution
    # Validate the endpoint profile eagerly on the driver before submitting Ray tasks.
    resolve_endpoint_profile(execution.endpoint_profile)
    digest = endpoint_caption_contract_digest(spec)
    clips = processing.read(READ_COLUMNS)
    processing.write(
        caption_rows_via_endpoint(
            clips,
            spec=spec,
            digest=digest,
            execution=execution,
            result_schema=processing.result_schema,
            max_rows=processing.selected_rows,
        )
    )


def run_config(config: ResolvedVideoCaptionConfig) -> dict[str, object]:
    """Resume compatible caption work, publish once, and clean verified recovery state."""
    if isinstance(config.model, EndpointCaptionModelConfig):
        endpoint_spec = resolve_endpoint_spec(config.model)
        process = partial(caption_clips_via_endpoint, config=config, spec=endpoint_spec)
    else:
        spec = resolve_model_spec(config.model.name)
        process = partial(caption_clips, config=config, spec=spec)
    outcome = run_enrichment(
        resolve_bindings(config),
        start_ray=partial(start_ray, config=config),
        process=process,
    )
    summary: dict[str, object] = {
        **outcome.summary(),
        "clips_lance_uri": config.input.clips_lance_uri,
        "clips_lance_version": int(outcome.dataset.version),
    }
    logger.info("video-caption: {}", json.dumps(summary, sort_keys=True))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run from a strict JSON/YAML config path."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Curator Next video-caption pipeline")
    parser.add_argument("config", help="Path to a JSON/YAML video-caption config.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Small resolved-config override in dotted PATH=VALUE form.",
    )
    args = parser.parse_args(argv)
    run_config(ResolvedVideoCaptionConfig.resolve(args.config, overrides=args.overrides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
