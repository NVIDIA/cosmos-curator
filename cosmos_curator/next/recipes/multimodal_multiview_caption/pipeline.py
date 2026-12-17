# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint indexed-episode captioning through shared enrichment and vLLM."""

import argparse
import json
import logging
from collections.abc import Sequence
from functools import partial

import lance
from loguru import logger

from cosmos_curator.core.utils.misc.retry_utils import do_with_retries
from cosmos_curator.models.registry import validate_model_directory
from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_progress,
    configure_ray_data_stability,
    curator_io_resources,
    ensure_ray_initialized,
)
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.enrichment.execution import ProcessingScope, run_enrichment
from cosmos_curator.next.enrichment.inputs import validate_fields
from cosmos_curator.next.recipes.multimodal_multiview_caption.bindings import (
    resolve_bindings,
    resolve_runtime,
    validate_readiness,
)
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig
from cosmos_curator.next.recipes.multimodal_multiview_caption.contracts import MultiViewContract
from cosmos_curator.next.recipes.multimodal_multiview_caption.episode_input import (
    EPISODE_SOURCE_COLUMNS,
    project_episode_views,
)
from cosmos_curator.next.recipes.multimodal_multiview_caption.processing import caption_views
from cosmos_curator.next.recipes.multimodal_split.episode_input import representative_s3_media, validate_episode_storage


def start_ray(bindings: EnrichmentBindings, *, config: ResolvedMultiviewCaptionConfig) -> None:
    """Discover media storage access independently of saved readiness proof."""
    locations: tuple[str, ...] = ()
    if not any(uri.lower().startswith("s3://") for uri in (bindings.uri, bindings.staging_root)):
        dataset = lance.dataset(bindings.uri, storage_options=bindings.storage_options)
        locations = representative_s3_media(
            dataset, camera_key=tuple(camera.camera_key for camera in config.context.cameras)
        )
    ensure_ray_initialized(
        local_resources=curator_io_resources(), runtime_env_vars=bindings.storage_env_vars(*locations)
    )
    configure_ray_data_progress(progress=config.execution.progress)
    configure_ray_data_stability(disable_high_memory_detector=True)


def caption_episodes(
    processing: ProcessingScope, *, config: ResolvedMultiviewCaptionConfig, runtime: MultiViewContract
) -> None:
    """Prepare each pending episode once and stage a validated joint terminal result."""
    model_dir = validate_model_directory(runtime.model.runtime_model_dir, model_key=runtime.model.key)
    source = processing.read(EPISODE_SOURCE_COLUMNS)
    mapped = source.map_batches(project_episode_views, batch_format="pyarrow", batch_size=None, zero_copy_batch=True)
    processing.write(
        caption_views(
            mapped,
            contract=runtime,
            execution=config.execution,
            model_dir=model_dir,
            max_rows=processing.selected_rows,
            result_schema=processing.result_schema,
        )
    )


def _attempt_terminal_counts(
    dataset: lance.LanceDataset,
    fragment_ids: tuple[int, ...],
    metadata_field: str,
) -> dict[str, int]:
    """Count terminal outcomes only for the finite fragments selected by this attempt."""
    counts = {"success": 0, "truncated": 0, "error": 0}
    for fragment_id in fragment_ids:
        fragment = dataset.get_fragment(fragment_id)
        if fragment is None:
            msg = f"Selected caption fragment {fragment_id} is absent after publication"
            raise ValueError(msg)
        for batch in fragment.scanner(columns={"status": f"{metadata_field}.status"}).to_batches():
            for row in batch.to_pylist():
                status = row["status"]
                if status not in counts:
                    msg = f"Selected caption fragment {fragment_id} has no valid terminal status after publication"
                    raise ValueError(msg)
                counts[status] += 1
    return counts


def run_config(config: ResolvedMultiviewCaptionConfig) -> dict[str, object]:
    """Validate, resume and atomically publish the selected joint caption field pair."""
    runtime = resolve_runtime(config)
    bindings = resolve_bindings(config, runtime=runtime)
    dataset = lance.dataset(bindings.uri, storage_options=bindings.storage_options)
    validate_episode_storage(dataset, uri=bindings.uri)
    validate_fields(dataset, bindings.spec.input_fields)
    fields = bindings.spec.output_fields
    if not set(fields.names) & set(dataset.schema.names):
        validate_readiness(dataset, config=config, runtime=runtime)
    outcome = run_enrichment(
        bindings,
        start_ray=partial(start_ray, config=config),
        process=partial(caption_episodes, config=config, runtime=runtime),
    )
    terminal_counts = do_with_retries(
        partial(_attempt_terminal_counts, outcome.dataset, outcome.attempt.selected, runtime.metadata_field_name),
        exceptions_to_retry=(OSError, RuntimeError),
        max_attempts=config.execution.commit_attempts,
    )
    summary: dict[str, object] = {
        **outcome.summary(),
        "episodes_lance_uri": bindings.uri,
        "episodes_lance_version": int(outcome.dataset.version),
        "result_key": config.output.result_key,
        "caption_field": runtime.caption_field_name,
        "metadata_field": runtime.metadata_field_name,
        "caption_contract_digest": bindings.spec.contract_digest,
        "context_variant": config.context.variant,
        "cameras": [camera.model_dump() for camera in config.context.cameras],
        "model_key": config.model.variant,
        "terminal_counts": terminal_counts,
    }
    logger.info("multimodal-multiview-caption: {}", json.dumps(summary, sort_keys=True))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run from a strict JSON/YAML config path."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Curator Next multimodal-multiview-caption pipeline")
    parser.add_argument("config", help="Path to a JSON/YAML multimodal-multiview-caption config.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Small resolved-config override in dotted PATH=VALUE form.",
    )
    args = parser.parse_args(argv)
    summary = run_config(ResolvedMultiviewCaptionConfig.resolve(args.config, overrides=args.overrides))
    print(json.dumps(summary, indent=2, sort_keys=True))  # noqa: T201 -- this is the command's output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
