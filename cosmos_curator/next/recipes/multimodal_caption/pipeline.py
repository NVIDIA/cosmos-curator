# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic shared enrichment for multimodal episode captions."""

import argparse
import json
import logging
from collections.abc import Sequence
from functools import partial
from typing import Any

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
from cosmos_curator.next.recipes.multimodal_caption.bindings import (
    CaptionRuntime,
    resolve_bindings,
    resolve_runtime,
    validate_readiness,
)
from cosmos_curator.next.recipes.multimodal_caption.config import ResolvedMultimodalCaptionConfig
from cosmos_curator.next.recipes.multimodal_caption.contracts import resolve_model
from cosmos_curator.next.recipes.multimodal_caption.episode_input import (
    representative_s3_media,
    validate_episode_storage,
)
from cosmos_curator.next.recipes.video_caption.inference import CaptionRequest, caption_rows


def start_ray(bindings: EnrichmentBindings, *, config: ResolvedMultimodalCaptionConfig) -> None:
    """Discover worker storage access even when validation proof skips readiness."""
    locations: tuple[str, ...] = ()
    if not any(uri.lower().startswith("s3://") for uri in (bindings.uri, bindings.staging_root)):
        dataset = lance.dataset(bindings.uri, storage_options=bindings.storage_options)
        ego = getattr(config.context, "ego", None)
        locations = representative_s3_media(
            dataset,
            camera_key=config.context.camera_key,
            ego_sensor_key=None if ego is None else ego.sensor_key,
        )
    ensure_ray_initialized(
        local_resources=curator_io_resources(),
        runtime_env_vars=bindings.storage_env_vars(*locations),
    )
    configure_ray_data_progress(progress=config.execution.progress)
    configure_ray_data_stability(disable_high_memory_detector=True)


def caption_episodes(
    processing: ProcessingScope, *, config: ResolvedMultimodalCaptionConfig, runtime: CaptionRuntime
) -> None:
    """Project pinned inputs and retain the existing model-facing request."""
    model = resolve_model(config.model.variant)
    model_dir = validate_model_directory(model.runtime_model_dir, model_key=model.key)
    result_schema = processing.result_schema

    def build_terminal(row: dict[str, Any], **values: Any) -> dict[str, Any]:  # noqa: ANN401
        terminal = runtime.build_terminal_row(row, **values)
        # Validate terminal values and source bindings before projecting canonical result columns.
        runtime.validate_staged_row(terminal)
        return {name: terminal[name] for name in result_schema.names}

    request = CaptionRequest(
        media=runtime.media,
        identity_columns=runtime.identity_columns,
        prompt_template=runtime.prompt_template,
        build_terminal_row=build_terminal,
        result_schema=result_schema,
        inference=runtime.inference,
        context_stage=runtime.context_stage,
        carried_result_columns=runtime.carried_result_columns,
    )
    source = processing.read(runtime.source_columns)
    mapped = source.map_batches(
        runtime.project_batch,
        batch_format="pyarrow",
        batch_size=None,
        zero_copy_batch=True,
    )
    processing.write(caption_rows(mapped, request, config.execution, model_dir, max_rows=processing.selected_rows))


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


def run_config(config: ResolvedMultimodalCaptionConfig) -> dict[str, object]:
    """Validate, recover, and publish a finite selection in one atomic result commit."""
    runtime = resolve_runtime(config)
    bindings = resolve_bindings(config, runtime=runtime)
    dataset = lance.dataset(bindings.uri, storage_options=bindings.storage_options)
    validate_episode_storage(dataset, uri=bindings.uri)
    validate_fields(dataset, bindings.spec.input_fields)
    fields = bindings.spec.output_fields
    if set(fields.names) <= set(dataset.schema.names):
        mismatched = [
            field.name for field in fields if not dataset.schema.field(field.name).equals(field, check_metadata=True)
        ]
        if mismatched:
            action = (
                "Choose a new base result_key."
                if config.output.tag_camera_key
                else "Choose a new result_key, or set tag_camera_key: true if you are captioning another camera."
            )
            msg = (
                f"Existing caption field set {fields.names[0]!r} is incompatible: {', '.join(mismatched)}. "
                "This result key is bound to a different contract "
                f"(camera, prompt, model revision, tolerances, or context settings). {action}"
            )
            raise ValueError(msg)
    # Validate before registration so a wrong camera/Ego selection cannot claim this digest-bound result key.
    if not set(bindings.spec.output_fields.names) & set(dataset.schema.names):
        validate_readiness(dataset, config=config, runtime=runtime)
    outcome = run_enrichment(
        bindings,
        start_ray=partial(start_ray, config=config),
        process=partial(caption_episodes, config=config, runtime=runtime),
    )
    caption_field, metadata_field = bindings.spec.output_fields.names
    # Retry reporting alone: publication has already succeeded, and each attempt starts fresh counts.
    terminal_counts = do_with_retries(
        partial(_attempt_terminal_counts, outcome.dataset, outcome.attempt.selected, metadata_field),
        exceptions_to_retry=(OSError, RuntimeError),
        max_attempts=config.execution.commit_attempts,
    )
    summary: dict[str, object] = {
        **outcome.summary(),
        "episodes_lance_uri": bindings.uri,
        "episodes_lance_version": int(outcome.dataset.version),
        "base_result_key": config.output.result_key,
        "tag_camera_key": config.output.tag_camera_key,
        "result_key": config.effective_result_key,
        "caption_field": caption_field,
        "metadata_field": metadata_field,
        "caption_contract_digest": bindings.spec.contract_digest,
        "context_variant": config.context.variant,
        "camera_key": config.context.camera_key,
        "model_key": config.model.variant,
        "terminal_counts": terminal_counts,
    }
    logger.info("multimodal-caption: {}", json.dumps(summary, sort_keys=True))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run from a strict JSON/YAML config path."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Curator Next multimodal-caption pipeline")
    parser.add_argument("config", help="Path to a JSON/YAML multimodal-caption config.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Small resolved-config override in dotted PATH=VALUE form.",
    )
    args = parser.parse_args(argv)
    summary = run_config(ResolvedMultimodalCaptionConfig.resolve(args.config, overrides=args.overrides))
    print(json.dumps(summary, indent=2, sort_keys=True))  # noqa: T201 -- this is the command's output
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
