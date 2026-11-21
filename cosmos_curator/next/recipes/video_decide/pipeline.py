# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

r"""Checkpointed typed decisions about captioned clips, followed by one atomic Lance enrichment commit.

Usage::

    python -m cosmos_curator.next.recipes.video_decide.pipeline config.yaml
"""

import argparse
import json
import logging
from collections.abc import Sequence
from functools import partial

import lance
import ray
from loguru import logger

from cosmos_curator.core.utils.pixi_runtime_envs import ray_data_gpu_runtime_env
from cosmos_curator.models.registry import validate_model_directory
from cosmos_curator.next.core.ray_autoscaling import configure_model_actor_autoscaling
from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_progress,
    configure_ray_data_stability,
    ensure_ray_initialized,
)
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.enrichment.execution import ProcessingScope, run_enrichment
from cosmos_curator.next.inference.decisions import VllmDecisionConfig, build_decision_transform
from cosmos_curator.next.inference.vllm import replica_range
from cosmos_curator.next.recipes.video_decide.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_decide.config import ResolvedVideoDecideConfig
from cosmos_curator.next.recipes.video_decide.contracts import (
    ANSWERS_COLUMN,
    INPUT_TOKENS_COLUMN,
    DecisionContract,
    require_matching_fields,
    resolve_contract,
    terminal_batch,
)


def start_ray(bindings: EnrichmentBindings, config: ResolvedVideoDecideConfig) -> None:
    """Start Ray with the storage environment for the clip table and staging."""
    ensure_ray_initialized(runtime_env_vars=bindings.storage_env_vars())
    configure_ray_data_progress(progress=config.execution.progress)
    configure_ray_data_stability(disable_high_memory_detector=True)


def decide_clips(processing: ProcessingScope, config: ResolvedVideoDecideConfig, contract: DecisionContract) -> None:
    """Answer the question set for each clip from its caption and stage terminal rows."""
    execution = config.execution
    model_dir = validate_model_directory(contract.model.runtime_model_dir, model_key=contract.model.key)
    concurrency = replica_range(
        execution.inference_concurrency,
        rows=processing.selected_rows,
        batch_size=execution.inference_batch_size,
        gpus_per_replica=1,  # The decision transform runs one engine per GPU.
        available_gpus=float(ray.available_resources().get("GPU", 0.0)),  # type: ignore[no-untyped-call]
    )
    decide = build_decision_transform(
        VllmDecisionConfig(
            model=str(model_dir),
            concurrency=concurrency,
            batch_size=execution.inference_batch_size,
            max_concurrent_batches=execution.max_concurrent_batches,
            max_model_len=execution.max_model_len,
            runtime_env=ray_data_gpu_runtime_env("default"),
        ),
        contract.questions,
        state_column=contract.caption.caption_field_name,
        answers_column=ANSWERS_COLUMN,
        input_tokens_column=INPUT_TOKENS_COLUMN,
    )
    clips = processing.read([contract.caption.caption_field_name, contract.caption.metadata_field_name])
    configure_model_actor_autoscaling(clips.context)
    # Ray accepts fn_kwargs for keyword-only batch UDFs; its public stub does not model that callable shape.
    terminal = decide(clips).map_batches(
        terminal_batch,  # type: ignore[arg-type]
        batch_format="pyarrow",
        # The engine actors emit one small block per call. Bundle them, so this cheap
        # step runs one task per checkpoint group rather than one per call.
        batch_size=execution.rows_per_checkpoint,
        fn_kwargs={"contract": contract, "result_schema": processing.result_schema},
        zero_copy_batch=True,
    )
    processing.write(terminal)


def run_config(config: ResolvedVideoDecideConfig) -> dict[str, object]:
    """Resume compatible decision work, publish once, and clean verified recovery state."""
    contract = resolve_contract(config)
    bindings = resolve_bindings(config)
    require_matching_fields(lance.dataset(bindings.uri, storage_options=bindings.storage_options), contract=contract)
    outcome = run_enrichment(
        bindings,
        start_ray=partial(start_ray, config=config),
        process=partial(decide_clips, config=config, contract=contract),
    )
    summary: dict[str, object] = {
        **outcome.summary(),
        "clips_lance_uri": config.input.clips_lance_uri,
        "clips_lance_version": int(outcome.dataset.version),
        "decision_field": contract.answers_field,
    }
    logger.info("video-decide: {}", json.dumps(summary, sort_keys=True))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run from a strict JSON/YAML config path."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Curator Next video-decide pipeline")
    parser.add_argument("config", help="Path to a JSON/YAML video-decide config.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Small resolved-config override in dotted PATH=VALUE form.",
    )
    args = parser.parse_args(argv)
    run_config(ResolvedVideoDecideConfig.resolve(args.config, overrides=args.overrides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
