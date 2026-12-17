# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download and annotate clip rows in one checkpointed Ray Data plan."""

from functools import partial
from typing import Any

import ray
from loguru import logger

from cosmos_curator.core.utils.pixi_runtime_envs import ray_data_gpu_runtime_env
from cosmos_curator.models.registry import validate_model_directory
from cosmos_curator.next.core.ray_autoscaling import configure_model_actor_autoscaling
from cosmos_curator.next.enrichment.execution import ProcessingScope
from cosmos_curator.next.inference.vllm import (
    VllmProcessorConfig,
    VllmStageMemory,
    build_vllm_transform,
    replica_range,
)
from cosmos_curator.next.media.fetch import MediaFetch
from cosmos_curator.next.recipes.video_task_annotate.config import (
    ResolvedVideoTaskAnnotateConfig,
    VideoTaskAnnotateExecutionConfig,
)
from cosmos_curator.next.recipes.video_task_annotate.contracts import (
    CHAT_TEMPLATE_KWARGS,
    PREPARE_MULTIMODAL,
    PREPARE_MULTIMODAL_CONTENT_FORMAT,
    VIDEO_ITEMS_PER_PROMPT,
    TaskAnnotationContract,
)
from cosmos_curator.next.recipes.video_task_annotate.request import build_request, read_generation, terminal_batch

# vLLM's qwen3_vl video loader clamps max_frames to Qwen3VLVideoBackend._MAX_FRAMES
# (vllm/multimodal/video.py, vLLM 0.35.0) even when sampling is delegated. Recheck after a vLLM upgrade.
_QWEN3_VL_FRAME_CAP = 768


def clip_media_fetch(execution: VideoTaskAnnotateExecutionConfig) -> MediaFetch:
    """Bind clip downloads to each recorded size; record object faults as data and propagate read-path failures."""
    return MediaFetch(
        uri_column="clip_uri",
        # No max_bytes: with the recorded clip size as the only bound, exceeding it is a terminal
        # row rather than execution tuning that a resume with a larger limit could admit.
        expected_size_column="clip_size_bytes",
        on_object_error="record",
        storage_profile=execution.storage_profile,
        max_attempts=execution.media_attempts,
        concurrency=execution.media_concurrency,
    )


def processor_config(
    model_dir: str,
    *,
    execution: VideoTaskAnnotateExecutionConfig,
    contract: TaskAnnotationContract,
    concurrency: tuple[int, int],
) -> VllmProcessorConfig:
    """Build the engine config and memory reservations without accessing the cluster."""
    engine_kwargs: dict[str, Any] = {
        # The result digest names one video per prompt.
        "limit_mm_per_prompt": {"video": VIDEO_ITEMS_PER_PROMPT},
        # Video precedes the prompt, so requests for different clips cannot reuse the prompt's text prefix.
        "enable_prefix_caching": False,
        # Use the digest's mappings: preparation reads media IO settings and the
        # engine needs the pixel bounds and token budget at processor construction.
        "media_io_kwargs": contract.video.media_io_kwargs(),
        "mm_processor_kwargs": contract.video.mm_processor_kwargs(),
    }
    env_vars = {}
    # TP uses FlashInfer for all-reduce by default, and RMSNorm fusion can
    # select its MNNVL backend independently. Disable both paths to avoid
    # worker loss during single-node warmup; TP=1 has no all-reduce. Recheck after a vLLM upgrade.
    if execution.tensor_parallel_size > 1:
        env_vars["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
        engine_kwargs["compilation_config"] = {"pass_config": {"fuse_allreduce_rms": False}}
        logger.info(
            "Overriding vLLM defaults with VLLM_ALLREDUCE_USE_FLASHINFER=0 and fuse_allreduce_rms=False "
            "to avoid FlashInfer all-reduce worker loss during tensor-parallel warmup"
        )

    media_bytes_per_row = contract.video.decoded_media_bytes_per_row(
        execution.source_frame_pixels, frame_ceiling=_QWEN3_VL_FRAME_CAP
    )
    stage_memory = VllmStageMemory.for_decoded_media(
        media_bytes_per_row=media_bytes_per_row, batch_size=execution.inference_batch_size
    )
    # Log the assumed payload alongside the placement requests.
    logger.info(
        f"Assumed decoded clip payload: {media_bytes_per_row} bytes per row. "
        f"Reserve {stage_memory.preparation} bytes per preparation worker and "
        f"{stage_memory.forwarding} bytes per forwarding worker."
    )
    return VllmProcessorConfig(
        model=model_dir,
        max_model_len=contract.generation.max_model_len,
        tensor_parallel_size=execution.tensor_parallel_size,
        batch_size=execution.inference_batch_size,
        max_concurrent_batches=execution.max_concurrent_batches,
        concurrency=concurrency,
        # The GPU startup allocation must not also force three CPU pools to
        # reserve decoded media for that many workers before any batch can run.
        cpu_stage_concurrency=(1, concurrency[1]),
        # Pass every digested setting this config accepts, even one equal to the shared default, so the digest still
        # describes this engine's results if that default changes.
        prepare_multimodal=PREPARE_MULTIMODAL,
        prepare_multimodal_content_format=PREPARE_MULTIMODAL_CONTENT_FORMAT,
        chat_template_kwargs=dict(CHAT_TEMPLATE_KWARGS),
        stage_memory=stage_memory,
        engine_kwargs=engine_kwargs,
        runtime_env=ray_data_gpu_runtime_env("default", env_vars=env_vars),
    )


def annotate_clips(
    processing: ProcessingScope,
    *,
    config: ResolvedVideoTaskAnnotateConfig,
    contract: TaskAnnotationContract,
) -> None:
    """Stream clip requests and stage terminal rows for additive enrichment."""
    execution = config.execution
    model_dir = validate_model_directory(contract.model.runtime_model_dir, model_key=contract.model.key)
    # Ray combines scanner batches and sizes read tasks from startup CPUs.
    # Fixed blocks stabilize serial downloads after checkpoint filtering, and the
    # separate media-task size lets operators tune the slowest task and its retry against the no-progress timeout.
    rows = processing.read(["clip_uri", "clip_size_bytes"]).repartition(
        target_num_rows_per_block=execution.rows_per_media_task, strict=True
    )
    configure_model_actor_autoscaling(rows.context)  # Composes with the fetch pool's download autoscaling.
    downloaded = clip_media_fetch(execution).apply(rows)
    transform = build_vllm_transform(
        processor_config(
            str(model_dir),
            execution=execution,
            contract=contract,
            concurrency=replica_range(
                execution.inference_concurrency,
                rows=processing.selected_rows,
                batch_size=execution.inference_batch_size,
                gpus_per_replica=execution.tensor_parallel_size,
                available_gpus=float(ray.available_resources().get("GPU", 0.0)),  # type: ignore[no-untyped-call]
            ),
        ),
        preprocess=partial(build_request, contract=contract),
        postprocess=read_generation,
    )
    # Ray's Dataset stubs do not model keyword-only UDF arguments supplied through fn_kwargs.
    terminal = transform(downloaded).map_batches(
        terminal_batch,  # type: ignore[arg-type]
        batch_format="pyarrow",
        # The engine actors emit one small block per call. Bundle them, so this cheap
        # step runs one task per checkpoint group rather than one per call.
        batch_size=execution.rows_per_checkpoint,
        fn_kwargs={"contract": contract, "result_schema": processing.result_schema},
        zero_copy_batch=True,
    )
    processing.write(terminal)
