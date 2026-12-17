# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify clip admission, download outcomes, and engine configuration without Ray execution."""

from functools import partial
from pathlib import Path
from typing import Any

import pytest

from cosmos_curator.next.inference.vllm import VllmProcessorConfig, VllmStageMemory
from cosmos_curator.next.media.fetch import FetchMediaBytes
from cosmos_curator.next.recipes.video_task_annotate import inference
from cosmos_curator.next.recipes.video_task_annotate.config import ResolvedVideoTaskAnnotateConfig
from cosmos_curator.next.recipes.video_task_annotate.contracts import TaskAnnotationContract, resolve_contract


@pytest.fixture
def clip(tmp_path: Path) -> dict[str, Any]:
    """Write a four-byte local clip and project it to the fetch input columns."""
    path = tmp_path / "clip-0.mp4"
    path.write_bytes(b"clip")
    return {"clip_id": "clip-0", "clip_uri": str(path), "clip_size_bytes": 4, "fragment_id": 3, "row_offset": 7}


@pytest.mark.parametrize(
    ("recorded_size", "error_type"),
    [(3, "MediaSizeLimitError"), (5, "MediaIntegrityError")],
    ids=["exceeds-recorded-size", "shorter-than-recorded-size"],
)
def test_clip_disagreeing_with_its_recorded_size_becomes_a_terminal_row(
    config: ResolvedVideoTaskAnnotateConfig, clip: dict[str, Any], recorded_size: int, error_type: str
) -> None:
    """A clip that disagrees with its immutable size cannot be retried into compliance."""
    fetch = FetchMediaBytes(inference.clip_media_fetch(config.execution))

    result = fetch(clip | {"clip_size_bytes": recorded_size})

    assert result["media_bytes"] is None
    assert result["media_error"]["type"] == error_type


def test_clip_fetch_uses_the_execution_storage_settings(config: ResolvedVideoTaskAnnotateConfig) -> None:
    """Forward the storage profile, attempts, and job-wide actor cap that execution tunes."""
    execution = config.execution.model_copy(
        update={"storage_profile": "test-profile", "media_attempts": 5, "media_concurrency": 3}
    )

    fetch = inference.clip_media_fetch(execution)

    assert (fetch.storage_profile, fetch.max_attempts, fetch.concurrency) == ("test-profile", 5, 3)


@pytest.fixture
def contract(config: ResolvedVideoTaskAnnotateConfig) -> TaskAnnotationContract:
    """Give temporal, pixel, and token settings distinct non-default values."""
    video = config.video.model_copy(
        update={
            "fps": 2.5,
            "min_frames": 5,
            "max_frames": 9,
            "min_pixels": 2048,
            "max_pixels": 8192,
            "max_video_tokens": 200,
        }
    )
    return resolve_contract(config.model_copy(update={"video": video}))


def _build_processor(
    config: ResolvedVideoTaskAnnotateConfig,
    contract: TaskAnnotationContract,
    *,
    tensor_parallel_size: int,
) -> VllmProcessorConfig:
    return inference.processor_config(
        "/data/models/example",
        execution=config.execution.model_copy(
            update={"tensor_parallel_size": tensor_parallel_size, "inference_batch_size": 3}
        ),
        contract=contract,
        concurrency=(4, 8),
    )


@pytest.fixture
def processor(config: ResolvedVideoTaskAnnotateConfig, contract: TaskAnnotationContract) -> VllmProcessorConfig:
    """Build processor settings with the default tensor parallelism and a three-row batch."""
    return _build_processor(config, contract, tensor_parallel_size=config.execution.tensor_parallel_size)


def test_media_stages_do_not_inherit_the_gpu_floor(processor: VllmProcessorConfig) -> None:
    """Start one actor per CPU stage without lowering the pool ceiling."""
    assert processor.cpu_stage_concurrency == (1, 8)


def test_engine_keeps_the_requested_replica_range(processor: VllmProcessorConfig) -> None:
    """Preserve the engine's replica floor and ceiling independently of the CPU pools."""
    assert processor.concurrency == (4, 8)


def test_engine_uses_the_recipe_batch_limit(
    config: ResolvedVideoTaskAnnotateConfig, contract: TaskAnnotationContract
) -> None:
    """Pass a nondefault engine call limit (`max_concurrent_batches`) to the engine."""
    execution = config.execution.model_copy(update={"max_concurrent_batches": 3})
    processor = inference.processor_config(
        "/data/models/example", execution=execution, contract=contract, concurrency=(1, 2)
    )
    assert processor.max_concurrent_batches == 3


@pytest.mark.parametrize(
    ("tensor_parallel_size", "compilation_config", "flashinfer_allreduce"),
    [(1, None, None), (2, {"pass_config": {"fuse_allreduce_rms": False}}, "0")],
    ids=["tp1", "tp2"],
)
def test_allreduce_overrides_apply_only_to_tensor_parallel_replicas(
    config: ResolvedVideoTaskAnnotateConfig,
    contract: TaskAnnotationContract,
    tensor_parallel_size: int,
    compilation_config: dict[str, dict[str, bool]] | None,
    flashinfer_allreduce: str | None,
) -> None:
    """Both all-reduce paths are disabled for tensor parallelism and untouched for one GPU."""
    processor = _build_processor(config, contract, tensor_parallel_size=tensor_parallel_size)
    assert processor.runtime_env is not None
    assert processor.engine_kwargs.get("compilation_config") == compilation_config
    assert processor.runtime_env["env_vars"].get("VLLM_ALLREDUCE_USE_FLASHINFER") == flashinfer_allreduce


def test_engine_uses_the_digested_video_mappings(
    processor: VllmProcessorConfig, contract: TaskAnnotationContract
) -> None:
    """Use the temporal and spatial settings that define result identity."""
    assert processor.engine_kwargs["media_io_kwargs"] == contract.video.media_io_kwargs()
    assert processor.engine_kwargs["mm_processor_kwargs"] == contract.video.mm_processor_kwargs()


def test_engine_uses_the_digested_request_settings(
    config: ResolvedVideoTaskAnnotateConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the digested request policy even when the shared config defaults differ."""
    # Both settings currently match the shared defaults; simulate default drift
    # while still constructing a real VllmProcessorConfig.
    monkeypatch.setattr(
        inference,
        "VllmProcessorConfig",
        partial(VllmProcessorConfig, prepare_multimodal_content_format="openai", chat_template_kwargs={"other": True}),
    )
    # A non-default context length, so a hardcoded default cannot pass.
    generation = config.generation.model_copy(update={"max_model_len": 16_384})
    contract = resolve_contract(config.model_copy(update={"generation": generation}))
    processor = _build_processor(config, contract, tensor_parallel_size=1)

    assert processor.prepare_multimodal is True
    assert processor.prepare_multimodal_content_format == "string"
    assert processor.chat_template_kwargs == {}
    assert processor.engine_kwargs["limit_mm_per_prompt"] == {"video": 1}
    assert processor.max_model_len == 16_384


# 4 is neither the shared processor's default (1) nor the recipe's (2), so a fallback to either fails.
@pytest.mark.parametrize("tensor_parallel_size", [1, 4])
def test_engine_replicas_use_the_configured_tensor_parallelism(
    config: ResolvedVideoTaskAnnotateConfig, contract: TaskAnnotationContract, tensor_parallel_size: int
) -> None:
    """Build each engine replica on the configured number of GPUs."""
    processor = _build_processor(config, contract, tensor_parallel_size=tensor_parallel_size)
    assert processor.tensor_parallel_size == tensor_parallel_size


@pytest.mark.parametrize(
    ("configured_max_frames", "expected_frames", "source_frame_pixels"),
    [(9, 9, 1280 * 720), (769, 768, 1920 * 1080), (None, 768, 1920 * 1080)],
    ids=["configured", "qwen-cap", "delegated"],
)
def test_engine_reservations_use_configured_source_pixels(
    config: ResolvedVideoTaskAnnotateConfig,
    contract: TaskAnnotationContract,
    configured_max_frames: int | None,
    expected_frames: int,
    source_frame_pixels: int,
) -> None:
    """Size an inference batch for the configured RGB frame area up to the Qwen loader cap."""
    settings = {"max_frames": configured_max_frames}
    if configured_max_frames is None:
        settings.update(fps=None, min_frames=None)
    video = contract.video.model_copy(update=settings)
    execution = config.execution.model_copy(update={"source_frame_pixels": source_frame_pixels})
    config = config.model_copy(update={"video": video, "execution": execution})
    contract = resolve_contract(config)
    processor = _build_processor(config, contract, tensor_parallel_size=1)

    assert processor.batch_size == 3
    assert processor.stage_memory == VllmStageMemory.for_decoded_media(
        media_bytes_per_row=expected_frames * source_frame_pixels * 3, batch_size=3
    )
