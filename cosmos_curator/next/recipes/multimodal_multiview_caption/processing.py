# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Assemble one ordered multi-view request per episode on shared Ray/vLLM execution.

The input remains an intact episode and physical row address. Checkpoint filtering
precedes this plan; the shared enrichment writer owns durability and publication.
"""

import base64
import copy
from collections.abc import Callable, Mapping
from contextlib import closing
from functools import cache, lru_cache, partial
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow as pa
import ray
from loguru import logger

from cosmos_curator.core.utils import environment
from cosmos_curator.core.utils.pixi_runtime_envs import ray_data_gpu_runtime_env
from cosmos_curator.next.core.ray_autoscaling import configure_model_actor_autoscaling
from cosmos_curator.next.inference.vllm import VllmProcessorConfig, VllmStageMemory, build_vllm_transform, replica_range
from cosmos_curator.next.recipes.multimodal_alignment import seconds_to_ns
from cosmos_curator.next.recipes.multimodal_multiview_caption.adapter import (
    InputBudgetError,
    RgbFrames,
    UnsupportedVideoShapeError,
)
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import MultiviewCaptionExecutionConfig
from cosmos_curator.next.recipes.multimodal_multiview_caption.contracts import (
    VIEWS_FIELD,
    MultiViewContract,
    strict_token_count,
)
from cosmos_curator.next.recipes.multimodal_split.episode_views import prepare_episode_views
from cosmos_curator.next.recipes.multimodal_split.output_index import CameraIndexError
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.recipes.video_caption.contracts import resolved_sampling_params
from cosmos_curator.next.utils.media_reader import MediaObjectError, MediaObjectReader
from cosmos_curator.sensors.clock_config import build_clock_mappings
from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.decoders.cpu_video import MissingVideoFrameError
from cosmos_curator.sensors.exceptions import AlignmentError
from cosmos_curator.sensors.sampling.nearest import timestamp_distance_ns

PREPARED_SCHEMA = pa.schema(
    [
        pa.field("episode", pa.struct(EPISODE_SCHEMA), nullable=False),
        pa.field("fragment_id", pa.int64(), nullable=False),
        pa.field("row_offset", pa.int64(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        VIEWS_FIELD,
        pa.field("video_urls", pa.large_list(pa.field("item", pa.large_string(), nullable=False))),
        pa.field("prepared_token_count", pa.int64()),
        pa.field("failed_camera", pa.string()),
        pa.field("failed_stage", pa.string()),
        pa.field("error_type", pa.string()),
        pa.field("error_message", pa.large_string()),
    ]
)
_CARRIED_COLUMNS = tuple(name for name in PREPARED_SCHEMA.names if name != "video_urls")


class MissingCameraError(ValueError):
    """At least one required view is absent from this otherwise valid episode."""


@lru_cache(maxsize=4)
def _reader(storage_profile: str, attempts: int) -> MediaObjectReader:
    return MediaObjectReader(storage_profile=storage_profile, max_attempts=attempts)


def _failed(row: dict[str, Any], error: Exception, *, stage: str, camera_key: str | None) -> dict[str, Any]:
    return {
        **row,
        "video_urls": None,
        "failed_camera": camera_key,
        "failed_stage": stage,
        "error_type": type(error).__name__,
        "error_message": str(error) or type(error).__name__,
    }


def prepare_episode(  # noqa: C901, PLR0913, PLR0915 -- serial verified preparation with an episode-wide budget.
    source: dict[str, Any],
    *,
    contract: MultiViewContract,
    model_dir: str,
    storage_profile: str,
    attempts: int,
    resolve_clock_mappings: Callable[[], Mapping[str, ClockMapping]] | None = None,
) -> dict[str, Any]:
    """Verify/read one source at a time, retain resized samples, count, then encode.

    Only typed deterministic source/alignment/budget failures become terminal
    rows. Setup, transport, processor availability and OOM failures propagate.
    """
    episode = source["episode"]
    row = {
        **source,
        "views": contract.source_views(episode),
        "video_urls": None,
        "prepared_token_count": None,
        "failed_camera": None,
        "failed_stage": None,
        "error_type": None,
        "error_message": None,
    }
    adapter = contract.adapter
    missing = next((view["camera_key"] for view in row["views"] if view["media_sha256"] is None), None)
    if missing is not None:
        return _failed(
            row, MissingCameraError(f"Required camera {missing!r} is absent"), stage="selection", camera_key=missing
        )
    keys = tuple(camera.camera_key for camera in contract.context.cameras)
    mappings = (
        build_clock_mappings(contract.config.clock_mappings)
        if resolve_clock_mappings is None
        else resolve_clock_mappings()
    )
    videos: list[RgbFrames] = []
    request_rgb_bytes = 0
    camera_key: str | None = None
    stage = "input_budget"
    try:
        duration = episode["exclusive_end_ns"] - episode["start_ns"]
        adapter.check_window(duration, len(keys))
        with closing(
            prepare_episode_views(
                episode,
                keys,
                reader=_reader(storage_profile, attempts),
                video_fps=adapter.video_fps,
                max_delta_ns=seconds_to_ns(contract.context.camera_max_delta_s),
                storage_profile=storage_profile,
                classify_content_errors=True,
                clock_mappings={
                    camera.camera_key: mappings[camera.clock_mapping]
                    for camera in contract.context.cameras
                    if camera.clock_mapping is not None
                },
            )
        ) as prepared:
            for index, selected in enumerate(contract.context.cameras):
                camera_key = selected.camera_key
                # Advancing enters the next camera's index validation and sampling scope.
                stage = "preparation"
                view = next(prepared)
                frames: list[RgbFrames] = []
                sample_count = len(view.align_timestamps_ns)
                effective_count = adapter.effective_frame_count(sample_count)
                stage = "decode"
                with closing(view.frames()) as pixels:
                    for _, _, frame in pixels:
                        if not frames:
                            height, width = adapter.dimensions(*frame.shape[:2])
                            stage = "input_budget"
                            request_rgb_bytes += effective_count * height * width * 3
                            adapter.check_request_rgb_bytes(request_rgb_bytes)
                            stage = "decode"
                        frames.append(adapter.resize(frame, expected_dimensions=(height, width)))
                videos.append(np.stack(frames))
                del frames
                row["views"][index].update(
                    sample_count=sample_count,
                    effective_frame_count=effective_count,
                    max_residual_ns=int(
                        timestamp_distance_ns(view.sensor_timestamps_ns, view.align_timestamps_ns).max()
                    ),
                )
        camera_key = None
        stage = "processor"
        messages = contract.messages(episode, ["<prepared-video>"] * len(videos))
        tokens = adapter.count_tokens(model_dir, messages, videos)
        row["prepared_token_count"] = tokens
        stage = "input_budget"
        adapter.check_tokens(tokens)
        stage = "encoding"
        video_urls = []
        for selected, video in zip(contract.context.cameras, videos, strict=True):
            camera_key = selected.camera_key
            video_urls.append("data:video/mp4;base64," + base64.b64encode(adapter.encode(video)).decode("ascii"))
        row["video_urls"] = video_urls
    except av.codec.codec.UnknownCodecError:
        raise
    except (av.error.InvalidDataError, av.error.EOFError, MissingVideoFrameError) as exc:
        if stage not in {"preparation", "decode"}:
            raise
        return _failed(row, exc, stage="decode", camera_key=camera_key)
    except (
        MediaObjectError,
        CameraIndexError,
        AlignmentError,
        InputBudgetError,
        UnsupportedVideoShapeError,
    ) as exc:
        if isinstance(exc, MediaObjectError):
            stage = "media"
        elif isinstance(exc, CameraIndexError):
            stage = "index"
        elif isinstance(exc, AlignmentError):
            stage = "alignment"
        return _failed(row, exc, stage=stage, camera_key=camera_key)
    return row


def prepare_batch(
    batch: pa.Table, *, contract: MultiViewContract, model_dir: str, storage_profile: str, attempts: int
) -> pa.Table:
    """Prepare checkpoint-filtered episodes as bounded CPU/IO tasks."""
    resolve_mappings = cache(partial(build_clock_mappings, contract.config.clock_mappings))

    return pa.Table.from_pylist(
        [
            prepare_episode(
                row,
                contract=contract,
                model_dir=model_dir,
                storage_profile=storage_profile,
                attempts=attempts,
                resolve_clock_mappings=resolve_mappings,
            )
            for row in batch.to_pylist()
        ],
        schema=PREPARED_SCHEMA,
    )


def preprocess(row: dict[str, Any], *, contract: MultiViewContract) -> dict[str, Any]:
    """Supply ordered camera videos and the adapter-owned processor policy."""
    video_urls = row.pop("video_urls", None)
    if row.get("error_type") is not None:
        return {"__inference_error__": f"{row['error_type']}: {row['error_message']}"}
    inference = contract.adapter.inference(len(contract.context.cameras))
    return {
        "__inference_error__": "",
        "messages": contract.messages(row["episode"], video_urls),
        "sampling_params": resolved_sampling_params(inference),
        "mm_processor_kwargs": copy.deepcopy(dict(inference.request_mm_processor_kwargs)),
    }


def postprocess(row: dict[str, Any]) -> dict[str, Any]:
    """Drop media and retain the source-bound preparation evidence after inference."""
    return {
        **{name: row[name] for name in _CARRIED_COLUMNS},
        "caption_text": row["generated_text"],
        "prompt_token_count": row.get("num_input_tokens"),
        "generated_token_count": row.get("num_generated_tokens"),
    }


def canonicalize_batch(batch: pa.Table, *, contract: MultiViewContract, result_schema: pa.Schema) -> pa.Table:
    """Project only canonical episode terminal results for shared enrichment."""
    rows = []
    for row in batch.to_pylist():
        if row.get("__inference_error__"):
            if not row.get("error_type"):
                msg = "Unclassified shared inference error must abort the attempt"
                raise RuntimeError(msg)
            terminal = contract.build_terminal_row(row, caption=None, status="error")
        else:
            prompt_count = strict_token_count(row.get("prompt_token_count"), "prompt_token_count")
            generated_count = strict_token_count(row.get("generated_token_count"), "generated_token_count")
            prepared_count = row["prepared_token_count"]
            if prompt_count is not None and prompt_count != prepared_count:
                logger.warning(
                    "Multi-view token count mismatch for {}: prepared={} engine={}",
                    row["episode_id"],
                    prepared_count,
                    prompt_count,
                )
            status = (
                "truncated"
                if generated_count is not None and generated_count >= contract.adapter.max_output_tokens
                else "success"
            )
            terminal = contract.build_terminal_row(
                row,
                caption=row["caption_text"],
                status=status,
                prompt_token_count=prompt_count,
                generated_token_count=generated_count,
            )
        rows.append(terminal)
    return pa.Table.from_pylist(rows, schema=result_schema)


def caption_views(  # noqa: PLR0913 -- shared execution plus explicit source and result bounds.
    rows: ray.data.Dataset,
    *,
    contract: MultiViewContract,
    execution: MultiviewCaptionExecutionConfig,
    model_dir: Path,
    max_rows: int,
    result_schema: pa.Schema,
) -> ray.data.Dataset:
    """Compose recipe preparation with shared autoscaled vLLM and canonical projection."""
    configure_model_actor_autoscaling(rows.context)
    media_compute = (
        None if execution.media_concurrency == "auto" else ray.data.TaskPoolStrategy(size=execution.media_concurrency)
    )
    memory = VllmStageMemory.for_decoded_media(
        media_bytes_per_row=contract.adapter.max_request_rgb_bytes, batch_size=execution.inference_batch_size
    )
    media_memory = VllmStageMemory.for_decoded_media(
        media_bytes_per_row=contract.adapter.max_request_rgb_bytes, batch_size=execution.media_batch_size
    )
    prepared = rows.repartition(target_num_rows_per_block=execution.media_batch_size, strict=True).map_batches(
        prepare_batch,  # type: ignore[arg-type]
        batch_format="pyarrow",
        batch_size=execution.media_batch_size,
        fn_kwargs={
            "contract": contract,
            "model_dir": str(model_dir),
            "storage_profile": execution.storage_profile,
            "attempts": execution.media_attempts,
        },
        num_cpus=execution.media_cpus,
        resources={environment.CURATOR_IO_RESOURCE_NAME: 1.0},
        memory=media_memory.preparation,
        compute=media_compute,
    )
    inference = contract.adapter.inference(len(contract.context.cameras))
    engine_kwargs = copy.deepcopy(dict(inference.engine_kwargs))
    max_model_len = engine_kwargs.pop("max_model_len")
    concurrency = replica_range(
        execution.inference_concurrency,
        rows=max_rows,
        batch_size=execution.inference_batch_size,
        gpus_per_replica=execution.tensor_parallel_size * execution.pipeline_parallel_size,
        available_gpus=float(ray.available_resources().get("GPU", 0.0)),  # type: ignore[no-untyped-call]
    )
    processor = build_vllm_transform(
        VllmProcessorConfig(
            model=str(model_dir),
            max_model_len=max_model_len,
            tensor_parallel_size=execution.tensor_parallel_size,
            pipeline_parallel_size=execution.pipeline_parallel_size,
            concurrency=concurrency,
            batch_size=execution.inference_batch_size,
            max_concurrent_batches=execution.max_concurrent_batches,
            prepare_multimodal=True,
            stage_memory=memory,
            prepare_multimodal_content_format="openai",
            prepare_model_config_kwargs=dict(inference.prepare_model_config_kwargs),
            chat_template_kwargs=dict(inference.chat_template_kwargs),
            tokenize_in_engine=inference.tokenize_in_engine,
            engine_kwargs=engine_kwargs,
            runtime_env=ray_data_gpu_runtime_env(
                "default",
                {"VLLM_MAX_MEDIA_PREPROCESSING_BYTES": str(contract.adapter.vllm_max_media_preprocessing_bytes)},
            ),
            exact_batches=True,
        ),
        preprocess=partial(preprocess, contract=contract),
        postprocess=postprocess,
    )
    return processor(prepared).map_batches(
        canonicalize_batch,  # type: ignore[arg-type]
        batch_format="pyarrow",
        batch_size=execution.inference_batch_size,
        fn_kwargs={"contract": contract, "result_schema": result_schema},
        zero_copy_batch=True,
    )
