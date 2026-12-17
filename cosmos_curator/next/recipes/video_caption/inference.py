# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caption complete MP4s with Ray Data LLM: exact media fetch, vLLM, and terminal rows.

``caption_rows`` is the processing plan between a recipe's read and its durable
write. Video-caption and multimodal-caption run it inside shared enrichment's
checkpoint scope. A ``CaptionRequest`` names each row's media, the identity carried
into terminal rows, and how to build them.
"""

import base64
import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Final, Literal, Protocol

import pyarrow as pa
import ray

from cosmos_curator.core.utils import environment
from cosmos_curator.core.utils.pixi_runtime_envs import ray_data_gpu_runtime_env
from cosmos_curator.next.core.lance_datasource import optional_row_address
from cosmos_curator.next.core.ray_autoscaling import GpuStageBudget, configure_model_actor_autoscaling
from cosmos_curator.next.inference.vllm import (
    VllmProcessorConfig,
    VllmStageMemory,
    build_vllm_transform,
    replica_range,
)
from cosmos_curator.next.recipes.video_caption.contracts import (
    DEFAULT_PROMPT,
    VIDEO_NUM_FRAMES,
    CaptionInferenceBindings,
    resolved_max_output_tokens,
    resolved_sampling_params,
)
from cosmos_curator.next.utils.media_reader import MediaObjectError, MediaObjectReader

_BYTES_PER_GIB = 1024**3
# Per-actor reservations for the stages that hold decoded video: preparation
# decodes it, and the chat-template and tokenizer stages forward it to vLLM.
_PREPARE_MULTIMODAL_MEMORY_BYTES = 24 * _BYTES_PER_GIB
_FORWARDED_MEDIA_MEMORY_BYTES = 16 * _BYTES_PER_GIB
_MEDIA_FETCH_RESOURCES = {environment.CURATOR_IO_RESOURCE_NAME: 1.0}
# Non-empty sentinel used in Ray Data LLM's __inference_error__ slot so non-clip rows
# (clip_id is None) bypass multimodal preparation, vLLM, and postprocess untouched.
_SKIP_NON_CLIP_SENTINEL: Final = "__curator_skip_non_clip__"


TerminalRowBuilder = Callable[..., dict[str, Any]]


class ContextStage(Protocol):
    """Post-fetch context enrichment used by the shared caption plan."""

    def __call__(
        self,
        batch: pa.Table,
        *,
        storage_profile: str,
        attempts: int,
    ) -> pa.Table:
        """Append transient prompt context and declared small result values."""
        ...


class CaptionExecution(Protocol):
    """Media and inference settings the caption plan reads, excluded from caption identity.

    Recipes pass their resolved execution config; ``max_model_len`` is the one
    setting that, when set, also enters the caption contract.
    """

    @property
    def storage_profile(self) -> str:
        """Name the storage credentials for media reads."""
        ...

    @property
    def inference_concurrency(self) -> int | Literal["auto"]:
        """Cap vLLM replicas, or let Ray scale them with work and live GPUs."""
        ...

    @property
    def inference_batch_size(self) -> int:
        """Rows per exact vLLM batch."""
        ...

    @property
    def max_concurrent_batches(self) -> int:
        """Concurrent batch calls per vLLM replica."""
        ...

    @property
    def tensor_parallel_size(self) -> int:
        """GPUs per replica across tensor parallelism."""
        ...

    @property
    def pipeline_parallel_size(self) -> int:
        """GPUs per replica across pipeline parallelism."""
        ...

    @property
    def max_num_batched_tokens(self) -> int | None:
        """Token budget per engine step, or the backend default."""
        ...

    @property
    def gpu_memory_utilization(self) -> float | None:
        """Fraction of GPU memory available to vLLM, or the backend default."""
        ...

    @property
    def max_model_len(self) -> int | None:
        """Longest request the engine accepts, or vLLM's default."""
        ...

    @property
    def lance_read_batch_size(self) -> int:
        """Rows per media-fetch task, which recipes also use as their Lance scanner batch size."""
        ...

    @property
    def media_concurrency(self) -> int | Literal["auto"]:
        """Cap concurrent media-fetch tasks, or let Ray scale them within IO slots."""
        ...

    @property
    def media_batch_size(self) -> int:
        """Rows per media-fetch call."""
        ...

    @property
    def media_cpus(self) -> float:
        """CPUs reserved by each media-fetch task."""
        ...

    @property
    def media_attempts(self) -> int:
        """Attempts for transient media storage failures."""
        ...


@dataclass(frozen=True)
class MediaColumns:
    """Input columns naming each row's complete media object and the bytes it must have."""

    uri: str
    size: str
    sha256: str | None = None


@dataclass(frozen=True)
class CaptionRequest:
    """One recipe's caption media, request, and terminal rows, independent of its reads and writes.

    Input rows carry optional physical row addresses (``fragment_id``,
    ``row_offset``), the ``identity_columns`` that reach ``build_terminal_row``,
    and either ``media`` storage columns (fetched via ``fetch_media_batch``) or
    ``media=None`` to consume in-memory ``clip_bytes`` directly inside
    ``caption_llm_preprocess``. An optional ``context_stage`` renders a per-row
    prompt and may add the declared ``carried_result_columns``. Terminal rows
    use ``result_schema``.
    """

    media: MediaColumns | None
    identity_columns: tuple[str, ...]
    prompt_template: str
    build_terminal_row: TerminalRowBuilder
    result_schema: pa.Schema
    inference: CaptionInferenceBindings = field(default_factory=CaptionInferenceBindings)
    context_stage: ContextStage | None = None
    carried_result_columns: tuple[str, ...] = ()


class ItemMediaError(RuntimeError):
    """A deterministic failure scoped to one media item."""


def fetch_media_batch(
    batch: pa.Table,
    *,
    media: MediaColumns,
    storage_profile: str,
    attempts: int,
) -> pa.Table:
    """Fetch exact MP4 bytes, validate configured evidence, and emit data URLs."""
    rows = []
    fetched_schema = pa.schema(
        [
            *batch.schema,
            pa.field("video_data_url", pa.large_string()),
            pa.field("download_error_type", pa.string()),
            pa.field("download_error_message", pa.large_string()),
        ]
    )
    for row in batch.to_pylist():
        try:
            expected_sha256 = None if media.sha256 is None else str(row[media.sha256])
            payload = read_and_validate_media(
                str(row[media.uri]),
                storage_profile=storage_profile,
                attempts=attempts,
                expected_size=int(row[media.size]),
                expected_sha256=expected_sha256,
            )
        except ItemMediaError as exc:
            rows.append(
                row
                | {
                    "video_data_url": None,
                    "download_error_type": type(exc).__name__.removeprefix("_"),
                    "download_error_message": str(exc),
                }
            )
            continue
        encoded = base64.b64encode(payload).decode("ascii")
        rows.append(
            row
            | {
                "video_data_url": f"data:video/mp4;base64,{encoded}",
                "download_error_type": None,
                "download_error_message": None,
            }
        )
    return pa.Table.from_pylist(rows, schema=fetched_schema)


def caption_llm_preprocess(
    row: dict[str, Any],
    *,
    assistant_prefill: str | None = None,
    prompt_template: str = DEFAULT_PROMPT,
    request_mm_processor_kwargs: Mapping[str, Any],
    sampling_params: Mapping[str, float | int],
) -> dict[str, Any]:
    """Create one model's chat turn, or mark non-clip and download-error rows to bypass LLM stages."""
    # Ray's processor keeps every top-level input value through its internal
    # stages. Pop media payloads on every row (including non-clip and error rows)
    # so raw bytes or data URLs never ride past multimodal preparation.
    video_data_url = row.pop("video_data_url", None)
    clip_bytes = row.pop("clip_bytes", None)
    rendered_prompt = row.pop("rendered_prompt", None)
    # When Ray combines blocks, a missing sampling struct promotes integer parameters
    # such as top_k to floats in the NumPy batch. vLLM rejects those requests.
    request: dict[str, Any] = {"sampling_params": copy.deepcopy(dict(sampling_params))}
    if "clip_id" in row and row["clip_id"] is None:
        request["__inference_error__"] = _SKIP_NON_CLIP_SENTINEL
        return request
    if row.get("download_error_type") is not None:
        request["__inference_error__"] = f"{row['download_error_type']}: {row['download_error_message']}"
        return request
    if video_data_url is None and clip_bytes is not None:
        if not isinstance(clip_bytes, (bytes, bytearray, memoryview)):
            msg = f"In-memory clip_bytes must be bytes-like, got {type(clip_bytes).__name__}"
            raise TypeError(msg)
        if not clip_bytes:
            msg = "In-memory clip_bytes must be non-empty"
            raise ValueError(msg)
        encoded = base64.b64encode(clip_bytes).decode("ascii")
        video_data_url = f"data:video/mp4;base64,{encoded}"
    if not isinstance(video_data_url, str):
        msg = "Successful media fetch must provide a video_data_url string or in-memory clip_bytes"
        raise TypeError(msg)
    prompt = prompt_template if rendered_prompt is None else rendered_prompt
    if not isinstance(prompt, str):
        msg = "Rendered caption prompt must be a string or null"
        raise TypeError(msg)
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": video_data_url}},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if assistant_prefill is not None:
        messages.append({"role": "assistant", "content": assistant_prefill})
    # Arrow fills missing fields with None in mixed batches. Ray skips every value other than "".
    request["__inference_error__"] = ""
    request["messages"] = messages
    # Ray's multimodal stage has already decoded and sampled the video. Qwen
    # requires its bound flag to avoid treating those prepared frames as raw video.
    if request_mm_processor_kwargs:
        request["mm_processor_kwargs"] = copy.deepcopy(dict(request_mm_processor_kwargs))
    return request


def caption_llm_postprocess(
    row: dict[str, Any],
    *,
    staged_binding_columns: tuple[str, ...],
    carried_result_columns: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Keep only small inference values and optional physical identity after success."""
    return {
        **optional_row_address(row),
        **{name: row[name] for name in staged_binding_columns},
        **{name: row[name] for name in carried_result_columns},
        "caption_text": row["generated_text"],
        "prompt_token_count": row.get("num_input_tokens"),
        "generated_token_count": row.get("num_generated_tokens"),
    }


def canonicalize_llm_batch(
    batch: pa.Table,
    *,
    request: CaptionRequest,
) -> pa.Table:
    """Convert Ray LLM success, error, and non-clip shapes into the request's exact terminal schema."""
    max_output_tokens = resolved_max_output_tokens(request.inference)
    passthrough_columns = set(request.result_schema.names) & {
        *request.identity_columns,
        *request.carried_result_columns,
    }
    rows = []
    for raw in batch.to_pylist():
        error_message = str(raw.get("__inference_error__") or "")
        if error_message or ("clip_id" in raw and raw["clip_id"] is None):
            error_type = raw.get("download_error_type")
            if not error_type:
                prefix, separator, _ = error_message.partition(":")
                error_type = prefix if separator and prefix else "InferenceError"
            built = request.build_terminal_row(
                raw,
                caption=None,
                status="error",
                prompt_token_count=None,
                generated_token_count=None,
                error_type=str(error_type),
                error_message=error_message,
            )
        else:
            caption_text = raw.get("caption_text")
            if not isinstance(caption_text, str):
                msg = "Successful Ray LLM output must contain string caption_text"
                raise TypeError(msg)
            prompt_tokens = _optional_int(raw.get("prompt_token_count"))
            generated_tokens = _optional_int(raw.get("generated_token_count"))
            status = (
                "truncated" if generated_tokens is not None and generated_tokens >= max_output_tokens else "success"
            )
            built = request.build_terminal_row(
                raw,
                caption=caption_text,
                status=status,
                prompt_token_count=prompt_tokens,
                generated_token_count=generated_tokens,
                error_type=None,
                error_message=None,
            )
        for name in passthrough_columns:
            if name not in built:
                built[name] = raw[name]
        missing = [name for name in request.result_schema.names if name not in built]
        if missing:
            cols = ", ".join(missing)
            msg = (
                f"Canonical caption row is missing result_schema column(s): {cols} "
                "(declare passthrough columns in carried_result_columns)"
            )
            raise ValueError(msg)
        rows.append(built)
    return pa.Table.from_pylist(rows, schema=request.result_schema)


def caption_rows(  # noqa: PLR0913 -- plan inputs and optional stage budget
    rows: ray.data.Dataset,
    request: CaptionRequest,
    execution: CaptionExecution,
    model_dir: Path,
    *,
    max_rows: int | None,
    gpu_budget: GpuStageBudget | None = None,
) -> ray.data.Dataset:
    """Fetch each row's media, caption it with vLLM, and return terminal rows in ``request.result_schema``.

    Each media-fetch task takes ``execution.lance_read_batch_size`` rows.
    For shared plans, pass this stage's ``gpu_budget`` from ``allocate_gpu_budgets``.
    Standalone plans size the startup pool from the cluster's free GPUs.
    When upstream fan-out makes the row count unknown, pass ``max_rows=None`` with
    a finite ``gpu_budget.max_gpus`` or integer ``execution.inference_concurrency``.

    Replica sizing runs before the plan's autoscaling settings change. Deterministic
    per-item media failures become terminal error rows. Shared storage, multimodal
    preparation, and inference failures raise.
    """
    gpus_per_replica = execution.tensor_parallel_size * execution.pipeline_parallel_size
    if gpu_budget is None:
        available_gpus = float(ray.available_resources().get("GPU", 0.0))  # type: ignore[no-untyped-call]
        max_gpus = None
    else:
        if gpu_budget.gpus_per_actor != gpus_per_replica:
            msg = (
                f"Stage {gpu_budget.name!r} budgets {gpu_budget.gpus_per_actor:g} GPUs per actor "
                f"but each caption replica requires {gpus_per_replica}"
            )
            raise ValueError(msg)
        available_gpus = gpu_budget.available_gpus
        max_gpus = gpu_budget.max_gpus
    concurrency = replica_range(
        execution.inference_concurrency,
        rows=max_rows,
        batch_size=execution.inference_batch_size,
        gpus_per_replica=gpus_per_replica,
        available_gpus=available_gpus,
        max_gpus=max_gpus,
    )
    configure_model_actor_autoscaling(rows.context)
    media_compute = None
    if request.media is not None or request.context_stage is not None:
        media_compute = (
            None
            if execution.media_concurrency == "auto"
            else ray.data.TaskPoolStrategy(size=execution.media_concurrency)
        )
    if request.media is None:
        fetched = rows
    else:
        # Ray merges each read task's scanner batches into one block and sizes read tasks from the
        # CPUs present when the plan starts. Fixed blocks keep fetch tasks the same size regardless,
        # including the rows a resume leaves after checkpoint filtering.
        rows = rows.repartition(target_num_rows_per_block=execution.lance_read_batch_size, strict=True)
        # Ray accepts fn_kwargs for keyword-only batch UDFs; its public stub does not model that callable shape.
        fetched = rows.map_batches(
            fetch_media_batch,  # type: ignore[arg-type]
            batch_format="pyarrow",
            batch_size=execution.media_batch_size,
            fn_kwargs={
                "media": request.media,
                "storage_profile": execution.storage_profile,
                "attempts": execution.media_attempts,
            },
            num_cpus=execution.media_cpus,
            resources=_MEDIA_FETCH_RESOURCES,
            compute=media_compute,
        )
    if request.context_stage is not None:
        fetched = fetched.map_batches(
            request.context_stage,  # type: ignore[arg-type]
            batch_format="pyarrow",
            batch_size=execution.media_batch_size,
            fn_kwargs={"storage_profile": execution.storage_profile, "attempts": execution.media_attempts},
            num_cpus=execution.media_cpus,
            resources=_MEDIA_FETCH_RESOURCES,
            compute=media_compute,
        )
    processor = _build_llm_processor(
        execution,
        model_dir,
        request.identity_columns,
        inference_bindings=request.inference,
        prompt_template=request.prompt_template,
        carried_result_columns=request.carried_result_columns,
        concurrency=concurrency,
    )
    return processor(fetched).map_batches(
        canonicalize_llm_batch,  # type: ignore[arg-type]
        batch_format="pyarrow",
        batch_size=execution.inference_batch_size,
        fn_kwargs={"request": request},
        zero_copy_batch=True,
    )


def _build_llm_processor(  # noqa: PLR0913 -- construction inputs map to independent Ray settings
    config: CaptionExecution,
    model_dir: Path,
    staged_binding_columns: tuple[str, ...],
    *,
    inference_bindings: CaptionInferenceBindings,
    prompt_template: str = DEFAULT_PROMPT,
    carried_result_columns: tuple[str, ...] = (),
    concurrency: tuple[int, int],
) -> Callable[[ray.data.Dataset], ray.data.Dataset]:
    """Adapt this recipe's model bindings and tuning to the shared vLLM transform.

    The shared config validates the replica range, rejects typed fields in
    ``engine_kwargs``, and keeps preparation overrides off its shared model
    settings. The one conflict it cannot see is a binding's own media IO
    arguments, which this recipe's frame policy would silently replace.
    """
    sampling_params = resolved_sampling_params(inference_bindings)
    if "media_io_kwargs" in inference_bindings.engine_kwargs:
        msg = "Model inference bindings cannot override shared engine setting: media_io_kwargs"
        raise ValueError(msg)
    engine_kwargs = dict(inference_bindings.engine_kwargs)
    # A binding's context limit moves to the typed field, where an explicit
    # execution setting wins over it.
    max_model_len = engine_kwargs.pop("max_model_len", None)
    if config.max_model_len is not None:
        max_model_len = config.max_model_len
    if config.max_num_batched_tokens is not None:
        engine_kwargs["max_num_batched_tokens"] = config.max_num_batched_tokens
    if config.gpu_memory_utilization is not None:
        engine_kwargs["gpu_memory_utilization"] = config.gpu_memory_utilization
    engine_kwargs["media_io_kwargs"] = {"video": {"num_frames": VIDEO_NUM_FRAMES, "fps": inference_bindings.video_fps}}
    processor_config = VllmProcessorConfig(
        model=str(model_dir),
        max_model_len=max_model_len,
        tensor_parallel_size=config.tensor_parallel_size,
        pipeline_parallel_size=config.pipeline_parallel_size,
        batch_size=config.inference_batch_size,
        concurrency=concurrency,
        max_concurrent_batches=config.max_concurrent_batches,
        runtime_env=ray_data_gpu_runtime_env("default"),
        prepare_multimodal=True,
        stage_memory=VllmStageMemory(
            preparation=_PREPARE_MULTIMODAL_MEMORY_BYTES,
            forwarding=_FORWARDED_MEDIA_MEMORY_BYTES,
        ),
        prepare_model_config_kwargs=dict(inference_bindings.prepare_model_config_kwargs),
        chat_template_kwargs=dict(inference_bindings.chat_template_kwargs),
        tokenize_in_engine=inference_bindings.tokenize_in_engine,
        exact_batches=True,
        engine_kwargs=engine_kwargs,
    )
    preprocess = partial(
        caption_llm_preprocess,
        assistant_prefill=inference_bindings.assistant_prefill,
        prompt_template=prompt_template,
        request_mm_processor_kwargs=inference_bindings.request_mm_processor_kwargs,
        sampling_params=sampling_params,
    )
    return build_vllm_transform(
        processor_config,
        preprocess=preprocess,
        postprocess=partial(
            caption_llm_postprocess,
            staged_binding_columns=staged_binding_columns,
            carried_result_columns=carried_result_columns,
        ),
    )


@lru_cache(maxsize=8)
def _media_reader(storage_profile: str, attempts: int) -> MediaObjectReader:
    return MediaObjectReader(storage_profile=storage_profile, max_attempts=attempts)


def read_and_validate_media(  # noqa: PLR0913 -- explicit media descriptor and transport settings
    uri: str,
    *,
    storage_profile: str,
    attempts: int,
    expected_size: int,
    expected_sha256: str | None = None,
    media_label: str = "MP4",
) -> bytes:
    """Read a verified object and map item failures to the caption result vocabulary."""
    # The limit comes from one item's descriptor, so an invalid size is an item failure.
    if expected_size <= 0:
        msg = f"{media_label}: recorded size must be positive, got {expected_size} bytes"
        raise ItemMediaError(msg)
    try:
        return _media_reader(storage_profile, attempts).read(
            uri, max_bytes=expected_size, expected_size=expected_size, expected_sha256=expected_sha256
        )
    except MediaObjectError as exc:
        msg = f"{media_label}: {exc}"
        raise ItemMediaError(msg) from exc


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    # Ray's NumPy detokenization batch promotes counts to floats when other rows bypass generation.
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"Ray LLM token counts must be integers or null, got {type(value).__name__}"
        raise TypeError(msg)
    return value
