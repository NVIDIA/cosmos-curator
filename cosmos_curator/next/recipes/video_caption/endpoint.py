# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only remote OpenAI-compatible multimodal chat-completions captioning for ``video-caption``.

Streams validated clip MP4 data URLs from ``fetch_media_batch`` into a bounded
CPU actor pool (0 GPUs) that issues concurrent async HTTP POSTs to an
OpenAI-compatible ``/chat/completions`` endpoint (such as NIM). Transient
throttling and outages are retried with exponential backoff and ``Retry-After``
support and fail the phase if exhausted, preserving Curator Next checkpoint
resume semantics.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Final

import aiohttp
import pyarrow as pa
import ray

from cosmos_curator.core.utils import environment
from cosmos_curator.core.utils.config.config import resolve_config_file_path
from cosmos_curator.next.core.ray_autoscaling import actor_pool_ceiling
from cosmos_curator.next.inference.chat_completions import (
    ChatSession,
    EndpointInferenceError,
    EndpointRequestError,
    RetryableResponseError,
    parse_chat_completion,
    post_chat_completion,
    video_chat_payload,
)
from cosmos_curator.next.recipes.video_caption.config import EndpointVideoCaptionExecutionConfig
from cosmos_curator.next.recipes.video_caption.contracts import (
    EndpointCaptionOutcome,
    EndpointCaptionSpec,
    build_endpoint_terminal_result_row,
)
from cosmos_curator.next.recipes.video_caption.inference import MediaColumns, fetch_media_batch

_MEDIA_FETCH_RESOURCES: Final = {environment.CURATOR_IO_RESOURCE_NAME: 1.0}
_HTTP_PAYLOAD_TOO_LARGE: Final = 413


class EndpointResponseError(EndpointInferenceError):
    """Non-retryable semantic response failure (for example empty output after max_tokens)."""


def build_chat_completions_payload(spec: EndpointCaptionSpec, *, video_data_url: str) -> dict[str, Any]:
    """Build one OpenAI-compatible multimodal chat-completions JSON request body."""
    return video_chat_payload(
        model=spec.model_id, prompt=spec.prompt, video_data_url=video_data_url, sampling=spec.normalized_sampling()
    )


def parse_chat_completions_response(body: object) -> EndpointCaptionOutcome:
    """Normalize an OpenAI-compatible HTTP 200 chat-completions payload into a terminal outcome."""
    choice = parse_chat_completion(body)
    if choice.finish_reason == "content_filter" or choice.refusal is not None:
        detail = choice.refusal or "Endpoint blocked clip generation (finish_reason='content_filter')"
        return EndpointCaptionOutcome(
            caption=None,
            status="error",
            response_model_id=choice.response_model_id,
            finish_reason=choice.finish_reason,
            prompt_token_count=choice.prompt_token_count,
            generated_token_count=choice.generated_token_count,
            error_type="ContentFilterError",
            error_message=detail,
        )

    if not choice.text:
        if choice.finish_reason == "length":
            msg = (
                "Endpoint reached max_tokens (finish_reason='length') with empty caption content; "
                "increase model.sampling.max_tokens or disable thinking via model.sampling.reasoning_effort "
                "or model.sampling.extra_body"
            )
            raise EndpointResponseError(msg)
        msg = "Endpoint returned empty caption content"
        raise RetryableResponseError(msg)

    return EndpointCaptionOutcome(
        caption=choice.text,
        status="truncated" if choice.finish_reason == "length" else "success",
        response_model_id=choice.response_model_id,
        finish_reason=choice.finish_reason,
        prompt_token_count=choice.prompt_token_count,
        generated_token_count=choice.generated_token_count,
    )


async def request_clip_caption(  # noqa: PLR0913 -- explicit HTTP request, retry, and test hooks
    session: aiohttp.ClientSession,
    *,
    url: str,
    headers: Mapping[str, str],
    spec: EndpointCaptionSpec,
    clip_id: str,
    video_data_url: str,
    max_attempts: int,
    initial_backoff_s: float,
    max_backoff_s: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> EndpointCaptionOutcome:
    """Issue one clip's chat-completions request with bounded transient retries."""
    try:
        return await post_chat_completion(
            session,
            url=url,
            headers=headers,
            clip_id=clip_id,
            payload=build_chat_completions_payload(spec, video_data_url=video_data_url),
            parse_response=parse_chat_completions_response,
            max_attempts=max_attempts,
            initial_backoff_s=initial_backoff_s,
            max_backoff_s=max_backoff_s,
            sleep=sleep,
        )
    except EndpointRequestError as exc:
        if exc.status != _HTTP_PAYLOAD_TOO_LARGE:
            raise
        return EndpointCaptionOutcome(
            caption=None,
            status="error",
            error_type="PayloadTooLargeError",
            error_message="HTTP 413 Payload Too Large",
        )


class EndpointCaptionActor:
    """Stateful CPU actor driving bounded concurrent HTTP requests against one endpoint profile.

    Resolves endpoint credentials locally inside each actor incarnation so
    neither secrets nor endpoint URLs are pickled into Ray task graphs.
    """

    def __init__(
        self,
        *,
        spec: EndpointCaptionSpec,
        digest: str,
        execution: EndpointVideoCaptionExecutionConfig,
        result_schema: pa.Schema,
    ) -> None:
        """Resolve runtime endpoint credentials and prepare the actor's async runner."""
        self._spec = spec
        self._digest = digest
        self._execution = execution
        self._result_schema = result_schema
        self._client = ChatSession(
            execution.endpoint_profile,
            max_concurrent_requests=execution.max_concurrent_requests,
            request_timeout_s=execution.request_timeout_s,
            connect_timeout_s=execution.connect_timeout_s,
        )

    async def _caption_row(self, row: dict[str, Any], session: aiohttp.ClientSession) -> dict[str, Any]:
        video_data_url = row.pop("video_data_url", None)
        download_error_type = row.get("download_error_type")
        if download_error_type is not None:
            outcome = EndpointCaptionOutcome(
                caption=None,
                status="error",
                error_type=str(download_error_type),
                error_message=str(row.get("download_error_message") or download_error_type),
            )
        else:
            if not isinstance(video_data_url, str):
                msg = "Successful media fetch must provide a video_data_url string"
                raise TypeError(msg)
            outcome = await request_clip_caption(
                session,
                url=self._client.url,
                headers=self._client.headers,
                spec=self._spec,
                clip_id=str(row["clip_id"]),
                video_data_url=video_data_url,
                max_attempts=self._execution.max_request_attempts,
                initial_backoff_s=self._execution.retry_initial_backoff_s,
                max_backoff_s=self._execution.retry_max_backoff_s,
            )
        return build_endpoint_terminal_result_row(row, spec=self._spec, digest=self._digest, outcome=outcome)

    def __call__(self, batch: pa.Table) -> pa.Table:
        """Caption one Arrow batch of fetched clips and return canonical terminal rows."""
        terminal_rows = self._client.run_batch(batch.to_pylist(), self._caption_row)
        return pa.Table.from_pylist(terminal_rows, schema=self._result_schema)

    def close(self) -> None:
        """Release this worker's HTTP session and event loop."""
        self._client.close()


def caption_rows_via_endpoint(  # noqa: PLR0913 -- explicit plan inputs keep execution visible
    rows: ray.data.Dataset,
    *,
    spec: EndpointCaptionSpec,
    digest: str,
    execution: EndpointVideoCaptionExecutionConfig,
    result_schema: pa.Schema,
    max_rows: int,
) -> ray.data.Dataset:
    """Fetch clip MP4s and caption them via CPU endpoint-client actors (0 GPUs)."""
    # A running Ray job can still point at a previous config, even after the driver clears its override.
    config_file = resolve_config_file_path()
    if config_file is None:
        msg = "Endpoint captioning requires a runtime cosmos-curator config file"
        raise FileNotFoundError(msg)
    actor_env_vars = {environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR: str(config_file.absolute())}

    autoscaling = rows.context.autoscaling_config
    autoscaling.actor_pool_util_upscaling_threshold = 1.0
    autoscaling.actor_pool_max_upscaling_delta = None

    media_compute = (
        None if execution.media_concurrency == "auto" else ray.data.TaskPoolStrategy(size=execution.media_concurrency)
    )
    rows = rows.repartition(target_num_rows_per_block=execution.lance_read_batch_size, strict=True)
    fetched = rows.map_batches(
        fetch_media_batch,  # type: ignore[arg-type]
        batch_format="pyarrow",
        batch_size=execution.media_batch_size,
        fn_kwargs={
            "media": MediaColumns(uri="clip_uri", size="clip_size_bytes"),
            "storage_profile": execution.storage_profile,
            "attempts": execution.media_attempts,
        },
        num_cpus=execution.media_cpus,
        resources=_MEDIA_FETCH_RESOURCES,
        compute=media_compute,
    )
    ceiling = actor_pool_ceiling(
        execution.inference_concurrency,
        rows=max_rows,
        batch_size=execution.inference_batch_size,
    )
    # One block per actor call bounds in-flight base64 MP4 memory per actor,
    # lets late-joining CPU workers claim queued blocks, and bounds replay on
    # actor loss.
    batches = fetched.repartition(target_num_rows_per_block=execution.inference_batch_size, strict=True)
    return batches.map_batches(
        EndpointCaptionActor,
        batch_format="pyarrow",
        batch_size=execution.inference_batch_size,
        fn_constructor_kwargs={
            "spec": spec,
            "digest": digest,
            "execution": execution,
            "result_schema": result_schema,
        },
        num_cpus=execution.inference_cpus,
        runtime_env={"env_vars": actor_env_vars},
        compute=ray.data.ActorPoolStrategy(
            min_size=1,
            max_size=ceiling,
            max_concurrent_calls_per_actor=1,
        ),
    )
