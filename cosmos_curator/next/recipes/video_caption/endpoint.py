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
import contextlib
import datetime
import email.utils
import json
import math
import random
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Final
from urllib.parse import urlsplit

import aiohttp
import pyarrow as pa
import ray
from loguru import logger

from cosmos_curator.core.utils import environment
from cosmos_curator.core.utils.config.config import resolve_config_file_path, resolve_endpoint_profile
from cosmos_curator.next.core.ray_autoscaling import actor_pool_ceiling
from cosmos_curator.next.recipes.video_caption.config import EndpointVideoCaptionExecutionConfig
from cosmos_curator.next.recipes.video_caption.contracts import (
    EndpointCaptionOutcome,
    EndpointCaptionSpec,
    build_endpoint_terminal_result_row,
)
from cosmos_curator.next.recipes.video_caption.inference import MediaColumns, fetch_media_batch

_MEDIA_FETCH_RESOURCES: Final = {environment.CURATOR_IO_RESOURCE_NAME: 1.0}
_TRANSIENT_HTTP_STATUSES: Final = frozenset({408, 429, *range(500, 600)})
_AUTH_OR_ROUTING_HTTP_STATUSES: Final = frozenset({401, 403, 404})
_HTTP_OK: Final = 200
_HTTP_PAYLOAD_TOO_LARGE: Final = 413


# Exception names deliberately avoid Ray Data's ``_MAP_RETRY_PATTERNS``
# substrings (``OSError``, ``ConnectionError``, ``TimeoutError``, etc.) so
# Ray does not multiply client retry budgets on top of ``max_request_attempts``.
class EndpointInferenceError(RuntimeError):
    """Base phase-failing error for remote OpenAI-compatible endpoint inference."""


class EndpointConfigurationError(EndpointInferenceError):
    """Non-retryable authentication, authorization, or routing failure (HTTP 401/403/404)."""


class EndpointRequestError(EndpointInferenceError):
    """Non-retryable client request rejection (for example HTTP 400 or 422)."""


class EndpointResponseError(EndpointInferenceError):
    """Non-retryable semantic response failure (for example empty output after max_tokens)."""


class EndpointTransientError(EndpointInferenceError):
    """Transient endpoint fault that exhausted the configured retry budget."""


class _RetryableResponseError(RuntimeError):
    """Transient HTTP status or malformed response with a safe diagnostic for Ray."""


def chat_completions_url(base_url: str) -> str:
    """Return the OpenAI-compatible ``/chat/completions`` URL for one base URL."""
    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return parsed._replace(path=path).geturl()


def build_chat_completions_payload(spec: EndpointCaptionSpec, *, video_data_url: str) -> dict[str, Any]:
    """Build one OpenAI-compatible multimodal chat-completions JSON request body."""
    sampling = spec.normalized_sampling()
    extra_body = sampling.pop("extra_body", {})
    return {
        "model": spec.model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": video_data_url}},
                    {"type": "text", "text": spec.prompt},
                ],
            }
        ],
        **sampling,
        **extra_body,
    }


def parse_retry_after_seconds(header_value: str | None, *, now: float | None = None) -> float | None:
    """Parse an HTTP ``Retry-After`` header (delta-seconds or HTTP-date) into non-negative seconds."""
    if header_value is None:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
    except ValueError:
        try:
            retry_at = email.utils.parsedate_to_datetime(stripped)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=datetime.UTC)
        current = time.time() if now is None else now
        return max(0.0, retry_at.timestamp() - current)
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def compute_retry_delay_s(
    *,
    attempt: int,
    initial_backoff_s: float,
    max_backoff_s: float,
    retry_after_s: float | None = None,
    jitter_factor: float | None = None,
) -> float:
    """Compute bounded exponential backoff with jitter, honoring ``Retry-After`` up to ``max_backoff_s``."""
    scale = 1 << min(max(0, attempt - 1), 60)
    base = min(max_backoff_s, initial_backoff_s * scale)
    factor = random.uniform(0.5, 1.0) if jitter_factor is None else jitter_factor  # noqa: S311 -- non-crypto retry jitter
    delay = float(base * factor)
    if retry_after_s is not None:
        return float(min(max_backoff_s, max(delay, retry_after_s)))
    return float(min(max_backoff_s, delay))


def parse_chat_completions_response(body: object) -> EndpointCaptionOutcome:
    """Normalize an OpenAI-compatible HTTP 200 chat-completions payload into a terminal outcome."""
    if not isinstance(body, Mapping):
        msg = f"Endpoint response JSON must be an object, got {type(body).__name__}"
        raise _RetryableResponseError(msg)
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        msg = "Endpoint response JSON contains no choices"
        raise _RetryableResponseError(msg)

    choice = choices[0]
    raw_model = body.get("model")
    response_model_id = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
    raw_finish = choice.get("finish_reason")
    finish_reason = raw_finish.strip() if isinstance(raw_finish, str) and raw_finish.strip() else None
    prompt_tokens, completion_tokens = _parse_usage_counts(body.get("usage"))

    # A filtered choice may omit the assistant message entirely.
    message = choice.get("message")
    refusal = message.get("refusal") if isinstance(message, Mapping) else None
    refusal_text = refusal.strip() if isinstance(refusal, str) and refusal.strip() else None
    if finish_reason == "content_filter" or refusal_text is not None:
        detail = refusal_text or "Endpoint blocked clip generation (finish_reason='content_filter')"
        return EndpointCaptionOutcome(
            caption=None,
            status="error",
            response_model_id=response_model_id,
            finish_reason=finish_reason,
            prompt_token_count=prompt_tokens,
            generated_token_count=completion_tokens,
            error_type="ContentFilterError",
            error_message=detail,
        )

    if not isinstance(message, Mapping):
        msg = "Endpoint response choice contains no message object"
        raise _RetryableResponseError(msg)
    text = _extract_message_text(message.get("content"))
    if not text:
        if finish_reason == "length":
            msg = (
                "Endpoint reached max_tokens (finish_reason='length') with empty caption content; "
                "increase model.sampling.max_tokens or disable thinking via model.sampling.reasoning_effort "
                "or model.sampling.extra_body"
            )
            raise EndpointResponseError(msg)
        msg = "Endpoint returned empty caption content"
        raise _RetryableResponseError(msg)

    return EndpointCaptionOutcome(
        caption=text,
        status="truncated" if finish_reason == "length" else "success",
        response_model_id=response_model_id,
        finish_reason=finish_reason,
        prompt_token_count=prompt_tokens,
        generated_token_count=completion_tokens,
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
    payload_bytes = json.dumps(
        build_chat_completions_payload(spec, video_data_url=video_data_url),
        allow_nan=False,
    ).encode("utf-8")

    for attempt in range(1, max_attempts + 1):
        retry_after = None
        try:
            # A 307 or 308 redirect could replay the complete clip to another server.
            async with session.post(url, data=payload_bytes, headers=headers, allow_redirects=False) as response:
                status = response.status
                if status == _HTTP_OK:
                    return parse_chat_completions_response(await response.json(content_type=None))
                # Proxy error bodies can contain arbitrary bytes or sensitive upstream diagnostics.
                retry_after = response.headers.get("Retry-After")
                return _handle_http_error(status, clip_id=clip_id)
        except (aiohttp.ClientError, OSError, _RetryableResponseError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            reason = _format_transient_reason(exc)
            if attempt >= max_attempts:
                logger.error(
                    "Endpoint caption request for clip {} exhausted {} attempt(s): {}: {}",
                    clip_id,
                    max_attempts,
                    type(exc).__name__,
                    reason,
                )
                msg = f"Endpoint caption request for clip {clip_id!r} failed after {max_attempts} attempt(s): {reason}"
                raise EndpointTransientError(msg) from None
            delay = compute_retry_delay_s(
                attempt=attempt,
                initial_backoff_s=initial_backoff_s,
                max_backoff_s=max_backoff_s,
                retry_after_s=parse_retry_after_seconds(retry_after),
            )
            logger.warning(
                "Transient endpoint error for clip {} (attempt {}/{}): {}: {}; retrying in {:.2f}s",
                clip_id,
                attempt,
                max_attempts,
                type(exc).__name__,
                reason,
                delay,
            )
            await sleep(delay)

    msg = f"Endpoint caption retry loop exited unexpectedly for clip {clip_id!r}"
    raise EndpointTransientError(msg)


def _handle_http_error(status: int, *, clip_id: str) -> EndpointCaptionOutcome:
    if status in _TRANSIENT_HTTP_STATUSES:
        msg = f"HTTP {status}"
        raise _RetryableResponseError(msg)
    if status == _HTTP_PAYLOAD_TOO_LARGE:
        return EndpointCaptionOutcome(
            caption=None,
            status="error",
            error_type="PayloadTooLargeError",
            error_message="HTTP 413 Payload Too Large",
        )
    if status in _AUTH_OR_ROUTING_HTTP_STATUSES:
        msg = f"Endpoint configuration failure for clip {clip_id!r} (HTTP {status})"
        raise EndpointConfigurationError(msg)
    msg = f"Endpoint rejected request for clip {clip_id!r} (HTTP {status})"
    raise EndpointRequestError(msg)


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
        endpoint = resolve_endpoint_profile(execution.endpoint_profile)
        self._spec = spec
        self._digest = digest
        self._execution = execution
        self._result_schema = result_schema
        self._url = chat_completions_url(endpoint.base_url)
        headers = {"Content-Type": "application/json"}
        if endpoint.api_key is not None:
            headers["Authorization"] = f"Bearer {endpoint.api_key}"
        self._headers = headers
        self._runner = asyncio.Runner()
        self._session: aiohttp.ClientSession | None = None

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(limit=self._execution.max_concurrent_requests)
            timeout = aiohttp.ClientTimeout(
                total=self._execution.request_timeout_s,
                connect=self._execution.connect_timeout_s,
            )
            self._session = aiohttp.ClientSession(connector=connector, timeout=timeout)
        return self._session

    async def _caption_row(
        self,
        row: dict[str, Any],
        *,
        session: aiohttp.ClientSession,
        semaphore: asyncio.Semaphore,
    ) -> dict[str, Any]:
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
            async with semaphore:
                outcome = await request_clip_caption(
                    session,
                    url=self._url,
                    headers=self._headers,
                    spec=self._spec,
                    clip_id=str(row["clip_id"]),
                    video_data_url=video_data_url,
                    max_attempts=self._execution.max_request_attempts,
                    initial_backoff_s=self._execution.retry_initial_backoff_s,
                    max_backoff_s=self._execution.retry_max_backoff_s,
                )
        return build_endpoint_terminal_result_row(row, spec=self._spec, digest=self._digest, outcome=outcome)

    async def _caption_batch(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        session = self._ensure_session()
        semaphore = asyncio.Semaphore(self._execution.max_concurrent_requests)
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(self._caption_row(row, session=session, semaphore=semaphore)) for row in rows
                ]
        except* EndpointInferenceError as exc_group:
            # Surface the underlying EndpointInferenceError directly rather than an ExceptionGroup wrapper.
            raise exc_group.exceptions[0] from None
        return [task.result() for task in tasks]

    def __call__(self, batch: pa.Table) -> pa.Table:
        """Caption one Arrow batch of fetched clips and return canonical terminal rows."""
        terminal_rows = self._runner.run(self._caption_batch(batch.to_pylist()))
        return pa.Table.from_pylist(terminal_rows, schema=self._result_schema)

    def close(self) -> None:
        """Close the underlying HTTP session and event loop runner."""
        if self._session is not None and not self._session.closed:
            self._runner.run(self._session.close())
        self._session = None
        self._runner.close()

    def __del__(self) -> None:
        """Best-effort cleanup when Ray retires this actor."""
        with contextlib.suppress(Exception):
            self.close()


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


def _extract_message_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and item.get("type") in (None, "text"):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    return ""


def _parse_usage_counts(usage: object) -> tuple[int | None, int | None]:
    if not isinstance(usage, Mapping):
        return None, None
    return _optional_non_negative_int(usage.get("prompt_tokens")), _optional_non_negative_int(
        usage.get("completion_tokens")
    )


def _optional_non_negative_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = "Endpoint usage token count must be a non-negative integer or null"
        raise _RetryableResponseError(msg)
    return value


def _format_transient_reason(exc: Exception) -> str:
    """Keep URLs out of worker logs and transport retry patterns out of Ray errors."""
    if isinstance(exc, _RetryableResponseError):
        return str(exc)
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        return "invalid JSON response"
    if isinstance(exc, TimeoutError):
        return "request timed out"
    if isinstance(exc, aiohttp.ClientError):
        return "HTTP client transport failure"
    return "network transport failure"
