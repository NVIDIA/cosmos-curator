# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actor-local HTTP transport for OpenAI-compatible multimodal chat completions.

Create one ChatSession per worker. It bounds concurrent work (including payload
encoding), reuses connections across batches and resolves credentials locally.
The transport retries malformed envelopes and transient faults. Recipes choose
which request rejections and generated responses are terminal for one clip.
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
from dataclasses import dataclass
from typing import Any, Final, Never
from urllib.parse import urlsplit

import aiohttp
from loguru import logger

from cosmos_curator.core.utils.config.config import resolve_endpoint_profile

_TRANSIENT_HTTP_STATUSES: Final = frozenset({408, 429, *range(500, 600)})
_AUTH_OR_ROUTING_HTTP_STATUSES: Final = frozenset({401, 403, 404})
_HTTP_OK: Final = 200


# Exception names deliberately avoid Ray Data's ``_MAP_RETRY_PATTERNS``
# substrings (``OSError``, ``ConnectionError``, ``TimeoutError``, etc.) so
# Ray does not multiply client retry budgets on top of ``max_request_attempts``.
class EndpointInferenceError(RuntimeError):
    """Base phase-failing error for remote OpenAI-compatible endpoint inference."""


class EndpointConfigurationError(EndpointInferenceError):
    """Non-retryable authentication, authorization, or routing failure (HTTP 401/403/404)."""


class EndpointRequestError(EndpointInferenceError):
    """Non-retryable HTTP rejection. Only a recipe can attribute it to one clip."""

    def __init__(self, status: int, clip_id: str) -> None:
        """Keep constructor arguments intact for Ray exception serialization."""
        super().__init__(status, clip_id)
        self.status = status
        self.clip_id = clip_id

    def __str__(self) -> str:
        """Exclude endpoint addresses and response bodies from diagnostics."""
        return f"Endpoint rejected request for clip {self.clip_id!r} (HTTP {self.status})"


class EndpointTransientError(EndpointInferenceError):
    """Transient endpoint fault that exhausted the configured retry budget."""


class RetryableResponseError(RuntimeError):
    """Transient HTTP status or malformed response with a safe diagnostic for Ray."""


def chat_completions_url(base_url: str) -> str:
    """Return the OpenAI-compatible ``/chat/completions`` URL for one base URL."""
    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return parsed._replace(path=path).geturl()


def video_chat_payload(*, model: str, prompt: str, video_data_url: str, sampling: Mapping[str, Any]) -> dict[str, Any]:
    """Build a single user message with an inline video followed by the recipe prompt."""
    options = dict(sampling)
    extra_body = options.pop("extra_body", {})
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": video_data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        **options,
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


@dataclass(frozen=True, kw_only=True)
class ChatCompletion:
    """One response choice, including usage for filtered and truncated responses."""

    text: str
    refusal: str | None
    response_model_id: str | None
    finish_reason: str | None
    prompt_token_count: int | None
    generated_token_count: int | None


def parse_chat_completion(body: object) -> ChatCompletion:
    """Read the first assistant message and usage, preserving empty and filtered choices."""
    if not isinstance(body, Mapping):
        msg = f"Endpoint response JSON must be an object, got {type(body).__name__}"
        raise RetryableResponseError(msg)
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        msg = "Endpoint response JSON contains no choices"
        raise RetryableResponseError(msg)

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
    if not isinstance(message, Mapping) and finish_reason != "content_filter":
        msg = "Endpoint response choice contains no message object"
        raise RetryableResponseError(msg)
    return ChatCompletion(
        text=_extract_message_text(message.get("content")) if isinstance(message, Mapping) else "",
        refusal=refusal_text,
        response_model_id=response_model_id,
        finish_reason=finish_reason,
        prompt_token_count=prompt_tokens,
        generated_token_count=completion_tokens,
    )


def _raise_http_error(status: int, clip_id: str) -> Never:
    if status in _TRANSIENT_HTTP_STATUSES:
        msg = f"HTTP {status}"
        raise RetryableResponseError(msg)
    if status in _AUTH_OR_ROUTING_HTTP_STATUSES:
        msg = f"Endpoint configuration failure for clip {clip_id!r} (HTTP {status})"
        raise EndpointConfigurationError(msg)
    raise EndpointRequestError(status, clip_id)


async def post_chat_completion[T](  # noqa: PLR0913 -- HTTP arguments, recipe response parser and retry policy
    session: aiohttp.ClientSession,
    *,
    url: str,
    headers: Mapping[str, str],
    clip_id: str,
    payload: dict[str, Any],
    parse_response: Callable[[object], T],
    max_attempts: int,
    initial_backoff_s: float,
    max_backoff_s: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> T:
    """Retry transient HTTP faults and malformed envelopes without logging request or response data."""
    payload_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")

    for attempt in range(1, max_attempts + 1):
        retry_after = None
        try:
            # A 307 or 308 redirect could replay the complete clip to another server.
            async with session.post(url, data=payload_bytes, headers=headers, allow_redirects=False) as response:
                status = response.status
                if status == _HTTP_OK:
                    return parse_response(await response.json(content_type=None))
                # Proxy error bodies can contain arbitrary bytes or sensitive upstream diagnostics.
                retry_after = response.headers.get("Retry-After")
                _raise_http_error(status, clip_id)
        except (aiohttp.ClientError, OSError, RetryableResponseError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            reason = _format_transient_reason(exc)
            if attempt >= max_attempts:
                logger.error(
                    "Endpoint request for clip {} exhausted {} attempt(s): {}: {}",
                    clip_id,
                    max_attempts,
                    type(exc).__name__,
                    reason,
                )
                msg = f"Endpoint request for clip {clip_id!r} failed after {max_attempts} attempt(s): {reason}"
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

    msg = f"Endpoint retry loop exited unexpectedly for clip {clip_id!r}"
    raise EndpointTransientError(msg)


class ChatSession:
    """One synchronous worker's event loop and bounded asynchronous HTTP session."""

    def __init__(
        self, profile: str, *, max_concurrent_requests: int, request_timeout_s: float, connect_timeout_s: float
    ) -> None:
        """Resolve the profile inside the worker and defer connection setup until its event loop runs."""
        endpoint = resolve_endpoint_profile(profile)
        self.url = chat_completions_url(endpoint.base_url)
        self.headers = {"Content-Type": "application/json"}
        if endpoint.api_key is not None:
            self.headers["Authorization"] = f"Bearer {endpoint.api_key}"
        self._limit = max_concurrent_requests
        self._timeout = aiohttp.ClientTimeout(total=request_timeout_s, connect=connect_timeout_s)
        self._runner = asyncio.Runner()
        self._session: aiohttp.ClientSession | None = None

    def run_batch[T, R](self, rows: list[T], process: Callable[[T, aiohttp.ClientSession], Awaitable[R]]) -> list[R]:
        """Run at most one row per request slot, returning results in input order."""
        if not rows:
            return []
        return self._runner.run(self._run_batch(rows, process))

    async def _run_batch[T, R](
        self, rows: list[T], process: Callable[[T, aiohttp.ClientSession], Awaitable[R]]
    ) -> list[R]:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=self._limit), timeout=self._timeout
            )
        session = self._session
        slots = asyncio.Semaphore(self._limit)

        async def run_row(row: T) -> R:
            async with slots:
                return await process(row, session)

        try:
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(run_row(row)) for row in rows]
        except* EndpointInferenceError as errors:
            # The caller needs the phase-failing error after sibling requests have been cancelled.
            raise errors.exceptions[0] from None
        return [task.result() for task in tasks]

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
        raise RetryableResponseError(msg)
    return value


def _format_transient_reason(exc: Exception) -> str:
    """Keep URLs out of worker logs and transport retry patterns out of Ray errors."""
    if isinstance(exc, RetryableResponseError):
        return str(exc)
    if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
        return "invalid JSON response"
    if isinstance(exc, TimeoutError):
        return "request timed out"
    if isinstance(exc, aiohttp.ClientError):
        return "HTTP client transport failure"
    return "network transport failure"
