# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for CPU-only remote OpenAI-compatible endpoint captioning."""

import asyncio
import datetime
import json
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call

import aiohttp
import pyarrow as pa
import pytest
import ray
import yaml
from ray._common.retry import format_exception
from ray.data._internal.util import is_retryable_error
from ray.data.context import DataContext

from cosmos_curator.core.utils import environment
from cosmos_curator.core.utils.config import config as runtime_config
from cosmos_curator.next.core import ray_runtime
from cosmos_curator.next.enrichment import execution, inputs
from cosmos_curator.next.enrichment.attempts import reconcile_and_select_attempt
from cosmos_curator.next.enrichment.execution import checkpointed_processing
from cosmos_curator.next.recipes.video_caption import pipeline
from cosmos_curator.next.recipes.video_caption.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_caption.config import (
    EndpointCaptionModelConfig,
    EndpointSamplingConfig,
    EndpointVideoCaptionExecutionConfig,
    ResolvedVideoCaptionConfig,
)
from cosmos_curator.next.recipes.video_caption.contracts import (
    EndpointCaptionOutcome,
    EndpointCaptionSpec,
    endpoint_caption_contract_digest,
    resolve_endpoint_spec,
)
from cosmos_curator.next.recipes.video_caption.endpoint import (
    EndpointCaptionActor,
    EndpointConfigurationError,
    EndpointRequestError,
    EndpointResponseError,
    EndpointTransientError,
    _RetryableResponseError,
    build_chat_completions_payload,
    caption_rows_via_endpoint,
    chat_completions_url,
    compute_retry_delay_s,
    parse_chat_completions_response,
    parse_retry_after_seconds,
    request_clip_caption,
)
from cosmos_curator.next.recipes.video_caption.inference import MediaColumns, fetch_media_batch
from tests.cosmos_curator.next.recipes.video_caption.conftest import write_clips


@contextmanager
def _stub_server(
    handler: Callable[[dict[str, Any], dict[str, str]], tuple[int, dict[str, str], object]],
) -> Iterator[str]:
    """Run a local threaded HTTP server answering POST /v1/chat/completions."""

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            body = json.loads(raw_body.decode("utf-8"))
            headers = {key.lower(): value for key, value in self.headers.items()}
            status, response_headers, payload = handler(body, headers)
            encoded = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            for key, value in response_headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 -- stdlib signature
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _endpoint_spec(
    *,
    model_name: str = "example/nim-vlm",
    prompt: str = "Describe the clip.",
    sampling: EndpointSamplingConfig | None = None,
) -> EndpointCaptionSpec:
    return resolve_endpoint_spec(
        EndpointCaptionModelConfig(
            name=model_name,
            prompt=prompt,
            sampling=sampling or EndpointSamplingConfig(max_tokens=256),
        )
    )


def _write_runtime_config(path: Path, profiles: dict[str, object]) -> Path:
    path.write_text(yaml.safe_dump({"endpoints": profiles}), encoding="utf-8")
    return path


def _endpoint_config(tmp_path: Path, *, profile: str = "nim_test") -> ResolvedVideoCaptionConfig:
    return ResolvedVideoCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-caption",
            "backend": "endpoint",
            "input": {"media_root": str(tmp_path / "media")},
            "model": {
                "name": "example/nim-vlm",
                "prompt": "Describe the clip.",
                "sampling": {"max_tokens": 256, "reasoning_effort": "none"},
            },
            "execution": {
                "endpoint_profile": profile,
                "rows_per_checkpoint": 1,
                "lance_read_batch_size": 2,
                "media_batch_size": 1,
                "media_attempts": 1,
                "inference_batch_size": 2,
                "max_concurrent_requests": 2,
                "request_timeout_s": 10.0,
                "connect_timeout_s": 5.0,
                "max_request_attempts": 3,
                "retry_initial_backoff_s": 0.01,
                "retry_max_backoff_s": 0.05,
                "publication_memory_gib": 0.25,
            },
        }
    )


def _fetched_batch(rows: list[dict[str, Any]]) -> pa.Table:
    schema = pa.schema(
        [
            pa.field("fragment_id", pa.int32()),
            pa.field("row_offset", pa.int64()),
            pa.field("clip_id", pa.string()),
            pa.field("video_data_url", pa.large_string()),
            pa.field("download_error_type", pa.string()),
            pa.field("download_error_message", pa.large_string()),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema)


@pytest.mark.parametrize("path", ["/v1", "/v1/", "/v1/chat/completions", "/v1/chat/completions/"])
@pytest.mark.parametrize("query", ["", "?api-version=1&route=video/"])
def test_chat_completions_url_normalization(path: str, query: str) -> None:
    """Append the chat route once and leave query parameters intact."""
    base_url = f"https://nim.example.com{path}{query}"
    assert chat_completions_url(base_url) == f"https://nim.example.com/v1/chat/completions{query}"


def test_build_chat_completions_payload_omits_unset_fields_and_merges_extra_body() -> None:
    """Default endpoint sampling sets max_tokens=8192 and reasoning_effort='none'; null omits optional fields."""
    default_payload = build_chat_completions_payload(
        resolve_endpoint_spec(EndpointCaptionModelConfig(name="example/nim-vlm", prompt="Describe the clip.")),
        video_data_url="data:video/mp4;base64,AAAA",
    )
    assert default_payload == {
        "model": "example/nim-vlm",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
                    {"type": "text", "text": "Describe the clip."},
                ],
            }
        ],
        "max_tokens": 8_192,
        "reasoning_effort": "none",
    }

    minimal = build_chat_completions_payload(
        _endpoint_spec(sampling=EndpointSamplingConfig(max_tokens=256, reasoning_effort=None)),
        video_data_url="data:video/mp4;base64,AAAA",
    )
    assert minimal == {
        "model": "example/nim-vlm",
        "messages": default_payload["messages"],
        "max_tokens": 256,
    }

    sampling = {
        "max_tokens": 128,
        "temperature": 0.3,
        "top_p": 0.9,
        "presence_penalty": 0.5,
        "seed": 42,
        "reasoning_effort": "none",
    }
    extras = {"chat_template_kwargs": {"enable_thinking": False}, "stop": None}
    contract = {**sampling, "extra_body": extras}
    spec = _endpoint_spec(sampling=EndpointSamplingConfig.model_validate(contract))
    payload = build_chat_completions_payload(spec, video_data_url="data:video/mp4;base64,AAAA")
    assert spec.normalized_sampling() == contract
    assert payload == {**minimal, **sampling, **extras}


def test_retry_after_parsing_and_backoff_bounds() -> None:
    """Retry-After parses delta-seconds and HTTP-dates and is capped by retry_max_backoff_s."""
    assert parse_retry_after_seconds(None) is None
    assert parse_retry_after_seconds("") is None
    assert parse_retry_after_seconds("not-a-date") is None
    assert parse_retry_after_seconds("2.5") == 2.5
    assert parse_retry_after_seconds("-3") == 0.0

    now = 1_700_000_000.0
    future = datetime.datetime.fromtimestamp(now + 12.0, tz=datetime.UTC)
    assert parse_retry_after_seconds(future.strftime("%a, %d %b %Y %H:%M:%S GMT"), now=now) == pytest.approx(12.0)

    assert compute_retry_delay_s(attempt=1, initial_backoff_s=1.0, max_backoff_s=10.0, jitter_factor=1.0) == 1.0
    assert compute_retry_delay_s(attempt=3, initial_backoff_s=1.0, max_backoff_s=10.0, jitter_factor=0.5) == 2.0
    assert (
        compute_retry_delay_s(
            attempt=1, initial_backoff_s=1.0, max_backoff_s=10.0, retry_after_s=7.0, jitter_factor=1.0
        )
        == 7.0
    )
    assert (
        compute_retry_delay_s(
            attempt=1, initial_backoff_s=1.0, max_backoff_s=10.0, retry_after_s=999.0, jitter_factor=1.0
        )
        == 10.0
    )


def test_parse_chat_completions_response_normalizes_all_outcomes() -> None:
    """Success, truncation, structured content parts, refusals, and empty outputs classify cleanly."""
    ok = parse_chat_completions_response(
        {
            "model": "example/nim-vlm-2026",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "\n  A bright blue frame.  "},
                }
            ],
            "usage": {"prompt_tokens": 42, "completion_tokens": 11},
        }
    )
    assert (ok.status, ok.caption, ok.finish_reason, ok.response_model_id) == (
        "success",
        "A bright blue frame.",
        "stop",
        "example/nim-vlm-2026",
    )
    assert (ok.prompt_token_count, ok.generated_token_count) == (42, 11)

    parts = parse_chat_completions_response(
        {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Part two."}],
                    },
                }
            ],
        }
    )
    assert (parts.status, parts.caption, parts.finish_reason) == ("truncated", "Part one.\nPart two.", "length")
    assert (parts.prompt_token_count, parts.generated_token_count) == (None, None)

    refused = parse_chat_completions_response(
        {
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": None, "refusal": "Policy block"}}
            ]
        }
    )
    assert (refused.status, refused.error_type, refused.error_message) == (
        "error",
        "ContentFilterError",
        "Policy block",
    )

    with pytest.raises(EndpointResponseError, match="empty caption content"):
        parse_chat_completions_response(
            {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": ""}}]}
        )

    with pytest.raises(_RetryableResponseError, match="empty caption content"):
        parse_chat_completions_response(
            {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "   "}}]}
        )

    with pytest.raises(_RetryableResponseError, match="no choices"):
        parse_chat_completions_response({"choices": []})

    with pytest.raises(_RetryableResponseError, match="no message object"):
        parse_chat_completions_response({"choices": [{"finish_reason": "stop", "message": None}]})

    mixed_parts = parse_chat_completions_response(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": [], "text": "ignored"}, {"type": "text", "text": "Valid caption"}],
                    },
                }
            ]
        }
    )
    assert (mixed_parts.status, mixed_parts.caption) == ("success", "Valid caption")

    with pytest.raises(_RetryableResponseError, match="empty caption content"):
        parse_chat_completions_response(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": [{"type": [], "text": "ignored"}]},
                    }
                ]
            }
        )


@pytest.mark.parametrize("fields", [{}, {"message": None}, {"message": {"role": "assistant", "content": ""}}])
def test_content_filter_is_terminal_even_without_a_message(fields: dict[str, Any]) -> None:
    """A filtered clip can have no assistant message and still report usage."""
    outcome = parse_chat_completions_response(
        {
            "choices": [{"finish_reason": "content_filter", **fields}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 0},
        }
    )
    assert (outcome.status, outcome.caption, outcome.error_type) == ("error", None, "ContentFilterError")
    assert outcome.finish_reason == "content_filter"
    assert (outcome.prompt_token_count, outcome.generated_token_count) == (42, 0)


def test_actor_handles_auth_unauth_download_bypass_truncation_and_413(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EndpointCaptionActor sends Bearer auth only when configured and maps per-clip outcomes cleanly."""
    seen_auth: list[str | None] = []
    seen_bodies: list[dict[str, Any]] = []

    def handler(body: dict[str, Any], headers: dict[str, str]) -> tuple[int, dict[str, str], object]:
        seen_auth.append(headers.get("authorization"))
        seen_bodies.append(body)
        video_url = body["messages"][0]["content"][0]["video_url"]["url"]
        if video_url.endswith("TRUNC"):
            return (
                200,
                {},
                {
                    "model": "example/nim-vlm-rev",
                    "choices": [{"finish_reason": "length", "message": {"content": "Cut short"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 256},
                },
            )
        if video_url.endswith("BIG"):
            return 413, {}, b"\xffupstream https://nim.example.com/v1"
        return (
            200,
            {},
            {
                "model": "example/nim-vlm-rev",
                "choices": [{"finish_reason": "stop", "message": {"content": "Complete caption"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5},
            },
        )

    with _stub_server(handler) as base_url:
        cfg_file = _write_runtime_config(
            tmp_path / "cosmos_curator.yaml",
            {
                "auth_profile": {"base_url": base_url, "api_key": "top-secret-token"},
                "unauth_profile": {"base_url": base_url},
            },
        )
        monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(cfg_file))

        spec = _endpoint_spec()
        digest = endpoint_caption_contract_digest(spec)
        result_schema = resolve_bindings(_endpoint_config(tmp_path)).spec.result_schema

        auth_actor = EndpointCaptionActor(
            spec=spec,
            digest=digest,
            execution=EndpointVideoCaptionExecutionConfig(endpoint_profile="auth_profile", max_concurrent_requests=2),
            result_schema=result_schema,
        )
        try:
            batch = _fetched_batch(
                [
                    {
                        "fragment_id": 0,
                        "row_offset": 0,
                        "clip_id": "clip-ok",
                        "video_data_url": "data:video/mp4;base64,OKAY",
                        "download_error_type": None,
                        "download_error_message": None,
                    },
                    {
                        "fragment_id": 0,
                        "row_offset": 1,
                        "clip_id": "clip-trunc",
                        "video_data_url": "data:video/mp4;base64,TRUNC",
                        "download_error_type": None,
                        "download_error_message": None,
                    },
                    {
                        "fragment_id": 0,
                        "row_offset": 2,
                        "clip_id": "clip-big",
                        "video_data_url": "data:video/mp4;base64,BIG",
                        "download_error_type": None,
                        "download_error_message": None,
                    },
                    {
                        "fragment_id": 0,
                        "row_offset": 3,
                        "clip_id": "clip-missing",
                        "video_data_url": None,
                        "download_error_type": "ItemMediaError",
                        "download_error_message": "MP4 missing",
                    },
                ]
            )
            out = auth_actor(batch)
        finally:
            auth_actor.close()

        assert out.schema.equals(result_schema, check_metadata=True)
        rows = out.to_pylist()
        assert [row["clip_id"] for row in rows] == ["clip-ok", "clip-trunc", "clip-big", "clip-missing"]
        assert len(seen_bodies) == 3  # ItemMediaError bypassed HTTP completely
        assert seen_auth == ["Bearer top-secret-token"] * 3

        assert rows[0][spec.caption_field_name] == "Complete caption"
        assert rows[0][spec.metadata_field_name]["status"] == "success"
        assert rows[1][spec.caption_field_name] == "Cut short"
        assert rows[1][spec.metadata_field_name]["status"] == "truncated"
        assert rows[1][spec.metadata_field_name]["finish_reason"] == "length"
        assert rows[2][spec.caption_field_name] is None
        assert rows[2][spec.metadata_field_name]["error_type"] == "PayloadTooLargeError"
        assert rows[2][spec.metadata_field_name]["error_message"] == "HTTP 413 Payload Too Large"
        assert rows[3][spec.caption_field_name] is None
        assert rows[3][spec.metadata_field_name]["error_type"] == "ItemMediaError"

        seen_auth.clear()
        unauth_actor = EndpointCaptionActor(
            spec=spec,
            digest=digest,
            execution=EndpointVideoCaptionExecutionConfig(endpoint_profile="unauth_profile"),
            result_schema=result_schema,
        )
        try:
            unauth_actor(
                _fetched_batch(
                    [
                        {
                            "fragment_id": 0,
                            "row_offset": 0,
                            "clip_id": "clip-unauth",
                            "video_data_url": "data:video/mp4;base64,OKAY",
                            "download_error_type": None,
                            "download_error_message": None,
                        }
                    ]
                )
            )
        finally:
            unauth_actor.close()
        assert seen_auth == [None]


@pytest.mark.parametrize("server_error", [500, 503, 524, 529, 599])
def test_transient_statuses_and_malformed_success_retry_and_recover(server_error: int) -> None:
    """A non-UTF-8 body cannot prevent a retry on any HTTP 5xx or malformed HTTP 200."""
    attempts = 0
    sleeps: list[float] = []

    def handler(_body: dict[str, Any], _headers: dict[str, str]) -> tuple[int, dict[str, str], object]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return 429, {"Retry-After": "0.2"}, {"error": "rate limited"}
        if attempts == 2:
            return server_error, {}, b"\xffupstream restarting"
        if attempts == 3:
            return 200, {}, b"\xff"
        return 200, {}, {"choices": [{"finish_reason": "stop", "message": {"content": "Recovered"}}]}

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def run(base_url: str) -> EndpointCaptionOutcome:
        async with aiohttp.ClientSession() as session:
            return await request_clip_caption(
                session,
                url=chat_completions_url(base_url),
                headers={"Content-Type": "application/json"},
                spec=_endpoint_spec(),
                clip_id="clip-1",
                video_data_url="data:video/mp4;base64,AAAA",
                max_attempts=4,
                initial_backoff_s=0.05,
                max_backoff_s=1.0,
                sleep=fake_sleep,
            )

    with _stub_server(handler) as base_url:
        outcome = asyncio.run(run(base_url))

    assert attempts == 4
    assert outcome.status == "success"
    assert outcome.caption == "Recovered"
    assert sleeps[0] == pytest.approx(0.2)
    assert len(sleeps) == 3


def test_exhausted_transient_errors_fail_phase_rather_than_emitting_error_rows() -> None:
    """Exhausting retries on 503 raises EndpointTransientError so checkpoint resume retries later."""
    attempts = 0

    def handler(_body: dict[str, Any], _headers: dict[str, str]) -> tuple[int, dict[str, str], object]:
        nonlocal attempts
        attempts += 1
        return 503, {}, {"error": "overloaded"}

    async def no_sleep(_delay: float) -> None:
        return None

    async def run(base_url: str) -> None:
        async with aiohttp.ClientSession() as session:
            await request_clip_caption(
                session,
                url=chat_completions_url(base_url),
                headers={"Content-Type": "application/json"},
                spec=_endpoint_spec(),
                clip_id="clip-1",
                video_data_url="data:video/mp4;base64,AAAA",
                max_attempts=3,
                initial_backoff_s=0.01,
                max_backoff_s=0.05,
                sleep=no_sleep,
            )

    with _stub_server(handler) as base_url, pytest.raises(EndpointTransientError, match="3 attempt"):
        asyncio.run(run(base_url))
    assert attempts == 3


@pytest.mark.parametrize(
    "raised",
    [
        TimeoutError("read timed out"),
        OSError("ConnectionError: peer reset"),
        aiohttp.ClientOSError(1, "broken pipe"),
        aiohttp.ServerTimeoutError("socket TimeoutError"),
        aiohttp.ConnectionTimeoutError("Connection timeout to host https://nim.example.com/v1?token=example-token"),
    ],
)
def test_exhausted_transport_errors_do_not_match_ray_map_retry_patterns(
    raised: Exception, loguru_records: list[dict[str, Any]], capfd: pytest.CaptureFixture[str]
) -> None:
    """Keep transport details out of worker logs and avoid Ray Data whole-batch retries."""

    class _FailingSession:
        def __init__(self) -> None:
            self.calls = 0

        def post(self, *_args: object, **_kwargs: object) -> object:
            self.calls += 1
            raise raised

    async def no_sleep(_delay: float) -> None:
        return None

    session = _FailingSession()

    async def run() -> None:
        await request_clip_caption(
            session,  # type: ignore[arg-type]
            url="https://nim.example.com/v1/chat/completions",
            headers={"Content-Type": "application/json"},
            spec=_endpoint_spec(),
            clip_id="clip-1",
            video_data_url="data:video/mp4;base64,AAAA",
            max_attempts=2,
            initial_backoff_s=0.01,
            max_backoff_s=0.05,
            sleep=no_sleep,
        )

    with pytest.raises(EndpointTransientError) as exc_info:
        asyncio.run(run())

    assert session.calls == 2
    assert [record["level"].name for record in loguru_records] == ["WARNING", "ERROR"]
    assert all(str(raised) not in record["message"] for record in loguru_records)
    assert str(raised) not in capfd.readouterr().err
    assert exc_info.value.__cause__ is None
    formatted = format_exception(exc_info.value, include_cause=True)
    assert str(raised) not in formatted
    assert not is_retryable_error(formatted, ray_runtime._MAP_RETRY_PATTERNS)


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (503, EndpointTransientError),
        (400, EndpointRequestError),
        (401, EndpointConfigurationError),
    ],
)
def test_server_body_retry_tokens_do_not_trigger_ray_map_retries(
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    """Error payloads mentioning TimeoutError/ConnectionError/IncompleteRead stay non-retryable to Ray."""

    def handler(_body: dict[str, Any], _headers: dict[str, str]) -> tuple[int, dict[str, str], object]:
        return status_code, {}, {"error": "upstream TimeoutErrorCode / ConnectionError / IncompleteRead"}

    async def no_sleep(_delay: float) -> None:
        return None

    async def run(base_url: str) -> None:
        async with aiohttp.ClientSession() as session:
            await request_clip_caption(
                session,
                url=chat_completions_url(base_url),
                headers={"Content-Type": "application/json"},
                spec=_endpoint_spec(),
                clip_id="clip-1",
                video_data_url="data:video/mp4;base64,AAAA",
                max_attempts=1,
                initial_backoff_s=0.01,
                max_backoff_s=0.05,
                sleep=no_sleep,
            )

    with _stub_server(handler) as base_url, pytest.raises(expected_exc) as exc_info:
        asyncio.run(run(base_url))

    formatted = format_exception(exc_info.value, include_cause=True)
    assert f"HTTP {status_code}" in formatted
    assert "upstream" not in formatted
    assert not is_retryable_error(formatted, ray_runtime._MAP_RETRY_PATTERNS)


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (307, EndpointRequestError),
        (308, EndpointRequestError),
        (401, EndpointConfigurationError),
        (403, EndpointConfigurationError),
        (404, EndpointConfigurationError),
        (400, EndpointRequestError),
        (422, EndpointRequestError),
    ],
)
def test_redirects_and_permanent_errors_fail_after_one_request(
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    """Never resend the clip on redirects, auth failures, or bad requests."""
    attempts = 0

    def handler(_body: dict[str, Any], _headers: dict[str, str]) -> tuple[int, dict[str, str], object]:
        nonlocal attempts
        attempts += 1
        headers = {"Location": "/other-endpoint"} if status_code in (307, 308) else {}
        return status_code, headers, {"error": {"message": f"status {status_code}"}}

    async def run(base_url: str) -> None:
        async with aiohttp.ClientSession() as session:
            await request_clip_caption(
                session,
                url=chat_completions_url(base_url),
                headers={"Content-Type": "application/json"},
                spec=_endpoint_spec(),
                clip_id="clip-1",
                video_data_url="data:video/mp4;base64,AAAA",
                max_attempts=4,
                initial_backoff_s=0.01,
                max_backoff_s=0.05,
            )

    with _stub_server(handler) as base_url, pytest.raises(expected_exc, match=f"HTTP {status_code}"):
        asyncio.run(run(base_url))
    assert attempts == 1


def test_actor_bounds_concurrent_in_flight_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The actor's asyncio semaphore caps concurrent in-flight HTTP calls to max_concurrent_requests."""
    lock = threading.Lock()
    in_flight = 0
    peak_in_flight = 0

    def handler(_body: dict[str, Any], _headers: dict[str, str]) -> tuple[int, dict[str, str], object]:
        nonlocal in_flight, peak_in_flight
        with lock:
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
        time.sleep(0.05)
        with lock:
            in_flight -= 1
        return 200, {}, {"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]}

    with _stub_server(handler) as base_url:
        cfg_file = _write_runtime_config(tmp_path / "cfg.yaml", {"nim": {"base_url": base_url}})
        monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(cfg_file))

        spec = _endpoint_spec()
        digest = endpoint_caption_contract_digest(spec)
        result_schema = resolve_bindings(_endpoint_config(tmp_path)).spec.result_schema
        actor = EndpointCaptionActor(
            spec=spec,
            digest=digest,
            execution=EndpointVideoCaptionExecutionConfig(endpoint_profile="nim", max_concurrent_requests=2),
            result_schema=result_schema,
        )
        try:
            batch = _fetched_batch(
                [
                    {
                        "fragment_id": 0,
                        "row_offset": idx,
                        "clip_id": f"clip-{idx}",
                        "video_data_url": "data:video/mp4;base64,AAAA",
                        "download_error_type": None,
                        "download_error_message": None,
                    }
                    for idx in range(6)
                ]
            )
            result = actor(batch)
        finally:
            actor.close()

    assert result.num_rows == 6
    assert 1 <= peak_in_flight <= 2


@pytest.mark.usefixtures("no_ray_stats")
@pytest.mark.parametrize("override", [True, False])
def test_endpoint_plan_passes_only_the_config_path_to_cpu_actors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, override: bool
) -> None:
    """Actors get the driver's absolute file path for both a relative override and the default config."""
    cfg_file = _write_runtime_config(
        tmp_path / "cfg.yaml",
        {"nim_test": {"base_url": "https://nim.example.com/v1", "api_key": "never-pickled"}},
    )
    if override:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, cfg_file.name)
    else:
        monkeypatch.delenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, raising=False)
        monkeypatch.setattr(runtime_config, "CONTAINER_PATHS_COSMOS_CURATOR_CONFIG_FILE", cfg_file)
    monkeypatch.setattr(DataContext.get_current(), "checkpoint_config", None)

    config = _endpoint_config(tmp_path, profile="nim_test")
    write_clips(config)
    enrichment_input = inputs.open_enrichment_input(resolve_bindings(config))
    assert isinstance(config.model, EndpointCaptionModelConfig)
    spec = resolve_endpoint_spec(config.model)

    plan = Mock()
    for method in ("map_batches", "repartition"):
        getattr(plan, method).return_value = plan
    monkeypatch.setattr(execution.ray.data, "read_datasource", lambda *_a, **_k: plan)

    with checkpointed_processing(reconcile_and_select_attempt(enrichment_input)) as scope:
        pipeline.caption_clips_via_endpoint(scope, config, spec)

    assert plan.repartition.call_args_list[:2] == [
        call(target_num_rows_per_block=config.execution.lance_read_batch_size, strict=True),
        call(target_num_rows_per_block=config.execution.inference_batch_size, strict=True),
    ]
    (fetch_args, fetch_kwargs), (actor_args, actor_kwargs), _stage = plan.map_batches.call_args_list
    assert fetch_args == (fetch_media_batch,)
    assert fetch_kwargs["resources"] == {"curator_io": 1.0}
    assert fetch_kwargs["fn_kwargs"]["media"] == MediaColumns(uri="clip_uri", size="clip_size_bytes")

    assert actor_args == (EndpointCaptionActor,)
    assert "num_gpus" not in actor_kwargs
    assert actor_kwargs["num_cpus"] == config.execution.inference_cpus
    assert actor_kwargs["runtime_env"] == {"env_vars": {environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR: str(cfg_file)}}
    assert actor_kwargs["compute"] == ray.data.ActorPoolStrategy(
        min_size=1,
        max_size=2,  # 4 selected clips / batch_size 2 -> 2 actors max
        max_concurrent_calls_per_actor=1,
    )
    ctor_kwargs = actor_kwargs["fn_constructor_kwargs"]
    assert "api_key" not in ctor_kwargs
    assert "base_url" not in ctor_kwargs
    assert "never-pickled" not in repr(ctor_kwargs)
    assert "https://nim.example.com" not in repr(ctor_kwargs)


def test_caption_rows_via_endpoint_caps_pool_by_concurrency_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit inference_concurrency cap bounds the CPU actor pool below the batch count."""
    cfg_file = _write_runtime_config(tmp_path / "cfg.yaml", {"caption": {"base_url": "https://nim.example.com/v1"}})
    monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(cfg_file))
    plan = Mock()
    for method in ("map_batches", "repartition"):
        getattr(plan, method).return_value = plan
    spec = _endpoint_spec()
    digest = endpoint_caption_contract_digest(spec)
    result_schema = pa.schema(
        [
            pa.field("fragment_id", pa.int32()),
            pa.field("row_offset", pa.int64()),
            pa.field("clip_id", pa.string()),
            *spec.fields,
        ]
    )

    caption_rows_via_endpoint(
        plan,
        spec=spec,
        digest=digest,
        execution=EndpointVideoCaptionExecutionConfig(inference_batch_size=4),
        result_schema=result_schema,
        max_rows=100,
    )
    _, default_actor_kwargs = plan.map_batches.call_args_list[1]
    assert default_actor_kwargs["compute"] == ray.data.ActorPoolStrategy(
        min_size=1,
        max_size=4,
        max_concurrent_calls_per_actor=1,
    )

    plan.map_batches.reset_mock()
    caption_rows_via_endpoint(
        plan,
        spec=spec,
        digest=digest,
        execution=EndpointVideoCaptionExecutionConfig(inference_concurrency=2, inference_batch_size=4),
        result_schema=result_schema,
        max_rows=100,
    )

    _, actor_kwargs = plan.map_batches.call_args_list[1]
    assert actor_kwargs["compute"] == ray.data.ActorPoolStrategy(
        min_size=1,
        max_size=2,
        max_concurrent_calls_per_actor=1,
    )
