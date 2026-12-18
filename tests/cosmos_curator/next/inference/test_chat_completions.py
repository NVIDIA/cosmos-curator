# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared OpenAI-compatible HTTP transport tests."""

import datetime

import pytest

from cosmos_curator.next.inference.chat_completions import (
    chat_completions_url,
    compute_retry_delay_s,
    parse_retry_after_seconds,
)


@pytest.mark.parametrize("path", ["/v1", "/v1/", "/v1/chat/completions", "/v1/chat/completions/"])
@pytest.mark.parametrize("query", ["", "?api-version=1&route=video/"])
def test_chat_completions_url_normalization(path: str, query: str) -> None:
    """Append the chat route once and leave query parameters intact."""
    base_url = f"https://nim.example.com{path}{query}"
    assert chat_completions_url(base_url) == f"https://nim.example.com/v1/chat/completions{query}"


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
