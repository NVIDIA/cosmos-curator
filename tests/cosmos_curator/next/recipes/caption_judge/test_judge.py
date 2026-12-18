# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for prompt neutrality, verdict parsing, HTTP error handling, and media fetching."""

import asyncio
import json
from collections import Counter
from pathlib import Path

import aiohttp
import pyarrow as pa
import pytest
from aiohttp import web

from cosmos_curator.core.utils import environment
from cosmos_curator.next.inference.chat_completions import (
    EndpointConfigurationError,
    EndpointRequestError,
    EndpointTransientError,
)
from cosmos_curator.next.recipes.caption_judge import judge
from cosmos_curator.next.recipes.caption_judge.config import (
    CaptionJudgeExecutionConfig,
    JudgeModelConfig,
    ResolvedCaptionJudgeConfig,
)
from cosmos_curator.next.recipes.caption_judge.contracts import RESULT_SCHEMA, JudgmentOutcome, judge_contract_digest
from cosmos_curator.next.recipes.caption_judge.judge import (
    FetchJudgeMediaActor,
    build_chat_completions_payload,
    build_judge_prompt,
    map_verdict_to_sides,
    parse_judge_http_response,
    parse_judge_verdict,
    request_clip_judgment,
)
from cosmos_curator.next.utils.media_reader import MediaSizeLimitError


def test_build_judge_prompt_uses_neutral_labels_and_swaps_cleanly() -> None:
    """Prompt never leaks baseline/candidate labels and swaps A/B according to baseline_prompt_label."""
    prompt_a = build_judge_prompt(
        instruction="Judge carefully.",
        baseline_caption="BASE TEXT",
        candidate_caption="CAND TEXT",
        baseline_prompt_label="a",
    )
    assert "baseline" not in prompt_a.lower()
    assert "candidate" not in prompt_a.lower()
    assert prompt_a.index("Caption A:\nBASE TEXT") < prompt_a.index("Caption B:\nCAND TEXT")

    prompt_b = build_judge_prompt(
        instruction="Judge carefully.",
        baseline_caption="BASE TEXT",
        candidate_caption="CAND TEXT",
        baseline_prompt_label="b",
    )
    assert prompt_b.index("Caption A:\nCAND TEXT") < prompt_b.index("Caption B:\nBASE TEXT")


def test_parse_judge_verdict_and_side_mapping() -> None:
    """Accepts plain or fenced JSON, normalizes winner case, and maps swapped A/B errors back."""
    fenced = (
        "Here is my judgment:\n```json\n"
        '{"winner": "A", "confidence": 0.92, "reason": "Captures motion accurately.", '
        '"a_errors": ["minor color detail"], "b_errors": ["hallucinated dog", "  "]}\n'
        "```"
    )
    verdict = parse_judge_verdict(fenced)
    assert verdict.winner == "a"
    assert verdict.b_errors == ["hallucinated dog"]

    mapped_a = map_verdict_to_sides(verdict, baseline_prompt_label="a")
    assert mapped_a.winner == "baseline"
    assert mapped_a.baseline_errors == ["minor color detail"]
    assert mapped_a.candidate_errors == ["hallucinated dog"]

    mapped_b = map_verdict_to_sides(verdict, baseline_prompt_label="b")
    assert mapped_b.winner == "candidate"
    assert mapped_b.baseline_errors == ["hallucinated dog"]
    assert mapped_b.candidate_errors == ["minor color detail"]


@pytest.mark.parametrize(
    "bad_raw",
    [
        "not json at all",
        '{"winner": "a", "confidence": 0.5',
        '{"winner": "c", "confidence": 0.5, "reason": "bad"}',
        '{"winner": "tie", "confidence": 1.5, "reason": "bad"}',
        '{"winner": "tie", "confidence": 0.5, "reason": "   "}',
    ],
)
def test_parse_judge_verdict_rejects_invalid_payloads(bad_raw: str) -> None:
    """Invalid JSON or invalid schema fields raise ValueError/JSONDecodeError/ValidationError."""
    with pytest.raises((ValueError, TypeError)):
        parse_judge_verdict(bad_raw)


@pytest.mark.parametrize(
    "content",
    [
        '{"winner":"a","confidence":true,"reason":"Invalid boolean"}',
        '{"winner":"b","confidence":false,"reason":"Invalid boolean"}',
        '{"winner":"a","confidence":"0.8","reason":"Numeric string"}',
        '{"winner":"a","winner":"b","confidence":0.8,"reason":"Conflicting winners"}',
        '```json\n{"winner":"a","confidence":0.1,"confidence":0.9,"reason":"Conflicting scores"}\n```',
        r'{"winner":"a","confidence":0.8,"reason":"\ud800"}',
        '[{"winner":"a","confidence":0.8,"reason":"Array"}]',
        '{"winner":"a","confidence":0.8,"reason":"First"} {"winner":"b","confidence":0.7,"reason":"Second"}',
        'Here is my answer: {"winner":"tie","confidence":0.5,"reason":"Embedded"}',
        '```json\n{"winner":"a","confidence":1,"reason":"Fenced"}\n``` trailing commentary',
    ],
)
def test_invalid_verdict_documents_never_count_as_wins(content: str) -> None:
    """Keep the original invalid response for diagnosis, without fabricating a winner or confidence."""
    outcome = parse_judge_http_response(
        {"choices": [{"finish_reason": "stop", "message": {"content": content}}]},
        baseline_prompt_label="a",
    )
    assert outcome.status == "judge_invalid_response"
    assert outcome.winner is outcome.confidence is None
    assert outcome.raw_response == content


def test_parse_judge_http_response_variants() -> None:
    """HTTP 200 responses map cleanly to judged, judge_failed (content_filter/refusal), and judge_invalid_response."""
    ok_body = {
        "model": "example/judge-vlm",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps(
                        {
                            "winner": "b",
                            "confidence": 0.8,
                            "reason": "B matches visible actions.",
                            "a_errors": ["wrong object"],
                            "b_errors": [],
                        }
                    )
                },
            }
        ],
        "usage": {"prompt_tokens": 500, "completion_tokens": 110},
    }
    ok = parse_judge_http_response(ok_body, baseline_prompt_label="a")
    assert ok.status == "judged"
    assert ok.winner == "candidate"
    assert ok.prompt_token_count == 500
    assert ok.generated_token_count == 110

    filtered = parse_judge_http_response(
        {"choices": [{"finish_reason": "content_filter", "message": {}}]},
        baseline_prompt_label="a",
    )
    assert filtered.status == "judge_failed"
    assert filtered.error_type == "ContentFilterError"

    refused = parse_judge_http_response(
        {"choices": [{"finish_reason": "stop", "message": {"refusal": "Policy block"}}]},
        baseline_prompt_label="a",
    )
    assert refused.status == "judge_failed"
    assert refused.error_type == "ContentFilterError"
    assert refused.error_message == "Policy block"

    truncated_empty = parse_judge_http_response(
        {"choices": [{"finish_reason": "length", "message": {"content": ""}}]},
        baseline_prompt_label="a",
    )
    assert truncated_empty.status == "judge_invalid_response"
    assert truncated_empty.error_type == "JudgeTruncatedResponseError"

    bad_json = parse_judge_http_response(
        {"choices": [{"finish_reason": "stop", "message": {"content": "Caption A is clearly better!"}}]},
        baseline_prompt_label="a",
    )
    assert bad_json.status == "judge_invalid_response"
    assert bad_json.error_type == "JudgeInvalidResponseError"
    assert bad_json.raw_response == "Caption A is clearly better!"


def test_chat_completions_payload() -> None:
    """The judge sends its model and sampling defaults with an inline clip."""
    judge_cfg = JudgeModelConfig(model="example/judge-vlm")
    payload = build_chat_completions_payload(
        judge_cfg,
        prompt="Judge this.",
        video_data_url="data:video/mp4;base64,AA==",
    )
    assert payload["model"] == "example/judge-vlm"
    assert payload["reasoning_effort"] == "medium"
    assert payload["max_tokens"] == 8192
    assert payload["messages"][0]["content"][0]["type"] == "video_url"


def test_request_clip_judgment_http_matrix() -> None:
    """Only explicit per-clip rejections become rows. Transport faults respect the request budget."""

    async def run() -> None:
        attempts: Counter[int] = Counter()
        slept: list[float] = []

        async def handler(request: web.Request) -> web.Response:
            status = int(request.match_info["status"])
            attempts[status] += 1
            if status == 429 and attempts[status] == 2:
                verdict = {"winner": "tie", "confidence": 1, "reason": "Both captions are accurate."}
                return web.json_response({"choices": [{"message": {"content": json.dumps(verdict)}}]})
            return web.Response(status=status, headers={"Retry-After": "0.1", "Location": "/other"})

        async def fake_sleep(delay: float) -> None:
            slept.append(delay)

        app = web.Application()
        app.router.add_post("/{status}/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        try:
            async with aiohttp.ClientSession() as session:

                async def request(status: int) -> JudgmentOutcome:
                    return await request_clip_judgment(
                        session,
                        url=f"http://127.0.0.1:{port}/{status}/chat/completions",
                        headers={"Content-Type": "application/json", "Authorization": "Bearer secret-key"},
                        judge_config=JudgeModelConfig(model="example/judge-vlm"),
                        clip_id="c1",
                        prompt="p",
                        video_data_url="data:video/mp4;base64,AA==",
                        baseline_prompt_label="a",
                        max_attempts=2,
                        initial_backoff_s=0.05,
                        max_backoff_s=1.0,
                        sleep=fake_sleep,
                    )

                ok = await request(429)
                assert (ok.status, ok.winner, ok.confidence) == ("judged", "tie", 1.0)
                assert attempts[429] == 2
                assert slept == pytest.approx([0.1])

                for status in (301, 307, 308, 400, 401, 403, 404, 405, 407, 422):
                    error = EndpointConfigurationError if status in (401, 403, 404) else EndpointRequestError
                    with pytest.raises(error, match=f"HTTP {status}") as exc:
                        await request(status)
                    assert attempts[status] == 1
                    assert "127.0.0.1" not in str(exc.value)
                    assert "secret-key" not in str(exc.value)

                with pytest.raises(EndpointTransientError, match="failed after 2 attempt") as trans_exc:
                    await request(503)
                assert attempts[503] == 2
                assert "127.0.0.1" not in str(trans_exc.value)

                rejected = await request(413)
                assert attempts[413] == 1
                assert rejected.status == "judge_failed"
                assert rejected.error_type == "PayloadTooLargeError"
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_waiting_clips_are_not_encoded(
    config: ResolvedCaptionJudgeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The actor acquires a request slot before allocating each base64 data URL."""
    profile = tmp_path / "profile.yaml"
    profile.write_text("endpoints:\n  default:\n    base_url: https://example.com/v1\n", encoding="utf-8")
    monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(profile))
    cfg = ResolvedCaptionJudgeConfig.resolve_data(
        config.model_dump(), overrides=["execution.max_concurrent_requests=1"]
    )
    events: list[str] = []
    encode = judge.base64.b64encode

    def record_encoding(data: bytes) -> bytes:
        events.append(f"encode {data.decode()}")
        return encode(data)

    async def request(_session: aiohttp.ClientSession, *, clip_id: str, **_kwargs: object) -> JudgmentOutcome:
        await asyncio.sleep(0)
        events.append(f"finish {clip_id}")
        return JudgmentOutcome(status="judge_failed", error_type="ContentFilterError", error_message="Blocked")

    monkeypatch.setattr(judge.base64, "b64encode", record_encoding)
    monkeypatch.setattr(judge, "request_clip_judgment", request)
    rows = [
        {
            "clip_id": clip_id,
            "pre_judge_status": "judge_candidate",
            "baseline_caption": "a",
            "candidate_caption": "b",
            "media_bytes": clip_id.encode(),
        }
        for clip_id in ("one", "two")
    ]
    actor = judge.CaptionJudgeActor(config=cfg, digest=judge_contract_digest(cfg), result_schema=RESULT_SCHEMA)
    try:
        actor(pa.Table.from_pylist(rows, schema=judge.FETCHED_SCHEMA))
    finally:
        actor.close()
    assert events == ["encode one", "finish one", "encode two", "finish two"]


def test_fetch_judge_media_actor_skips_preclassified_and_enforces_error_boundaries(tmp_path: Path) -> None:
    """FetchJudgeMediaActor skips non-candidates, records missing media, and raises on execution size caps."""
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"0123456789")
    execution = CaptionJudgeExecutionConfig(media_max_bytes=16, media_attempts=1)
    actor = FetchJudgeMediaActor(execution=execution)

    # Pre-classified row does not touch storage even with a nonexistent path.
    skipped = actor.fetch_row(
        {
            "clip_id": "u1",
            "pre_judge_status": "unchanged",
            "clip_uri": str(tmp_path / "missing.mp4"),
            "clip_size_bytes": 10,
        }
    )
    assert skipped["media_bytes"] is None
    assert skipped["media_error_type"] is None

    # Valid sized candidate fetches bytes cleanly.
    ok = actor.fetch_row(
        {
            "clip_id": "ok1",
            "pre_judge_status": "judge_candidate",
            "clip_uri": str(clip_path),
            "clip_size_bytes": 10,
        }
    )
    assert ok["media_bytes"] == b"0123456789"
    assert ok["media_error_type"] is None

    # Unsized candidate works too.
    unsized = actor.fetch_row(
        {
            "clip_id": "ok2",
            "pre_judge_status": "judge_candidate",
            "clip_uri": str(clip_path),
            "clip_size_bytes": None,
        }
    )
    assert unsized["media_bytes"] == b"0123456789"

    # Missing file becomes recorded terminal media error.
    missing = actor.fetch_row(
        {
            "clip_id": "miss1",
            "pre_judge_status": "judge_candidate",
            "clip_uri": str(tmp_path / "does_not_exist.mp4"),
            "clip_size_bytes": 10,
        }
    )
    assert missing["media_bytes"] is None
    assert missing["media_error_type"] == "MediaObjectError"

    # Exceeding execution.media_max_bytes raises MediaSizeLimitError so the limit can be raised on resume.
    tight_actor = FetchJudgeMediaActor(execution=CaptionJudgeExecutionConfig(media_max_bytes=4, media_attempts=1))
    with pytest.raises(MediaSizeLimitError):
        tight_actor.fetch_row(
            {
                "clip_id": "big1",
                "pre_judge_status": "judge_candidate",
                "clip_uri": str(clip_path),
                "clip_size_bytes": 10,
            }
        )
