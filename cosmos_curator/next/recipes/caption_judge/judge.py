# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Neutral A/B prompt construction, structured verdict parsing, media fetch, and CPU endpoint judge actors."""

import asyncio
import base64
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Final, Literal

import aiohttp
import pyarrow as pa
import ray
from pydantic import BaseModel, ConfigDict, Field, field_validator

from cosmos_curator.core.utils import environment
from cosmos_curator.core.utils.config.config import resolve_config_file_path
from cosmos_curator.next.core.ray_autoscaling import actor_pool_ceiling, configure_download_actor_autoscaling
from cosmos_curator.next.inference.chat_completions import (
    ChatSession,
    EndpointRequestError,
    RetryableResponseError,
    parse_chat_completion,
    post_chat_completion,
    video_chat_payload,
)
from cosmos_curator.next.media.fetch import FetchMediaBytes, MediaFetch
from cosmos_curator.next.recipes.caption_judge.config import (
    CaptionJudgeExecutionConfig,
    JudgeModelConfig,
    ResolvedCaptionJudgeConfig,
)
from cosmos_curator.next.recipes.caption_judge.contracts import (
    HTTP_PAYLOAD_TOO_LARGE,
    INPUT_SCHEMA,
    JudgmentOutcome,
    PromptLabel,
    Winner,
    baseline_prompt_label_for_clip,
    build_judgment_row,
    build_pre_classified_row,
)

_MEDIA_FETCH_RESOURCES: Final = {environment.CURATOR_IO_RESOURCE_NAME: 1.0}

FETCHED_SCHEMA: Final = pa.schema(
    [
        *INPUT_SCHEMA,
        pa.field("media_bytes", pa.large_binary()),
        pa.field("media_error_type", pa.string()),
        pa.field("media_error_message", pa.large_string()),
    ]
)


class JudgeVerdict(BaseModel):
    """Validated structured verdict returned by the pairwise caption judge."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    winner: Literal["a", "b", "tie"]
    confidence: float = Field(strict=True, ge=0.0, le=1.0)
    reason: str
    a_errors: list[str] = Field(default_factory=list)
    b_errors: list[str] = Field(default_factory=list)

    @field_validator("winner", mode="before")
    @classmethod
    def _normalize_winner(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("reason")
    @classmethod
    def _require_reason(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            msg = "Judge verdict reason must be non-empty"
            raise ValueError(msg)
        return stripped

    @field_validator("a_errors", "b_errors")
    @classmethod
    def _clean_errors(cls, values: list[str]) -> list[str]:
        return [item.strip() for item in values if item.strip()]


@dataclass(frozen=True, kw_only=True)
class MappedVerdict:
    """Judge verdict mapped from neutral Caption A / Caption B labels back to baseline / candidate."""

    winner: Winner
    confidence: float
    reason: str
    baseline_errors: list[str]
    candidate_errors: list[str]


def build_judge_prompt(
    *,
    instruction: str,
    baseline_caption: str,
    candidate_caption: str,
    baseline_prompt_label: PromptLabel,
) -> str:
    """Build the neutral Caption A / Caption B judging prompt without revealing side semantics."""
    if baseline_prompt_label == "a":
        caption_a, caption_b = baseline_caption, candidate_caption
    else:
        caption_a, caption_b = candidate_caption, baseline_caption
    return f"{instruction.strip()}\n\nCaption A:\n{caption_a}\n\nCaption B:\n{caption_b}"


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            msg = f"Duplicate JSON key in judge verdict: {key!r}"
            raise ValueError(msg)
        result[key] = value
    return result


def parse_judge_verdict(raw: str) -> JudgeVerdict:
    """Parse a judge response as one JSON object, accepting plain JSON or markdown-fenced JSON."""
    text = raw.strip()
    # Some models introduce a single fenced answer. Never pick a verdict out of an array or several answers.
    fenced = re.fullmatch(r"(?:[^`{}\[\]]*\n)?```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.IGNORECASE | re.DOTALL)
    document = fenced[1] if fenced else text
    # Pydantic rejects invalid Unicode escapes but silently keeps the last value for a repeated key.
    verdict = JudgeVerdict.model_validate_json(document)
    json.loads(document, object_pairs_hook=_unique_json_object)
    return verdict


def map_verdict_to_sides(verdict: JudgeVerdict, *, baseline_prompt_label: PromptLabel) -> MappedVerdict:
    """Map neutral ``a`` / ``b`` labels back to canonical ``baseline`` / ``candidate`` outcomes."""
    if baseline_prompt_label == "a":
        winner_map: dict[Literal["a", "b", "tie"], Winner] = {"a": "baseline", "b": "candidate", "tie": "tie"}
        baseline_errors, candidate_errors = list(verdict.a_errors), list(verdict.b_errors)
    else:
        winner_map = {"a": "candidate", "b": "baseline", "tie": "tie"}
        baseline_errors, candidate_errors = list(verdict.b_errors), list(verdict.a_errors)
    return MappedVerdict(
        winner=winner_map[verdict.winner],
        confidence=float(verdict.confidence),
        reason=verdict.reason,
        baseline_errors=baseline_errors,
        candidate_errors=candidate_errors,
    )


def build_chat_completions_payload(
    judge_config: JudgeModelConfig,
    *,
    prompt: str,
    video_data_url: str,
) -> dict[str, Any]:
    """Build one OpenAI-compatible multimodal chat-completions JSON request body."""
    return video_chat_payload(
        model=judge_config.model,
        prompt=prompt,
        video_data_url=video_data_url,
        sampling=judge_config.normalized_sampling(),
    )


def parse_judge_http_response(
    body: object,
    *,
    baseline_prompt_label: PromptLabel,
) -> JudgmentOutcome:
    """Normalize an HTTP 200 chat-completions response into a validated verdict or terminal failure."""
    choice = parse_chat_completion(body)
    if choice.finish_reason == "content_filter" or choice.refusal is not None:
        detail = choice.refusal or "Judge endpoint blocked response (finish_reason='content_filter')"
        return JudgmentOutcome(
            status="judge_failed",
            response_model_id=choice.response_model_id,
            finish_reason=choice.finish_reason,
            prompt_token_count=choice.prompt_token_count,
            generated_token_count=choice.generated_token_count,
            error_type="ContentFilterError",
            error_message=detail,
        )

    text = choice.text
    if not text:
        if choice.finish_reason == "length":
            return JudgmentOutcome(
                status="judge_invalid_response",
                response_model_id=choice.response_model_id,
                finish_reason=choice.finish_reason,
                prompt_token_count=choice.prompt_token_count,
                generated_token_count=choice.generated_token_count,
                error_type="JudgeTruncatedResponseError",
                error_message=(
                    "Judge reached max_tokens (finish_reason='length') before emitting verdict JSON; "
                    "increase judge.sampling.max_tokens or lower judge.sampling.reasoning_effort"
                ),
                raw_response="",
            )
        msg = "Endpoint returned empty judge content"
        raise RetryableResponseError(msg)

    try:
        verdict = parse_judge_verdict(text)
    except ValueError as exc:
        err_type = "JudgeTruncatedResponseError" if choice.finish_reason == "length" else "JudgeInvalidResponseError"
        return JudgmentOutcome(
            status="judge_invalid_response",
            response_model_id=choice.response_model_id,
            finish_reason=choice.finish_reason,
            prompt_token_count=choice.prompt_token_count,
            generated_token_count=choice.generated_token_count,
            error_type=err_type,
            error_message=f"Judge returned an invalid verdict: {exc}",
            raw_response=text,
        )

    mapped = map_verdict_to_sides(verdict, baseline_prompt_label=baseline_prompt_label)
    return JudgmentOutcome(
        status="judged",
        winner=mapped.winner,
        confidence=mapped.confidence,
        reason=mapped.reason,
        baseline_errors=mapped.baseline_errors,
        candidate_errors=mapped.candidate_errors,
        response_model_id=choice.response_model_id,
        finish_reason=choice.finish_reason,
        prompt_token_count=choice.prompt_token_count,
        generated_token_count=choice.generated_token_count,
    )


async def request_clip_judgment(  # noqa: PLR0913 -- explicit HTTP request, retry, and test hooks
    session: aiohttp.ClientSession,
    *,
    url: str,
    headers: Mapping[str, str],
    judge_config: JudgeModelConfig,
    clip_id: str,
    prompt: str,
    video_data_url: str,
    baseline_prompt_label: PromptLabel,
    max_attempts: int,
    initial_backoff_s: float,
    max_backoff_s: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> JudgmentOutcome:
    """Issue one clip's pairwise judge request with bounded retries on transient faults."""
    try:
        return await post_chat_completion(
            session,
            url=url,
            headers=headers,
            clip_id=clip_id,
            payload=build_chat_completions_payload(judge_config, prompt=prompt, video_data_url=video_data_url),
            parse_response=partial(parse_judge_http_response, baseline_prompt_label=baseline_prompt_label),
            max_attempts=max_attempts,
            initial_backoff_s=initial_backoff_s,
            max_backoff_s=max_backoff_s,
            sleep=sleep,
        )
    except EndpointRequestError as exc:
        # A 400 or 422 can reject the model or sampling settings for every clip.
        if exc.status != HTTP_PAYLOAD_TOO_LARGE:
            raise
        return JudgmentOutcome(
            status="judge_failed",
            error_type="PayloadTooLargeError",
            error_message="HTTP 413 Payload Too Large",
        )


class FetchJudgeMediaActor:
    """Fetch candidate clip MP4 bytes via shared ``MediaFetch`` only for ``judge_candidate`` rows."""

    def __init__(self, *, execution: CaptionJudgeExecutionConfig) -> None:
        """Create shared ``FetchMediaBytes`` delegates for sized and unsized clip rows."""
        fetch = MediaFetch(
            uri_column="clip_uri",
            max_bytes=execution.media_max_bytes,
            on_object_error="record",
            storage_profile=execution.storage_profile,
            max_attempts=execution.media_attempts,
            concurrency=execution.media_concurrency,
        )
        self._unsized_fetcher = FetchMediaBytes(fetch)
        self._sized_fetcher = FetchMediaBytes(fetch.model_copy(update={"expected_size_column": "clip_size_bytes"}))

    def fetch_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """Fetch one clip row or pass pre-classified rows through without storage I/O."""
        if row["pre_judge_status"] != "judge_candidate":
            return row | {"media_bytes": None, "media_error_type": None, "media_error_message": None}
        fetcher = self._sized_fetcher if row.get("clip_size_bytes") is not None else self._unsized_fetcher
        fetched = fetcher(row)
        media_error = fetched.pop("media_error", None)
        if media_error is not None:
            return fetched | {
                "media_error_type": str(media_error["type"]),
                "media_error_message": str(media_error["message"]),
            }
        return fetched | {"media_error_type": None, "media_error_message": None}

    def __call__(self, batch: pa.Table) -> pa.Table:
        """Return one batch with uniform ``FETCHED_SCHEMA`` regardless of per-row fetch outcomes."""
        rows = [self.fetch_row(row) for row in batch.to_pylist()]
        return pa.Table.from_pylist(rows, schema=FETCHED_SCHEMA)


class CaptionJudgeActor:
    """CPU-only Ray Data actor driving bounded concurrent pairwise judge requests.

    Resolves endpoint credentials locally inside each actor incarnation so
    neither secrets nor endpoint URLs are pickled into Ray task graphs.
    """

    def __init__(
        self,
        *,
        config: ResolvedCaptionJudgeConfig,
        digest: str,
        result_schema: pa.Schema,
    ) -> None:
        """Resolve runtime endpoint credentials and prepare the actor's async runner."""
        self._config = config
        self._digest = digest
        self._result_schema = result_schema
        self._client = ChatSession(
            config.execution.endpoint_profile,
            max_concurrent_requests=config.execution.max_concurrent_requests,
            request_timeout_s=config.execution.request_timeout_s,
            connect_timeout_s=config.execution.connect_timeout_s,
        )

    async def _judge_row(self, row: dict[str, Any], session: aiohttp.ClientSession) -> dict[str, Any]:
        media_bytes = row.pop("media_bytes", None)
        media_error_type = row.pop("media_error_type", None)
        media_error_message = row.pop("media_error_message", None)
        if row["pre_judge_status"] != "judge_candidate":
            return build_pre_classified_row(row, config=self._config, digest=self._digest)
        if media_error_type is not None:
            return build_judgment_row(
                row,
                config=self._config,
                digest=self._digest,
                outcome=JudgmentOutcome(
                    status="media_error",
                    error_type=str(media_error_type),
                    error_message=str(media_error_message or media_error_type),
                ),
            )
        if not isinstance(media_bytes, (bytes, bytearray)) or not media_bytes:
            msg = f"Successful media fetch for clip {row['clip_id']!r} must provide non-empty MP4 bytes"
            raise TypeError(msg)

        clip_id = str(row["clip_id"])
        baseline_label = baseline_prompt_label_for_clip(
            clip_id,
            presentation_order=self._config.judge.presentation_order,
        )
        prompt = build_judge_prompt(
            instruction=self._config.judge.prompt,
            baseline_caption=str(row["baseline_caption"]),
            candidate_caption=str(row["candidate_caption"]),
            baseline_prompt_label=baseline_label,
        )
        video_data_url = f"data:video/mp4;base64,{base64.b64encode(bytes(media_bytes)).decode('ascii')}"
        del media_bytes

        outcome = await request_clip_judgment(
            session,
            url=self._client.url,
            headers=self._client.headers,
            judge_config=self._config.judge,
            clip_id=clip_id,
            prompt=prompt,
            video_data_url=video_data_url,
            baseline_prompt_label=baseline_label,
            max_attempts=self._config.execution.max_request_attempts,
            initial_backoff_s=self._config.execution.retry_initial_backoff_s,
            max_backoff_s=self._config.execution.retry_max_backoff_s,
        )
        return build_judgment_row(
            row,
            config=self._config,
            digest=self._digest,
            outcome=outcome,
            baseline_prompt_label=baseline_label,
        )

    def __call__(self, batch: pa.Table) -> pa.Table:
        """Judge one Arrow batch of clips and return canonical terminal judgment rows."""
        terminal_rows = self._client.run_batch(batch.to_pylist(), self._judge_row)
        return pa.Table.from_pylist(terminal_rows, schema=self._result_schema)

    def close(self) -> None:
        """Release this worker's HTTP session and event loop."""
        self._client.close()


def judge_items(
    items: ray.data.Dataset,
    *,
    config: ResolvedCaptionJudgeConfig,
    digest: str,
    result_schema: pa.Schema,
    max_rows: int,
) -> ray.data.Dataset:
    """Fetch candidate clip media via ``MediaFetch`` and run hosted pairwise judging on CPU actors."""
    config_file = resolve_config_file_path()
    if config_file is None:
        msg = "Hosted caption judging requires a runtime cosmos-curator config file"
        raise FileNotFoundError(msg)
    actor_env_vars = {environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR: str(config_file.absolute())}

    execution = config.execution
    configure_download_actor_autoscaling(items.context)
    fetched = items.map_batches(
        FetchJudgeMediaActor,
        batch_format="pyarrow",
        batch_size=1,
        fn_constructor_kwargs={"execution": execution},
        num_cpus=0.25,
        resources=_MEDIA_FETCH_RESOURCES,
        compute=ray.data.ActorPoolStrategy(
            min_size=1,
            max_size=None if execution.media_concurrency == "auto" else execution.media_concurrency,
            max_tasks_in_flight_per_actor=1,
            max_concurrent_calls_per_actor=1,
        ),
    )

    ceiling = actor_pool_ceiling(
        execution.judge_concurrency,
        rows=max_rows,
        batch_size=execution.judge_batch_size,
    )
    # One block per actor call bounds in-flight MP4 memory per actor, lets late CPU
    # workers claim queued blocks, and limits replay on actor loss.
    batches = fetched.repartition(target_num_rows_per_block=execution.judge_batch_size, strict=True)
    return batches.map_batches(
        CaptionJudgeActor,
        batch_format="pyarrow",
        batch_size=execution.judge_batch_size,
        fn_constructor_kwargs={
            "config": config,
            "digest": digest,
            "result_schema": result_schema,
        },
        num_cpus=execution.judge_cpus,
        runtime_env={"env_vars": actor_env_vars},
        compute=ray.data.ActorPoolStrategy(
            min_size=1,
            max_size=ceiling,
            max_concurrent_calls_per_actor=1,
        ),
    )
