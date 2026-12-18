# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical schemas, result contract digest, verdict mapping, and terminal validation for ``caption-judge``."""

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

import pyarrow as pa

from cosmos_curator.next.recipes.caption_judge.config import PresentationOrder, ResolvedCaptionJudgeConfig
from cosmos_curator.next.utils.identity import canonical_digest

JUDGMENT_SCHEMA_VERSION: Final = 1
HTTP_PAYLOAD_TOO_LARGE: Final = 413
MAX_RAW_RESPONSE_CHARS: Final = 2_000
MAX_ERROR_MESSAGE_CHARS: Final = 4_096

PreJudgeStatus = Literal["judge_candidate", "unchanged", "terminal_error", "not_comparable"]
JudgmentStatus = Literal[
    "judged",
    "unchanged",
    "not_comparable",
    "input_terminal_error",
    "media_error",
    "judge_failed",
    "judge_invalid_response",
]
Winner = Literal["baseline", "candidate", "tie"]
PromptLabel = Literal["a", "b"]

TERMINAL_STATUSES: Final = frozenset(
    {
        "judged",
        "unchanged",
        "not_comparable",
        "input_terminal_error",
        "media_error",
        "judge_failed",
        "judge_invalid_response",
    }
)
VALID_WINNERS: Final = frozenset({"baseline", "candidate", "tie"})
VALID_PROMPT_LABELS: Final = frozenset({"a", "b"})

INPUT_SCHEMA: Final = pa.schema(
    [
        pa.field("clip_id", pa.string(), nullable=False),
        pa.field("pre_judge_status", pa.string(), nullable=False),
        pa.field("pre_judge_error_type", pa.string()),
        pa.field("pre_judge_reason", pa.large_string()),
        pa.field("clip_uri", pa.large_string()),
        pa.field("clip_size_bytes", pa.int64()),
        pa.field("baseline_caption", pa.large_string()),
        pa.field("candidate_caption", pa.large_string()),
        pa.field("baseline_caption_status", pa.string()),
        pa.field("candidate_caption_status", pa.string()),
        pa.field("baseline_caption_model_id", pa.string()),
        pa.field("candidate_caption_model_id", pa.string()),
    ]
)

RESULT_SCHEMA: Final = pa.schema(
    [
        pa.field("clip_id", pa.string(), nullable=False),
        pa.field("judgment_schema_version", pa.int32(), nullable=False),
        pa.field("contract_digest", pa.string(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("winner", pa.string()),
        pa.field("confidence", pa.float64()),
        pa.field("reason", pa.large_string()),
        pa.field("baseline_errors", pa.list_(pa.large_string())),
        pa.field("candidate_errors", pa.list_(pa.large_string())),
        pa.field("baseline_prompt_label", pa.string()),
        pa.field("baseline_caption_field", pa.string(), nullable=False),
        pa.field("candidate_caption_field", pa.string(), nullable=False),
        pa.field("baseline_caption_model_id", pa.string()),
        pa.field("candidate_caption_model_id", pa.string()),
        pa.field("baseline_caption_status", pa.string()),
        pa.field("candidate_caption_status", pa.string()),
        pa.field("baseline_caption", pa.large_string()),
        pa.field("candidate_caption", pa.large_string()),
        pa.field("clip_uri", pa.large_string()),
        pa.field("judge_model_id", pa.string(), nullable=False),
        pa.field("judge_response_model_id", pa.string()),
        pa.field("judge_finish_reason", pa.string()),
        pa.field("judge_prompt_token_count", pa.int64()),
        pa.field("judge_generated_token_count", pa.int64()),
        pa.field("error_type", pa.string()),
        pa.field("error_message", pa.large_string()),
        pa.field("raw_judge_response", pa.large_string()),
    ]
)


def baseline_prompt_label_for_clip(clip_id: str, *, presentation_order: PresentationOrder) -> PromptLabel:
    """Deterministically assign baseline to neutral Caption A or Caption B for one ``clip_id``."""
    if presentation_order == "baseline_first":
        return "a"
    digest = canonical_digest({"clip_id": clip_id})
    return "a" if int(digest[:2], 16) % 2 == 0 else "b"


def normalized_judge_contract(config: ResolvedCaptionJudgeConfig) -> dict[str, Any]:
    """Return every result-defining setting, excluding endpoint profiles, credentials, and execution tuning."""
    return {
        "judgment_schema_version": JUDGMENT_SCHEMA_VERSION,
        "input": {
            "baseline": {
                "clips_lance_uri": config.input.baseline.clips_lance_uri,
                "caption_field": config.input.baseline.caption_field,
                "metadata_field": config.input.baseline.metadata_field,
            },
            "candidate": {
                "clips_lance_uri": config.input.candidate.clips_lance_uri,
                "caption_field": config.input.candidate.caption_field,
                "metadata_field": config.input.candidate.metadata_field,
            },
        },
        "judge": {
            "model": config.judge.model,
            "prompt": config.judge.prompt,
            "presentation_order": config.judge.presentation_order,
            "verdict": "single_json_object_unique_keys_numeric_confidence",
            "sampling": config.judge.normalized_sampling(),
            "video": {
                "container": "exact_clip_mp4",
                "transport": "video_url_data_url",
                "source_side": "candidate",
            },
        },
        "failure_policy": {
            "pre_judge_not_comparable": "terminal_error",
            "pre_judge_terminal_error": "terminal_error",
            "item_media": "terminal_error",
            "terminal_http_statuses": [HTTP_PAYLOAD_TOO_LARGE],
            "other_http_failures": "fail_phase",
            "content_filter_or_refusal": "terminal_error",
            "pending_video_caption": "fail_discovery",
            "invalid_or_truncated_verdict": "terminal_error",
            "endpoint_auth_or_routing": "fail_phase",
            "transient_endpoint_exhausted": "fail_phase",
            "media_size_limit_exceeded": "fail_phase",
        },
    }


def judge_contract_digest(config: ResolvedCaptionJudgeConfig) -> str:
    """Hash the normalized caption-judge result contract with canonical JSON rules."""
    return canonical_digest(normalized_judge_contract(config))


def truncate_text(text: str | None, *, limit: int) -> str | None:
    """Bound persisted diagnostics and raw judge responses cleanly."""
    if text is None or len(text) <= limit:
        return text
    return text[:limit] + "...<truncated>"


@dataclass(frozen=True, kw_only=True)
class JudgmentOutcome:
    """A terminal verdict, skipped comparison, or per-clip failure."""

    status: JudgmentStatus
    winner: Winner | None = None
    confidence: float | None = None
    reason: str | None = None
    baseline_errors: list[str] | None = None
    candidate_errors: list[str] | None = None
    response_model_id: str | None = None
    finish_reason: str | None = None
    prompt_token_count: int | None = None
    generated_token_count: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    raw_response: str | None = None


def build_judgment_row(
    item: Mapping[str, Any],
    *,
    config: ResolvedCaptionJudgeConfig,
    digest: str,
    outcome: JudgmentOutcome,
    baseline_prompt_label: PromptLabel | None = None,
) -> dict[str, Any]:
    """Build one canonical terminal judgment row for a discovered clip item."""
    return {
        "clip_id": str(item["clip_id"]),
        "judgment_schema_version": JUDGMENT_SCHEMA_VERSION,
        "contract_digest": digest,
        "status": outcome.status,
        "winner": outcome.winner,
        "confidence": outcome.confidence,
        "reason": outcome.reason,
        "baseline_errors": outcome.baseline_errors,
        "candidate_errors": outcome.candidate_errors,
        "baseline_prompt_label": baseline_prompt_label,
        "baseline_caption_field": config.input.baseline.caption_field,
        "candidate_caption_field": config.input.candidate.caption_field,
        "baseline_caption_model_id": item.get("baseline_caption_model_id"),
        "candidate_caption_model_id": item.get("candidate_caption_model_id"),
        "baseline_caption_status": item.get("baseline_caption_status"),
        "candidate_caption_status": item.get("candidate_caption_status"),
        "baseline_caption": item.get("baseline_caption"),
        "candidate_caption": item.get("candidate_caption"),
        "clip_uri": item.get("clip_uri"),
        "judge_model_id": config.judge.model,
        "judge_response_model_id": outcome.response_model_id,
        "judge_finish_reason": outcome.finish_reason,
        "judge_prompt_token_count": outcome.prompt_token_count,
        "judge_generated_token_count": outcome.generated_token_count,
        "error_type": outcome.error_type,
        "error_message": truncate_text(outcome.error_message, limit=MAX_ERROR_MESSAGE_CHARS),
        "raw_judge_response": truncate_text(outcome.raw_response, limit=MAX_RAW_RESPONSE_CHARS),
    }


def build_pre_classified_row(
    item: Mapping[str, Any],
    *,
    config: ResolvedCaptionJudgeConfig,
    digest: str,
) -> dict[str, Any]:
    """Convert a pre-classified work item (``unchanged``, ``terminal_error``, or ``not_comparable``) into a result."""
    pre_status = item["pre_judge_status"]
    if pre_status == "unchanged":
        outcome = JudgmentOutcome(status="unchanged")
    elif pre_status == "terminal_error":
        outcome = JudgmentOutcome(
            status="input_terminal_error",
            error_type=str(item.get("pre_judge_error_type") or "InputCaptionError"),
            error_message=str(item.get("pre_judge_reason") or "Input caption side recorded a terminal error"),
        )
    elif pre_status == "not_comparable":
        outcome = JudgmentOutcome(
            status="not_comparable",
            error_type=str(item.get("pre_judge_error_type") or "NotComparableError"),
            error_message=str(item.get("pre_judge_reason") or "Clip captions are not comparable"),
        )
    else:
        msg = f"Cannot build pre-classified row for pre_judge_status={pre_status!r}"
        raise ValueError(msg)
    return build_judgment_row(item, config=config, digest=digest, outcome=outcome)


def validate_judgment_row(
    row: Mapping[str, Any],
    *,
    config: ResolvedCaptionJudgeConfig,
    digest: str,
) -> None:
    """Validate one staged or published terminal judgment row against the selected contract."""
    clip_id = row.get("clip_id")
    if not isinstance(clip_id, str) or not clip_id:
        msg = "Judgment row requires a non-empty clip_id"
        raise ValueError(msg)
    expected = {
        "judgment_schema_version": JUDGMENT_SCHEMA_VERSION,
        "contract_digest": digest,
        "baseline_caption_field": config.input.baseline.caption_field,
        "candidate_caption_field": config.input.candidate.caption_field,
        "judge_model_id": config.judge.model,
    }
    mismatched = [key for key, value in expected.items() if row.get(key) != value]
    if mismatched:
        msg = f"Judgment row has incompatible contract field(s): {', '.join(mismatched)}"
        raise ValueError(msg)
    status = row.get("status")
    if status not in TERMINAL_STATUSES:
        msg = f"Judgment row has unsupported status {status!r}"
        raise ValueError(msg)
    _validate_optional_metadata(row)
    if status not in {"not_comparable", "input_terminal_error"}:
        _validate_caption_pair(row)
    if status == "judged":
        _validate_judged_fields(row)
    elif status == "unchanged":
        _validate_non_judged_fields(row, expect_error=False, allow_raw_response=False)
    else:
        _validate_non_judged_fields(row, expect_error=True, allow_raw_response=(status == "judge_invalid_response"))


def validate_judgment_batch(
    batch: pa.RecordBatch,
    *,
    config: ResolvedCaptionJudgeConfig,
    digest: str,
) -> None:
    """Validate every judgment row in a bounded publisher batch."""
    for row in batch.to_pylist():
        validate_judgment_row(row, config=config, digest=digest)


def expand_judgments(table: pa.Table) -> Iterator[pa.Table]:
    """Publish every validated 1-to-1 clip judgment row unchanged."""
    yield table


def _validate_optional_metadata(row: Mapping[str, Any]) -> None:
    for count_name in ("judge_prompt_token_count", "judge_generated_token_count"):
        count = row.get(count_name)
        if count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 0):
            msg = f"Judgment row {count_name} must be a non-negative integer or null"
            raise ValueError(msg)
    label = row.get("baseline_prompt_label")
    if label is not None and label not in VALID_PROMPT_LABELS:
        msg = f"Judgment row baseline_prompt_label must be 'a', 'b', or null, got {label!r}"
        raise ValueError(msg)


def _validate_caption_pair(row: Mapping[str, Any]) -> None:
    status = row["status"]
    baseline, candidate = row.get("baseline_caption"), row.get("candidate_caption")
    if any(not isinstance(text, str) or not text.strip() for text in (baseline, candidate)):
        msg = f"Row with status={status!r} requires two non-blank captions"
        raise ValueError(msg)
    if status == "unchanged":
        if baseline != candidate:
            msg = "Unchanged row requires identical captions"
            raise ValueError(msg)
        return
    if baseline == candidate:
        msg = f"Row with status={status!r} requires different captions"
        raise ValueError(msg)
    uri = row.get("clip_uri")
    if not isinstance(uri, str) or not uri.strip():
        msg = f"Row with status={status!r} requires a non-blank clip_uri"
        raise ValueError(msg)


def _validate_judged_fields(row: Mapping[str, Any]) -> None:
    if row.get("error_type") is not None or row.get("error_message") is not None:
        msg = "Judged row must have null error_type and error_message"
        raise ValueError(msg)
    if row.get("raw_judge_response") is not None:
        msg = "Judged row must not persist raw_judge_response"
        raise ValueError(msg)
    if row.get("winner") not in VALID_WINNERS:
        msg = f"Judged row winner must be baseline, candidate, or tie, got {row.get('winner')!r}"
        raise ValueError(msg)
    confidence = row.get("confidence")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not math.isfinite(confidence)
        or not 0.0 <= float(confidence) <= 1.0
    ):
        msg = f"Judged row confidence must be finite and within [0.0, 1.0], got {confidence!r}"
        raise ValueError(msg)
    reason = row.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        msg = "Judged row requires a non-empty reason"
        raise ValueError(msg)
    for err_col in ("baseline_errors", "candidate_errors"):
        errors = row.get(err_col)
        if not isinstance(errors, list) or any(not isinstance(item, str) for item in errors):
            msg = f"Judged row {err_col} must be a list of strings"
            raise ValueError(msg)
    if row.get("baseline_prompt_label") not in VALID_PROMPT_LABELS:
        msg = "Judged row requires baseline_prompt_label ('a' or 'b')"
        raise ValueError(msg)


def _validate_non_judged_fields(
    row: Mapping[str, Any],
    *,
    expect_error: bool,
    allow_raw_response: bool,
) -> None:
    verdict_fields = ("winner", "confidence", "reason", "baseline_errors", "candidate_errors")
    present_verdict = [name for name in verdict_fields if row.get(name) is not None]
    if present_verdict:
        msg = f"Non-judged row (status={row.get('status')!r}) must have null verdict field(s): {present_verdict}"
        raise ValueError(msg)
    if not allow_raw_response and row.get("raw_judge_response") is not None:
        msg = f"Row with status={row.get('status')!r} must have null raw_judge_response"
        raise ValueError(msg)
    error_type = row.get("error_type")
    error_message = row.get("error_message")
    if expect_error:
        if not isinstance(error_type, str) or not error_type or not isinstance(error_message, str) or not error_message:
            msg = f"Row with status={row.get('status')!r} requires non-empty error_type and error_message"
            raise ValueError(msg)
    elif error_type is not None or error_message is not None:
        msg = "Unchanged row must have null error_type and error_message"
        raise ValueError(msg)
