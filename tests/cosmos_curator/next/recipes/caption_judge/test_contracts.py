# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Curator Next ``caption-judge`` result contracts and terminal validation."""

from functools import partial
from typing import Any

import pytest

from cosmos_curator.next.recipes.caption_judge.config import ResolvedCaptionJudgeConfig
from cosmos_curator.next.recipes.caption_judge.contracts import (
    MAX_RAW_RESPONSE_CHARS,
    JudgmentOutcome,
    baseline_prompt_label_for_clip,
    build_judgment_row,
    judge_contract_digest,
    normalized_judge_contract,
    validate_judgment_row,
)


def _sample_item(clip_id: str = "clip-00") -> dict[str, Any]:
    return {
        "clip_id": clip_id,
        "pre_judge_status": "judge_candidate",
        "pre_judge_error_type": None,
        "pre_judge_reason": None,
        "clip_uri": "/data/clip-00.mp4",
        "clip_size_bytes": 128,
        "baseline_caption": "A red car.",
        "candidate_caption": "A red sedan on a wet road.",
        "baseline_caption_status": "success",
        "candidate_caption_status": "success",
        "baseline_caption_model_id": "baseline-model",
        "candidate_caption_model_id": "candidate-model",
    }


def test_contract_digest_separates_result_defining_settings_from_execution(
    config: ResolvedCaptionJudgeConfig,
) -> None:
    """Execution tuning and endpoint_profile never change the contract digest; judge/input changes do."""
    base_digest = judge_contract_digest(config)
    contract = normalized_judge_contract(config)
    assert "endpoint_profile" not in str(contract)
    assert contract["failure_policy"]["terminal_http_statuses"] == [413]

    retuned = ResolvedCaptionJudgeConfig.resolve_data(
        config.model_dump(mode="json"),
        overrides=[
            "execution.endpoint_profile=other_profile",
            "execution.judge_concurrency=16",
            "execution.request_timeout_s=60.0",
            "execution.max_items=3",
        ],
    )
    assert judge_contract_digest(retuned) == base_digest

    for override in (
        "judge.model=example/judge-vlm-v2",
        "judge.sampling.reasoning_effort=high",
        "judge.presentation_order=baseline_first",
        "judge.prompt=Custom prompt",
        "input.candidate.caption_field=other_caption_col",
    ):
        changed = ResolvedCaptionJudgeConfig.resolve_data(config.model_dump(mode="json"), overrides=[override])
        assert judge_contract_digest(changed) != base_digest, override


def test_deterministic_swap_balances_labels_and_baseline_first_pins_a() -> None:
    """deterministic_swap is deterministic and produces both 'a' and 'b' across clip IDs."""
    labels = [
        baseline_prompt_label_for_clip(f"clip-{i:03d}", presentation_order="deterministic_swap") for i in range(40)
    ]
    assert set(labels) == {"a", "b"}
    assert labels == [
        baseline_prompt_label_for_clip(f"clip-{i:03d}", presentation_order="deterministic_swap") for i in range(40)
    ]
    assert all(
        baseline_prompt_label_for_clip(f"clip-{i:03d}", presentation_order="baseline_first") == "a" for i in range(10)
    )


def test_validate_judgment_row_accepts_all_valid_terminal_states(config: ResolvedCaptionJudgeConfig) -> None:
    """Every documented terminal status validates cleanly."""
    digest = judge_contract_digest(config)
    item = _sample_item()

    build = partial(build_judgment_row, config=config, digest=digest)
    valid_rows = [
        build(
            item,
            baseline_prompt_label="b",
            outcome=JudgmentOutcome(
                status="judged",
                winner="candidate",
                confidence=0.85,
                reason="More accurate visual detail.",
                baseline_errors=["misses wet road"],
                candidate_errors=[],
                response_model_id="example/judge-vlm",
                finish_reason="stop",
                prompt_token_count=100,
                generated_token_count=45,
            ),
        ),
        build(
            item | {"candidate_caption": item["baseline_caption"], "clip_uri": None},
            outcome=JudgmentOutcome(status="unchanged"),
        ),
        build(
            item | {"baseline_caption": None},
            outcome=JudgmentOutcome(
                status="not_comparable", error_type="MissingCaptionError", error_message="Missing baseline caption"
            ),
        ),
        build(
            item | {"candidate_caption": None, "candidate_caption_status": "error"},
            outcome=JudgmentOutcome(
                status="input_terminal_error", error_type="InputCaptionError", error_message="Candidate caption error"
            ),
        ),
        build(
            item,
            outcome=JudgmentOutcome(
                status="media_error", error_type="MediaNotFoundError", error_message="Object missing"
            ),
        ),
        build(
            item,
            baseline_prompt_label="a",
            outcome=JudgmentOutcome(status="judge_failed", error_type="ContentFilterError", error_message="Blocked"),
        ),
        build(
            item,
            baseline_prompt_label="a",
            outcome=JudgmentOutcome(
                status="judge_invalid_response",
                error_type="JudgeInvalidResponseError",
                error_message="No JSON object found",
                raw_response="x" * (MAX_RAW_RESPONSE_CHARS + 50),
            ),
        ),
    ]
    for row in valid_rows:
        validate_judgment_row(row, config=config, digest=digest)

    invalid_resp = valid_rows[-1]["raw_judge_response"]
    assert isinstance(invalid_resp, str)
    assert invalid_resp.endswith("...<truncated>")
    assert len(invalid_resp) == MAX_RAW_RESPONSE_CHARS + len("...<truncated>")


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    [
        ({"contract_digest": "wrong"}, "incompatible contract field"),
        ({"status": "bogus"}, "unsupported status"),
        ({"baseline_caption": None}, "two non-blank captions"),
        ({"candidate_caption": "  "}, "two non-blank captions"),
        ({"candidate_caption": "A red car."}, "different captions"),
        ({"clip_uri": None}, "non-blank clip_uri"),
        ({"clip_uri": "   "}, "non-blank clip_uri"),
        ({"winner": "a"}, "winner must be baseline, candidate, or tie"),
        ({"confidence": 1.5}, "confidence must be finite"),
        ({"confidence": float("nan")}, "confidence must be finite"),
        ({"reason": "   "}, "non-empty reason"),
        ({"baseline_errors": None}, "baseline_errors must be a list"),
        ({"error_type": "Oops"}, "null error_type"),
        ({"raw_judge_response": "raw"}, "must not persist raw_judge_response"),
    ],
)
def test_validate_judgment_row_rejects_malformed_judged_rows(
    config: ResolvedCaptionJudgeConfig,
    mutation: dict[str, Any],
    pattern: str,
) -> None:
    """Malformed judged rows fail validation before checkpointing or publication."""
    digest = judge_contract_digest(config)
    row = build_judgment_row(
        _sample_item(),
        config=config,
        digest=digest,
        baseline_prompt_label="a",
        outcome=JudgmentOutcome(
            status="judged",
            winner="tie",
            confidence=0.5,
            reason="Equivalent.",
            baseline_errors=[],
            candidate_errors=[],
        ),
    )
    row.update(mutation)

    with pytest.raises(ValueError, match=pattern):
        validate_judgment_row(row, config=config, digest=digest)


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    [
        ({"candidate_caption": "A different caption."}, "identical captions"),
        ({"baseline_caption": None, "candidate_caption": None}, "two non-blank captions"),
        ({"baseline_caption": " ", "candidate_caption": " "}, "two non-blank captions"),
        ({"winner": "tie"}, "null verdict"),
    ],
)
def test_validate_judgment_row_rejects_malformed_unchanged_rows(
    config: ResolvedCaptionJudgeConfig, mutation: dict[str, Any], pattern: str
) -> None:
    """Only matching, non-blank captions can bypass judgment as unchanged."""
    digest = judge_contract_digest(config)
    item = _sample_item()
    row = build_judgment_row(
        item | {"candidate_caption": item["baseline_caption"]},
        config=config,
        digest=digest,
        outcome=JudgmentOutcome(status="unchanged"),
    )
    with pytest.raises(ValueError, match=pattern):
        validate_judgment_row(row | mutation, config=config, digest=digest)


def test_validate_judgment_row_rejects_error_row_missing_diagnostics(config: ResolvedCaptionJudgeConfig) -> None:
    """Error statuses require non-empty error_type and error_message."""
    digest = judge_contract_digest(config)
    bad = build_judgment_row(
        _sample_item(), config=config, digest=digest, outcome=JudgmentOutcome(status="judge_failed")
    )
    with pytest.raises(ValueError, match="requires non-empty error_type"):
        validate_judgment_row(bad, config=config, digest=digest)
