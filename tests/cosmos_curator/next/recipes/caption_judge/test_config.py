# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Curator Next ``caption-judge`` config resolution and validation."""

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from cosmos_curator.next.recipes.caption_judge.config import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_PRESENTATION_ORDER,
    DEFAULT_REASONING_EFFORT,
    ResolvedCaptionJudgeConfig,
)
from cosmos_curator.next.recipes.caption_judge.pipeline_kind import PIPELINE_KIND


def _base_raw(tmp_path: Path) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "caption-judge",
        "input": {
            "baseline": {
                "clips_lance_uri": str(tmp_path / "clips_a" / "lance"),
                "caption_field": "caption_qwen3_8_27b_fp8_v1",
            },
            "candidate": {
                "caption_field": "caption_endpoint_candidate_v1",
            },
        },
        "judge": {
            "model": "example/judge-vlm",
        },
        "output": {
            "output_root": str(tmp_path / "judge_out"),
        },
    }


def test_defaults_resolve_sampling_and_same_table_candidate(tmp_path: Path) -> None:
    """Omitting candidate.clips_lance_uri compares two fields on baseline's table with default sampling."""
    resolved = ResolvedCaptionJudgeConfig.resolve_data(_base_raw(tmp_path))

    assert resolved.input.candidate.clips_lance_uri == resolved.input.baseline.clips_lance_uri
    assert resolved.judge.model == "example/judge-vlm"
    assert resolved.judge.sampling.reasoning_effort == DEFAULT_REASONING_EFFORT == "medium"
    assert resolved.judge.sampling.max_tokens == DEFAULT_MAX_OUTPUT_TOKENS == 8192
    assert resolved.judge.presentation_order == DEFAULT_PRESENTATION_ORDER == "deterministic_swap"
    assert resolved.output.judgments_lance_uri == str((tmp_path / "judge_out" / "lance").resolve())
    assert resolved.output.staging_root_uri == str((tmp_path / "judge_out" / "staging" / "caption-judge").resolve())
    assert resolved.execution.endpoint_profile == "default"
    assert resolved.execution.rows_per_checkpoint == 250
    assert resolved.execution.judge_concurrency == 8
    assert resolved.execution.judge_batch_size == 16
    assert resolved.execution.max_concurrent_requests == 8


def test_cross_table_with_same_caption_field_is_allowed(tmp_path: Path) -> None:
    """Comparing the same caption_field across two distinct clip tables is valid."""
    raw = _base_raw(tmp_path)
    raw["input"]["candidate"]["clips_lance_uri"] = str(tmp_path / "clips_b" / "lance")
    raw["input"]["candidate"]["caption_field"] = raw["input"]["baseline"]["caption_field"]

    resolved = ResolvedCaptionJudgeConfig.resolve_data(raw)

    assert resolved.input.baseline.clips_lance_uri != resolved.input.candidate.clips_lance_uri
    assert resolved.input.baseline.caption_field == resolved.input.candidate.caption_field


def test_same_table_and_same_caption_field_rejected(tmp_path: Path) -> None:
    """Comparing a column to itself on the same table fails validation."""
    raw = _base_raw(tmp_path)
    raw["input"]["candidate"]["caption_field"] = raw["input"]["baseline"]["caption_field"]

    with pytest.raises(ValidationError, match="different caption_field columns"):
        ResolvedCaptionJudgeConfig.resolve_data(raw)


def test_auto_model_rejected(tmp_path: Path) -> None:
    """judge.model='auto' is rejected so the contract digest stays deterministic."""
    raw = _base_raw(tmp_path)
    raw["judge"] = {"model": "auto"}

    with pytest.raises(ValidationError, match="'auto' is forbidden"):
        ResolvedCaptionJudgeConfig.resolve_data(raw)


@pytest.mark.parametrize("bad_key", ["api_key", "base_url", "model", "messages", "reasoning_effort", "max_tokens"])
def test_reserved_extra_body_keys_rejected_and_input_hidden(tmp_path: Path, bad_key: str) -> None:
    """Reserved request keys and credentials cannot enter judge.sampling.extra_body or error output."""
    raw = _base_raw(tmp_path)
    sentinel = "credential-redaction-sentinel"
    raw["judge"] = {"model": "example/judge-vlm", "sampling": {"extra_body": {bad_key: sentinel}}}

    with pytest.raises(ValidationError, match="must not set reserved request field") as exc_info:
        ResolvedCaptionJudgeConfig.resolve_data(raw)

    assert sentinel not in str(exc_info.value)


def test_output_overlap_with_staging_or_input_rejected(tmp_path: Path) -> None:
    """Judgment output, staging workspace, and input tables must stay disjoint directories."""
    raw = _base_raw(tmp_path)
    raw["output"]["staging_root_uri"] = raw["output"]["output_root"] + "/lance/sub"
    with pytest.raises(ValidationError, match="separate directories"):
        ResolvedCaptionJudgeConfig.resolve_data(raw)

    raw2 = _base_raw(tmp_path)
    raw2["output"]["judgments_lance_uri"] = raw2["input"]["baseline"]["clips_lance_uri"]
    with pytest.raises(ValidationError, match="separate from input clip tables"):
        ResolvedCaptionJudgeConfig.resolve_data(raw2)


def test_execution_timing_bounds_validated(tmp_path: Path) -> None:
    """connect_timeout_s <= request_timeout_s and retry_max_backoff_s >= retry_initial_backoff_s."""
    raw = _base_raw(tmp_path)
    raw["execution"] = {"connect_timeout_s": 30.0, "request_timeout_s": 10.0}
    with pytest.raises(ValidationError, match="connect_timeout_s"):
        ResolvedCaptionJudgeConfig.resolve_data(raw)

    raw2 = _base_raw(tmp_path)
    raw2["execution"] = {"retry_initial_backoff_s": 10.0, "retry_max_backoff_s": 2.0}
    with pytest.raises(ValidationError, match="retry_max_backoff_s"):
        ResolvedCaptionJudgeConfig.resolve_data(raw2)


def test_cli_overrides_and_s3_locations(tmp_path: Path) -> None:
    """Overrides resolve cleanly and S3 URIs normalize without local path expansion."""
    raw = {
        "schema_version": 1,
        "kind": "caption-judge",
        "input": {
            "baseline": {
                "clips_lance_uri": "s3://example-bucket/curated/clips/lance/",
                "caption_field": "caption_a",
            },
            "candidate": {"caption_field": "caption_b"},
        },
        "judge": {"model": "example/judge-vlm"},
        "output": {"output_root": "s3://example-bucket/curated/judge-out/"},
    }
    resolved = ResolvedCaptionJudgeConfig.resolve_data(
        raw,
        overrides=[
            "judge.model=example/judge-vlm-v2",
            "judge.sampling.reasoning_effort=high",
            "execution.max_items=5",
        ],
    )
    assert resolved.judge.model == "example/judge-vlm-v2"
    assert resolved.judge.sampling.reasoning_effort == "high"
    assert resolved.execution.max_items == 5
    assert resolved.output.judgments_lance_uri == "s3://example-bucket/curated/judge-out/lance"
    assert resolved.output.staging_root_uri == "s3://example-bucket/curated/judge-out/staging/caption-judge"
    assert tmp_path.exists()


def test_schema_accepts_same_table_template_and_requires_baseline_location() -> None:
    """The published schema matches the minimal template and the fully resolved config."""
    validator = Draft202012Validator(json.loads(PIPELINE_KIND.schema_json()))
    template = PIPELINE_KIND.template_config()
    validator.validate(template)
    resolved = ResolvedCaptionJudgeConfig.resolve_data(template)
    validator.validate(resolved.model_dump(mode="json"))
    missing_model = PIPELINE_KIND.template_config()
    del missing_model["judge"]["model"]
    assert not validator.is_valid(missing_model)
    with pytest.raises(ValidationError, match=r"judge\.model"):
        ResolvedCaptionJudgeConfig.resolve_data(missing_model)
    del template["input"]["baseline"]["clips_lance_uri"]
    assert not validator.is_valid(template)
    with pytest.raises(ValidationError, match=r"baseline\.clips_lance_uri"):
        ResolvedCaptionJudgeConfig.resolve_data(template)


def test_local_file_uris_use_shared_location_rules(tmp_path: Path) -> None:
    """Join defaults under the normalized local root and reject ambiguous file URI fragments."""
    data = _base_raw(tmp_path)
    root = tmp_path / "out #1"
    data["output"]["output_root"] = root.as_uri().replace("file://", "file://localhost")
    output = ResolvedCaptionJudgeConfig.resolve_data(data).output
    assert output.output_root == str(root)
    assert output.judgments_lance_uri == str(root / "lance")
    assert output.staging_root_uri == str(root / "staging" / "caption-judge")
    data["output"]["judgments_lance_uri"] = (tmp_path / "custom").as_uri()
    assert ResolvedCaptionJudgeConfig.resolve_data(data).output.judgments_lance_uri == str(tmp_path / "custom")
    data["input"]["baseline"]["clips_lance_uri"] = "file:///data/clips#v2"
    with pytest.raises(ValidationError, match="Unsupported local file URI"):
        ResolvedCaptionJudgeConfig.resolve_data(data)


def test_stall_timeout_covers_serialized_attempts_and_backoff(tmp_path: Path) -> None:
    """By default, all 16 serial requests can exhaust their budgets within the Ray stall window."""
    data = _base_raw(tmp_path)
    data["execution"] = {"max_concurrent_requests": 1, "request_timeout_s": 240.0}
    settings = ResolvedCaptionJudgeConfig.resolve_data(data).execution
    assert settings.ray_no_progress_timeout_s > 16 * (5 * 240 + 4 * 30)
    data["execution"]["no_progress_timeout_s"] = 0
    with pytest.raises(ValidationError, match="no_progress_timeout_s"):
        ResolvedCaptionJudgeConfig.resolve_data(data)
