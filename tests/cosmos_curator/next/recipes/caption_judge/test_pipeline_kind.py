# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Curator Next ``caption-judge`` CLI pipeline-kind registration and dispatch."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from cosmos_curator.next.recipes.caption_judge import pipeline as judge_pipeline
from cosmos_curator.next.recipes.caption_judge.config import ResolvedCaptionJudgeConfig
from cosmos_curator.next.recipes.caption_judge.pipeline_kind import PIPELINE_KIND
from cosmos_curator.pipelines.builtin_pipeline_kinds import BUILTIN_PIPELINE_KINDS


def test_builtin_registry_resolves_caption_judge() -> None:
    """BUILTIN_PIPELINE_KINDS resolves 'caption-judge' to the Curator Next kind."""
    assert BUILTIN_PIPELINE_KINDS.get("caption-judge") is PIPELINE_KIND


def test_prepare_run_dispatches_and_formats_winner_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare_run resolves overrides, invokes run_config, and reports aggregate winner counts."""
    captured: list[ResolvedCaptionJudgeConfig] = []

    def _fake_run(cfg: ResolvedCaptionJudgeConfig) -> dict[str, object]:
        captured.append(cfg)
        return {
            "selected_items": 4,
            "remaining_items": 0,
            "appended_rows": 4,
            "errors": 1,
            "status_counts": {"judged": 2, "unchanged": 1, "input_terminal_error": 1},
            "winner_counts": {"baseline": 1, "candidate": 1},
        }

    monkeypatch.setattr(judge_pipeline, "run_config", _fake_run)
    cfg_path = tmp_path / "caption-judge.yaml"
    cfg_path.write_text(PIPELINE_KIND.template_yaml(), encoding="utf-8")

    run_fn = PIPELINE_KIND.prepare_run(cfg_path, set_overrides=["execution.max_items=2"])
    output = run_fn()

    assert len(captured) == 1
    assert captured[0].execution.max_items == 2
    assert captured[0].judge.model == "example/judge-vlm"
    assert captured[0].judge.sampling.reasoning_effort == "medium"
    assert "caption-judge: published 4 item(s)" in output.message
    assert "judgment table totals, baseline=1, candidate=1" in output.message


def test_judge_sets_ray_stall_timeout(config: ResolvedCaptionJudgeConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit stall window reaches the shared stability configuration before any dataset is built."""
    config = ResolvedCaptionJudgeConfig.resolve_data(
        config.model_dump(), overrides=["execution.no_progress_timeout_s=3600"]
    )
    monkeypatch.setattr(judge_pipeline, "ensure_ray_initialized", Mock())
    monkeypatch.setattr(judge_pipeline, "configure_ray_data_progress", Mock())
    stability = Mock()
    monkeypatch.setattr(judge_pipeline, "configure_ray_data_stability", stability)
    judge_pipeline.start_ray(judge_pipeline.resolve_bindings(config), config)
    stability.assert_called_once_with(disable_high_memory_detector=True, no_progress_timeout_s=3600.0)
