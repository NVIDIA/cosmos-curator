# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the multimodal-caption pipeline kind."""

import json
from pathlib import Path

import pytest

from cosmos_curator.next.recipes.multimodal_caption import pipeline
from cosmos_curator.next.recipes.multimodal_caption.config import ResolvedMultimodalCaptionConfig
from cosmos_curator.next.recipes.multimodal_caption.pipeline_kind import PIPELINE_KIND


def test_pipeline_kind_validates_renders_and_runs_public_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kind exposes the public config operations and hands the resolved config to the pipeline."""
    config = tmp_path / "caption.yaml"
    config.write_text(
        f"""schema_version: 1
kind: multimodal-caption
input:
  episodes_lance_uri: {tmp_path / "episodes.lance"}
context:
  variant: video_only
  camera_key: front_wide
inference:
  prompt:
    mode: default
output:
  result_key: default
""",
        encoding="utf-8",
    )

    assert PIPELINE_KIND.validate(config, ()) == {"ok": True}
    rendered = json.loads(PIPELINE_KIND.render(config, ("output.tag_camera_key=true",)))
    assert rendered["kind"] == "multimodal-caption"
    assert rendered["output"]["tag_camera_key"] is True
    assert {
        "path": "context.camera_key",
        "example": "front_wide",
    } in PIPELINE_KIND.template_payload()["required_fields"]

    seen: list[ResolvedMultimodalCaptionConfig] = []
    summary = {"selected_rows": 2, "input_rows": 3, "errors": 1, "remaining_fragments": 1}

    def run(resolved: ResolvedMultimodalCaptionConfig) -> dict[str, object]:
        seen.append(resolved)
        return summary

    monkeypatch.setattr(pipeline, "run_config", run)
    output = PIPELINE_KIND.prepare_run(config, set_overrides=["execution.inference_batch_size=4"])()

    assert output.json_payload == summary
    assert output.message == (
        "multimodal-caption: published results for 2 of 3 input row(s) with 1 terminal error(s); 1 fragment(s) pending"
    )
    assert seen == [ResolvedMultimodalCaptionConfig.resolve(config, overrides=["execution.inference_batch_size=4"])]
