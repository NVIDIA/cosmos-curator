# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for video-caption pipeline-kind registration and lazy dispatch."""

from pathlib import Path

import pytest
import yaml

from cosmos_curator.next.recipes.video_caption import pipeline
from cosmos_curator.next.recipes.video_caption.config import ResolvedVideoCaptionConfig
from cosmos_curator.next.recipes.video_caption.pipeline_kind import PIPELINE_KIND


def _write_config(path: Path) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "kind": "video-caption",
                "input": {"media_root": str(path.parent / "media")},
                "model": {"variant": "qwen3_8_27b_fp8"},
            }
        ),
        encoding="utf-8",
    )


def test_template_payload_names_the_inputs_a_user_supplies() -> None:
    """The model section is required. Its variant has a default."""
    assert PIPELINE_KIND.template_payload()["required_fields"] == [
        {"path": "schema_version", "example": 1},
        {"path": "kind", "example": "video-caption"},
        {"path": "input.media_root", "example": "s3://example-bucket/curated/video-transcode"},
        {"path": "model", "example": {"variant": "qwen3_8_27b_fp8"}},
    ]


def test_prepared_run_dispatches_resolved_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Deferred execution passes a resolved config to the runtime adapter."""
    config_path = tmp_path / "caption.yaml"
    _write_config(config_path)
    seen: list[ResolvedVideoCaptionConfig] = []

    def run_config(config: ResolvedVideoCaptionConfig) -> dict[str, object]:
        seen.append(config)
        return {"selected_rows": 3, "input_rows": 7, "errors": 1, "remaining_fragments": 1}

    monkeypatch.setattr(pipeline, "run_config", run_config)

    output = PIPELINE_KIND.prepare_run(config_path, set_overrides=[])()

    assert seen[0].kind == "video-caption"
    assert output.json_payload["selected_rows"] == 3
    assert output.message == (
        "video-caption: published results for 3 of 7 input row(s) with 1 terminal error(s); 1 fragment(s) pending"
    )
