# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict video-decide configuration and its derived locations."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cosmos_curator.next.recipes.video_decide.config import ResolvedVideoDecideConfig
from tests.cosmos_curator.next.recipes.video_decide.conftest import QUESTIONS


def resolve(tmp_path: Path, **sections: Any) -> ResolvedVideoDecideConfig:  # noqa: ANN401
    """Resolve a config with a local media root and the test question set unless overridden."""
    return ResolvedVideoDecideConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-decide",
            "input": {"media_root": str(tmp_path / "media")},
            "decisions": {"name": "scene_v1", "questions": QUESTIONS},
            **sections,
        }
    )


def test_locations_and_model_default_from_the_media_root(tmp_path: Path) -> None:
    """The clip table and staging root follow the video chain's layout, and d3 answers captions."""
    config = resolve(tmp_path)
    root = tmp_path / "media"
    assert config.input.clips_lance_uri == str(root / "lance")
    assert config.output.staging_root_uri == str(root / "staging" / "video-decide")
    assert config.input.caption_variant == "qwen3_8_27b_fp8"
    assert config.model.variant == "d3"
    assert config.execution.max_model_len == 32_768


def test_s3_locations_keep_their_scheme(tmp_path: Path) -> None:
    """Derived S3 locations stay S3 URIs."""
    config = resolve(tmp_path, input={"media_root": "s3://bucket/curated"})
    assert config.input.clips_lance_uri == "s3://bucket/curated/lance"
    assert config.output.staging_root_uri == "s3://bucket/curated/staging/video-decide"


@pytest.mark.parametrize(
    "sections",
    [
        {"decisions": {"name": "Scene", "questions": QUESTIONS}},
        {"decisions": {"name": "s" * 49, "questions": QUESTIONS}},
        {"decisions": {"name": "scene_v1", "questions": {}}},
        {"model": {"variant": "qwen3_8_27b_fp8"}},
        {"input": {"caption_variant": "qwen2_vl"}},
        {"execution": {"max_model_len": 512}},
        {"decisions": {"name": "scene_v1", "questions": QUESTIONS, "extra": 1}},
    ],
)
def test_invalid_settings_are_rejected(tmp_path: Path, sections: dict[str, Any]) -> None:
    """Names are identifiers, question sets are nonempty, and only pinned models and captions resolve."""
    if "input" in sections:
        sections = {"input": {"media_root": str(tmp_path / "media"), **sections["input"]}}
    with pytest.raises(ValidationError):
        resolve(tmp_path, **sections)


def test_a_set_name_cannot_take_another_sets_metadata_field(tmp_path: Path) -> None:
    """Set scene stores decision_scene_metadata, which a set named scene_metadata would use for its answers."""
    with pytest.raises(ValidationError, match="must not end in _metadata"):
        resolve(tmp_path, decisions={"name": "scene_metadata", "questions": QUESTIONS})


def test_the_table_and_staging_root_must_be_separate(tmp_path: Path) -> None:
    """Staging inside the table, or the reverse, is rejected."""
    with pytest.raises(ValidationError, match="separate directories"):
        resolve(tmp_path, output={"staging_root_uri": str(tmp_path / "media" / "lance" / "staging")})
