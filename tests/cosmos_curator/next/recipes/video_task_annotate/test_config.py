# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the result-affecting annotation settings."""

import pytest
from pydantic import ValidationError

from cosmos_curator.next.recipes.video_task_annotate.config import VideoTaskAnnotateConfig
from cosmos_curator.next.recipes.video_task_annotate.questions import DEFAULT_DEFECT_QUESTIONS


def test_defaults_select_the_pinned_model_and_questions() -> None:
    """Use the supported model key and the default defect prompt."""
    config = VideoTaskAnnotateConfig()

    assert config.model.variant == "qwen3_vl_32b"
    assert config.questions == DEFAULT_DEFECT_QUESTIONS


def test_defaults_pin_video_sampling() -> None:
    """Set temporal bounds, whole-video pixel bounds, and a per-frame cap."""
    video = VideoTaskAnnotateConfig().video

    assert video.media_io_kwargs() == {"video": {"fps": 2.0, "min_frames": 4, "max_frames": 768}}
    assert video.mm_processor_kwargs() == {
        "min_pixels": 4096,
        "max_pixels": 25_165_824,
        "cap_pixels_per_frame": True,
        "max_video_tokens": 768,
    }


def test_json_schema_shows_each_video_default() -> None:
    """Show every recipe video default on its own field in the schema."""
    properties = VideoTaskAnnotateConfig.model_json_schema()["$defs"]["VideoTaskAnnotateVideoConfig"]["properties"]

    assert {name: field["default"] for name, field in properties.items()} == {
        "fps": 2.0,
        "min_frames": 4,
        "max_frames": 768,
        "min_pixels": 4096,
        "max_pixels": 25_165_824,
        "max_video_tokens": 768,
    }


@pytest.mark.parametrize(
    ("section", "expected_media", "expected_processor"),
    [
        pytest.param(
            {"max_video_tokens": 512},
            {"video": {"fps": 2.0, "min_frames": 4, "max_frames": 768}},
            {"min_pixels": 4096, "max_pixels": 25_165_824, "cap_pixels_per_frame": True, "max_video_tokens": 512},
            id="token-cap-only",
        ),
        pytest.param(
            {"fps": 1.0},
            {"video": {"fps": 1.0, "min_frames": 4, "max_frames": 768}},
            {"min_pixels": 4096, "max_pixels": 25_165_824, "cap_pixels_per_frame": True, "max_video_tokens": 768},
            id="fps-only",
        ),
        pytest.param(
            {"fps": None, "min_frames": None, "max_frames": None},
            {},
            {"min_pixels": 4096, "max_pixels": 25_165_824, "cap_pixels_per_frame": True, "max_video_tokens": 768},
            id="null-temporal-group",
        ),
        pytest.param(
            {"max_video_tokens": None},
            {"video": {"fps": 2.0, "min_frames": 4, "max_frames": 768}},
            {"min_pixels": 4096, "max_pixels": 25_165_824},
            id="null-token-cap",
        ),
    ],
)
def test_video_section_changes_only_the_fields_it_names(
    section: dict[str, float | None],
    expected_media: dict[str, dict[str, float]],
    expected_processor: dict[str, int | bool],
) -> None:
    """Keep the recipe default of every video field a section leaves out; a named null delegates its group."""
    video = VideoTaskAnnotateConfig.model_validate({"video": section}).video

    assert video.media_io_kwargs() == expected_media
    assert video.mm_processor_kwargs() == expected_processor


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        pytest.param("fps", 0.0, "greater than 0", id="fps-zero"),
        pytest.param("fps", float("nan"), "finite number", id="fps-nan"),
        pytest.param("min_frames", 0, "greater than or equal to 1", id="min-frames-zero"),
        pytest.param("max_frames", 0, "greater than or equal to 1", id="max-frames-zero"),
        pytest.param("min_pixels", 0, "greater than 0", id="min-pixels-zero"),
        pytest.param("max_pixels", 0, "greater than 0", id="max-pixels-zero"),
        pytest.param("max_video_tokens", 0, "greater than 0", id="token-cap-zero"),
    ],
)
def test_video_overrides_keep_the_shared_bounds(field: str, value: float, match: str) -> None:
    """Refuse each value the shared video sampling bounds refuse."""
    with pytest.raises(ValidationError, match=match):
        VideoTaskAnnotateConfig.model_validate({"video": {field: value}})


def test_defaults_emit_the_chosen_generation_policy() -> None:
    """Pin the chosen generation defaults and keep the added sampling controls neutral."""
    generation = VideoTaskAnnotateConfig().generation

    assert generation.max_model_len == 32_768
    assert generation.sampling_params() == {
        "temperature": 0.1,
        "top_p": 0.001,
        "repetition_penalty": 1.05,
        "max_tokens": 512,
        "top_k": 0,
        "min_p": 0.0,
        "presence_penalty": 0.0,
    }


@pytest.mark.parametrize("max_output_tokens", [512, 513])
def test_output_cap_must_leave_context_headroom(max_output_tokens: int) -> None:
    """Refuse an output cap at or above the context window."""
    with pytest.raises(ValidationError, match=r"max_output_tokens must be smaller than generation\.max_model_len"):
        VideoTaskAnnotateConfig.model_validate(
            {"generation": {"max_model_len": 512, "max_output_tokens": max_output_tokens}}
        )
