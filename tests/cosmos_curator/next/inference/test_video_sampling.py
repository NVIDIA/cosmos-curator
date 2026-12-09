# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify video sampling validation and default delegation to the backend."""

import pytest
from pydantic import ValidationError

from cosmos_curator.next.inference.video_sampling import VideoSamplingConfig


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        pytest.param({"min_frames": 4, "max_frames": 8}, "fps, min_frames, and max_frames", id="no-fps"),
        pytest.param({"fps": 2.0, "max_frames": 8}, "fps, min_frames, and max_frames", id="no-min-frames"),
        pytest.param({"fps": 2.0, "min_frames": 4}, "fps, min_frames, and max_frames", id="no-max-frames"),
        pytest.param({"min_pixels": 4096}, "min_pixels and max_pixels", id="no-max-pixels"),
        pytest.param({"max_pixels": 8192}, "min_pixels and max_pixels", id="no-min-pixels"),
    ],
)
def test_sampling_requires_complete_override_groups(settings: dict[str, int | float], message: str) -> None:
    """Reject a partially specified temporal or pixel group."""
    with pytest.raises(ValidationError, match=f"{message} must be set together"):
        VideoSamplingConfig.model_validate(settings)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        pytest.param(
            {"fps": 2.0, "min_frames": 8, "max_frames": 4}, "max_frames must be at least min_frames", id="frames"
        ),
        pytest.param({"min_pixels": 8192, "max_pixels": 4096}, "max_pixels must be at least min_pixels", id="pixels"),
    ],
)
def test_sampling_bounds_must_be_ordered(settings: dict[str, int | float], message: str) -> None:
    """Reject an inverted frame or pixel pair."""
    with pytest.raises(ValidationError, match=message):
        VideoSamplingConfig.model_validate(settings)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        pytest.param("fps", 0.0, "greater than 0", id="zero-fps"),
        pytest.param("fps", -1.0, "greater than 0", id="negative-fps"),
        pytest.param("fps", float("inf"), "finite number", id="infinite-fps"),
        pytest.param("fps", float("nan"), "finite number", id="nan-fps"),
        pytest.param("min_frames", 0, "greater than or equal to 1", id="zero-min-frames"),
        pytest.param("max_frames", 0, "greater than or equal to 1", id="zero-max-frames"),
        pytest.param("min_pixels", 0, "greater than 0", id="zero-min-pixels"),
        pytest.param("max_pixels", 0, "greater than 0", id="zero-max-pixels"),
    ],
)
def test_sampling_values_must_be_positive_and_finite(field: str, value: float, message: str) -> None:
    """Reject unusable rates or bounds."""
    with pytest.raises(ValidationError, match=rf"{field}[\s\S]*{message}"):
        VideoSamplingConfig.model_validate({field: value})


def test_default_video_config_emits_no_backend_overrides() -> None:
    """Leave temporal and pixel behavior to the selected backend by default."""
    video = VideoSamplingConfig()

    assert video.media_io_kwargs() == {}
    assert video.mm_processor_kwargs() == {}


@pytest.mark.parametrize(
    ("settings", "expected_media_io", "expected_processor"),
    [
        pytest.param(
            {"fps": 2.5, "min_frames": 4, "max_frames": 9},
            {"video": {"fps": 2.5, "min_frames": 4, "max_frames": 9}},
            {},
            id="temporal-only",
        ),
        pytest.param(
            {"min_pixels": 4096, "max_pixels": 8192}, {}, {"min_pixels": 4096, "max_pixels": 8192}, id="pixel-only"
        ),
        pytest.param(
            {"fps": 2.5, "min_frames": 4, "max_frames": 9, "min_pixels": 4096, "max_pixels": 8192},
            {"video": {"fps": 2.5, "min_frames": 4, "max_frames": 9}},
            {"min_pixels": 4096, "max_pixels": 8192},
            id="both-groups",
        ),
    ],
)
def test_sampling_emits_backend_overrides(
    settings: dict[str, int | float],
    expected_media_io: dict[str, dict[str, int | float]],
    expected_processor: dict[str, int],
) -> None:
    """Emit only the configured groups in their respective backend mappings."""
    video = VideoSamplingConfig.model_validate(settings)

    assert video.media_io_kwargs() == expected_media_io
    assert video.mm_processor_kwargs() == expected_processor


def test_sampling_rejects_unknown_fields() -> None:
    """Reject an unrecognized video sampling field."""
    with pytest.raises(ValidationError, match="unknown_option"):
        VideoSamplingConfig.model_validate({"unknown_option": 1})


def test_explicit_video_token_budget_emits_only_the_cap_overrides() -> None:
    """Emit the frame pixel cap without requiring pixel bounds."""
    video = VideoSamplingConfig(max_video_tokens=512)

    assert video.mm_processor_kwargs() == {"cap_pixels_per_frame": True, "max_video_tokens": 512}
