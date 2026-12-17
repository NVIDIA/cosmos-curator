# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dedicated recipe configuration and ordered camera selection."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from cosmos_curator.next.recipes.multimodal_multiview_caption.config import (
    MultiViewContextConfig,
    ResolvedMultiviewCaptionConfig,
)


def test_multi_view_resolution_and_reload(multi_view_config: dict) -> None:
    """Preserve selection order and normalize labels without changing single-camera defaults."""
    config = ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
    assert isinstance(config.context, MultiViewContextConfig)
    assert [(camera.camera_key, camera.label) for camera in config.context.cameras] == [
        ("right", "right"),
        ("front", "front"),
    ]
    assert ResolvedMultiviewCaptionConfig.resolve_data(config.model_dump()) == config
    assert ResolvedMultiviewCaptionConfig.model_validate(config) == config
    with_model_context = config.model_dump()
    with_model_context["context"] = config.context
    assert ResolvedMultiviewCaptionConfig.resolve_data(with_model_context) == config
    explicit = deepcopy(multi_view_config)
    explicit["context"]["cameras"][0]["label"] = "right"
    assert ResolvedMultiviewCaptionConfig.resolve_data(explicit).context == config.context


@pytest.mark.parametrize(("section", "field"), [("input", "episodes_lance_uri"), ("output", "staging_root_uri")])
@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("file:///data/episodes#2.lance", None),
        ("file:///data/episodes?x.lance", None),
        ("file:/data/episodes.lance", None),
        ("file:///data/episodes%232.lance", "/data/episodes#2.lance"),
        ("/data/episodes#2.lance", "/data/episodes#2.lance"),
    ],
)
def test_local_locations_preserve_paths(
    multi_view_config: dict, section: str, field: str, location: str, expected: str | None
) -> None:
    """Reject malformed file URIs without truncating or misreading local names."""
    multi_view_config.setdefault(section, {})[field] = location
    if expected is None:
        with pytest.raises(ValidationError, match="Unsupported local file URI"):
            ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
    else:
        config = ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
        assert getattr(getattr(config, section), field) == expected


def test_batch_defaults_are_small_and_reloadable(multi_view_config: dict) -> None:
    """Standalone defaults agree with resolved values."""
    multi_view_config.pop("execution")
    config = ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
    assert (
        config.execution.media_batch_size,
        config.execution.inference_batch_size,
        config.execution.max_concurrent_batches,
    ) == (1, 1, 1)
    assert ResolvedMultiviewCaptionConfig.resolve_data(config.model_dump()) == config


@pytest.mark.parametrize("concurrency", [1, 3, "auto"])
def test_conservative_defaults_preserve_overrides(multi_view_config: dict, concurrency: int | str) -> None:
    """Omitted settings normalize identically to explicit effective defaults."""
    multi_view_config["context"].pop("variant")
    multi_view_config.pop("execution")
    default = ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
    assert default.context.variant == "video_only"
    assert default.execution.media_concurrency == 1
    explicit = deepcopy(multi_view_config)
    explicit["context"]["variant"] = "video_only"
    explicit["execution"] = {"media_concurrency": 1}
    assert ResolvedMultiviewCaptionConfig.resolve_data(explicit) == default
    explicit["execution"]["media_concurrency"] = concurrency
    assert ResolvedMultiviewCaptionConfig.resolve_data(explicit).execution.media_concurrency == concurrency


@pytest.mark.parametrize(
    "selection",
    [
        [],
        [{"camera_key": "front"}],
        [{"camera_key": "front"}] * 2,
        [{"camera_key": "front", "label": "  "}, {"camera_key": "rear"}],
    ],
)
def test_invalid_selections(multi_view_config: dict, selection: list) -> None:
    """Reject ambiguous selections and unusable labels."""
    multi_view_config["context"]["cameras"] = selection
    with pytest.raises(ValidationError, match=r"at least 2|unique camera keys|non-whitespace"):
        ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)


@pytest.mark.parametrize("field", ["camera_key", "camera_clock_mapping", "ego"])
def test_single_camera_settings_cannot_mix_with_multi_view(multi_view_config: dict, field: str) -> None:
    """Keep source and clock policy unambiguous at configuration time."""
    multi_view_config["context"][field] = "front"
    with pytest.raises(ValidationError, match="Extra inputs"):
        ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)


@pytest.mark.parametrize("model", ["qwen3_8_27b", "cosmos3_nano", "cosmos3_super"])
def test_other_bindings_rejected(multi_view_config: dict, model: str) -> None:
    """Require a supported multi-view model."""
    multi_view_config["model"] = {"variant": model}
    with pytest.raises(ValidationError, match="literal_error"):
        ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)


def test_tag_camera_key_rejected(multi_view_config: dict) -> None:
    """Use one explicit namespace for a joint result."""
    multi_view_config["output"] = {"tag_camera_key": True}
    with pytest.raises(ValidationError, match="Extra inputs"):
        ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)


@pytest.mark.parametrize(
    "variant",
    ["ego_trajectory_summary", "ego_trajectory_absolute_poses", "ego_trajectory_absolute_poses_with_relative_motion"],
)
def test_multi_view_ego_rejected(multi_view_config: dict, variant: str) -> None:
    """Reject composition with every existing Ego context variant."""
    multi_view_config["context"]["variant"] = variant
    with pytest.raises(ValidationError, match="literal_error"):
        ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)


@pytest.mark.parametrize(
    ("result_key", "template", "error"),
    [
        ("default", "Describe the roads.\n", "custom prompt mode requires an explicit output.result_key"),
        ("roads_v1", "Describe {ego_trajectory_context}.", "Multi-view prompts cannot contain"),
        ("roads_v1", "Describe the roads.\n", None),
    ],
)
def test_custom_caption_prompt_guards(
    multi_view_config: dict, result_key: str, template: str, error: str | None
) -> None:
    """Custom instructions need their own result key and cannot request Ego context."""
    multi_view_config["inference"] = {"prompt": {"mode": "custom", "template": template}}
    multi_view_config["output"] = {"result_key": result_key}
    if error is not None:
        with pytest.raises(ValidationError, match=error):
            ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
    else:
        config = ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
        assert config.inference.prompt.template == template


@pytest.mark.parametrize("target", ["episode", "other"])
def test_known_mapping_targets_agree_after_unmapped_view(multi_view_config: dict, target: str) -> None:
    """Compare against the first known target even when the first view has no map."""
    multi_view_config["context"]["cameras"] = [
        {"camera_key": "front"},
        {"camera_key": "left", "clock_mapping": "left_map"},
        {"camera_key": "right", "clock_mapping": "right_map"},
    ]
    multi_view_config["clock_mappings"] = {
        name: {
            "kind": "paired_values",
            "source_clock": source,
            "target_clock": destination,
            "source_timestamps_ns": [0, 100],
            "target_timestamps_ns": [10, 110],
        }
        for name, source, destination in [("left_map", "left_clock", "episode"), ("right_map", "right_clock", target)]
    }
    if target == "other":
        with pytest.raises(ValidationError, match="target clock"):
            ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
    else:
        ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
