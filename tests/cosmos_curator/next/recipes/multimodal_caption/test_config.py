# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the public multimodal-caption configuration."""

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cosmos_curator.next.recipes.multimodal_caption.config import ResolvedMultimodalCaptionConfig
from cosmos_curator.next.recipes.multimodal_caption.pipeline_kind import PIPELINE_KIND
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig

_OMITTED = object()


def _unresolved_config(uri: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "kind": "multimodal-caption",
        "input": {"episodes_lance_uri": uri},
        "context": {"variant": "video_only", "camera_key": "front_wide"},
        "inference": {"prompt": {"mode": "default"}},
        "output": {"result_key": "default"},
    }


def test_required_selections_and_defaults_are_resolved(tmp_path: Path) -> None:
    """Required selections survive resolution while model and output identity default."""
    config = ResolvedMultimodalCaptionConfig.resolve_data(_unresolved_config(str(tmp_path / "episodes.lance")))

    assert config.context.camera_key == "front_wide"
    assert config.context.variant == "video_only"
    assert config.model.variant == "qwen3_8_27b_fp8"
    assert config.inference.prompt.mode == "default"
    assert config.output.result_key == "default"
    assert config.output.staging_root_uri == str(tmp_path / "staging" / "multimodal-caption")


@pytest.mark.parametrize("missing", ["context", "inference"])
def test_context_and_prompt_are_required(missing: str, tmp_path: Path) -> None:
    """Every invocation explicitly selects context and prompt mode."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    unresolved_config.pop(missing)
    with pytest.raises(ValidationError, match="Field required"):
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)


def test_omitted_empty_and_explicit_default_output_resolve_identically(tmp_path: Path) -> None:
    """All default-output spellings produce one canonical output and workspace."""
    uri = str(tmp_path / "episodes.lance")
    omitted = _unresolved_config(uri)
    omitted.pop("output")
    empty = _unresolved_config(uri)
    empty["output"] = {}
    explicit = _unresolved_config(uri)

    resolved = [
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config).output
        for unresolved_config in (omitted, empty, explicit)
    ]

    assert resolved[0] == resolved[1] == resolved[2]
    assert resolved[0].result_key == "default"
    assert resolved[0].staging_root_uri == str(tmp_path / "staging" / "multimodal-caption")


def test_explicit_null_output_is_invalid(tmp_path: Path) -> None:
    """An optional output block may be omitted but is never nullable."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    unresolved_config["output"] = None
    with pytest.raises(ValidationError):
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)


@pytest.mark.parametrize(
    "change",
    [
        {"context": {"variant": "video_only"}},
        {"context": {"variant": "video_only", "camera_key": ""}},
        {"context": {"variant": "video_only_av", "camera_key": "front_wide"}},
        {"unknown": True},
    ],
)
def test_required_camera_variant_and_strict_shape(change: dict[str, object], tmp_path: Path) -> None:
    """The public model rejects missing, retired, and unknown input."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    unresolved_config.update(change)
    with pytest.raises(ValidationError):
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)


def test_video_only_forbids_ego_config(tmp_path: Path) -> None:
    """The context-free mode cannot accept dormant Ego settings."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    unresolved_config["context"] = {
        "variant": "video_only",
        "camera_key": "front_wide",
        "ego": {"sensor_key": "ego", "topic": "/ego", "frame": "world"},
    }
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)


@pytest.mark.parametrize("variant", ["ego_trajectory_summary", "ego_trajectory_absolute_poses"])
def test_ego_variants_require_exact_source_config(variant: str, tmp_path: Path) -> None:
    """Both Ego contexts expose only sensor key, topic, and frame."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    unresolved_config["context"] = {"variant": variant, "camera_key": "front_wide"}
    with pytest.raises(ValidationError, match="Field required"):
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)

    unresolved_config["context"] = {
        "variant": variant,
        "camera_key": "front_wide",
        "ego": {"sensor_key": "ego", "topic": "/ego", "frame": "world"},
    }
    assert ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config).context.ego is not None  # type: ignore[union-attr]

    for forbidden in ("schema_name", "protobuf_mapping", "cadence_period_ns", "max_delta_ns", "pose_convention"):
        invalid = dict(unresolved_config)
        invalid["context"] = dict(unresolved_config["context"])  # type: ignore[arg-type]
        invalid["context"]["ego"] = dict(unresolved_config["context"]["ego"], **{forbidden: "override"})  # type: ignore[index]
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            ResolvedMultimodalCaptionConfig.resolve_data(invalid)


@pytest.mark.parametrize("convention", [None, "unknown", "rfu_body_local_enu_v1"])
def test_combined_context_requires_supported_pose_convention(convention: str | None, tmp_path: Path) -> None:
    """Only the combined context requires an explicit qualified source convention."""
    unresolved = _unresolved_config(str(tmp_path / "episodes.lance"))
    ego = {"sensor_key": "ego", "topic": "/ego", "frame": "world"}
    if convention is not None:
        ego["pose_convention"] = convention
    unresolved["context"] = {
        "variant": "ego_trajectory_absolute_poses_with_relative_motion",
        "camera_key": "front_wide",
        "ego": ego,
    }
    if convention != "rfu_body_local_enu_v1":
        with pytest.raises(ValidationError, match="pose_convention"):
            ResolvedMultimodalCaptionConfig.resolve_data(unresolved)
    else:
        resolved = ResolvedMultimodalCaptionConfig.resolve_data(unresolved)
        assert ResolvedMultimodalCaptionConfig.resolve_data(resolved.model_dump(mode="json")) == resolved
        schema = json.loads(PIPELINE_KIND.schema_json())["$defs"]["RelativeEgoContextConfig"]
        assert "pose_convention" in schema["required"]
        assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    ("prompt", "result_key", "expected"),
    [
        ({"mode": "default"}, _OMITTED, "default"),
        ({"mode": "default"}, "default", "default"),
        ({"mode": "default"}, "front_wide", "front_wide"),
        ({"mode": "default"}, "default_front_wide", "default_front_wide"),
        ({"mode": "default", "template": "forbidden"}, "default", None),
        ({"mode": "custom", "template": "exact prompt"}, _OMITTED, None),
        ({"mode": "custom", "template": "exact prompt"}, "default", None),
        ({"mode": "custom", "template": "exact prompt"}, "driving_summary_v2", "driving_summary_v2"),
        ({"mode": "custom", "template": "exact prompt"}, "default_custom", None),
        ({"mode": "custom", "template": "exact prompt"}, "defaulted", None),
        ({"mode": "custom", "template": "  \n"}, "custom", None),
    ],
)
def test_prompt_mode_and_result_namespace_are_strict(
    prompt: dict[str, str], result_key: object, expected: str | None, tmp_path: Path
) -> None:
    """Custom prompts cannot claim any base key beginning with default."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    unresolved_config["inference"] = {"prompt": prompt}
    if result_key is _OMITTED:
        unresolved_config.pop("output")
    else:
        unresolved_config["output"] = {"result_key": result_key}
    if expected is not None:
        config = ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)
        assert config.output.result_key == expected
    else:
        with pytest.raises(ValidationError):
            ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)


@pytest.mark.parametrize("result_key", ["Default", "9result", "has-dash", "a" * 49, None, 7])
def test_result_key_formula_segment_is_validated(result_key: object, tmp_path: Path) -> None:
    """Result keys are safe deterministic field-name segments."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    unresolved_config["output"] = {"result_key": result_key}
    with pytest.raises(ValidationError):
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)


def test_custom_prompt_bytes_are_preserved(tmp_path: Path) -> None:
    """Configuration parsing does not trim or normalize a custom prompt."""
    template = "  exact {braces}\nsecond line  "
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    unresolved_config["inference"] = {"prompt": {"mode": "custom", "template": template}}
    unresolved_config["output"] = {"result_key": "custom_prompt"}
    config = ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)
    assert config.inference.prompt.template == template  # type: ignore[union-attr]


_EGO_SOURCE = {"sensor_key": "ego", "topic": "/ego", "frame": "world"}


@pytest.mark.parametrize(
    ("context", "sentinels"),
    [
        ({"variant": "video_only"}, 0),
        ({"variant": "ego_trajectory_summary", "ego": _EGO_SOURCE}, 1),
        ({"variant": "ego_trajectory_absolute_poses", "ego": _EGO_SOURCE}, 1),
        (
            {
                "variant": "ego_trajectory_absolute_poses_with_relative_motion",
                "ego": _EGO_SOURCE | {"pose_convention": "rfu_body_local_enu_v1"},
            },
            1,
        ),
    ],
)
def test_custom_prompt_sentinels_are_checked_by_validate(
    context: dict[str, object], sentinels: int, tmp_path: Path
) -> None:
    """A custom prompt with the wrong Ego sentinel count fails pipeline validate rather than the run."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    unresolved_config["context"] = context | {"camera_key": "front_wide"}
    unresolved_config["output"] = {"result_key": "custom"}
    config_path = tmp_path / "caption.yaml"
    for count in range(3):
        template = "Describe the drive." + " {ego_trajectory_context}" * count
        unresolved_config["inference"] = {"prompt": {"mode": "custom", "template": template}}
        config_path.write_text(yaml.safe_dump(unresolved_config), encoding="utf-8")
        if count == sentinels:
            assert PIPELINE_KIND.validate(config_path, ()) == {"ok": True}
        else:
            with pytest.raises(ValidationError, match=f"variant {context['variant']}, found {count}"):
                PIPELINE_KIND.validate(config_path, ())


def test_generated_configuration_surfaces_are_consistent() -> None:
    """The YAML template, payload, and schema expose the same required surface."""
    template = PIPELINE_KIND.template_config()
    assert template["context"] == {"variant": "video_only", "camera_key": "front_wide"}
    assert template["inference"] == {"prompt": {"mode": "default"}}
    # Defaults stay unset, among them the staging root derived from the input, so editing the input moves it.
    assert {"model", "output"}.isdisjoint(template)
    assert yaml.safe_load(PIPELINE_KIND.template_yaml()) == template
    required = {item["path"] for item in PIPELINE_KIND.template_payload()["required_fields"]}
    assert {"context.variant", "context.camera_key", "inference.prompt.mode"} <= required
    assert "output.result_key" not in required
    schema = json.loads(PIPELINE_KIND.schema_json())
    assert "output" not in schema["required"]
    output_schema = schema["$defs"]["MultimodalCaptionOutputConfig"]
    assert "result_key" not in output_schema.get("required", [])
    assert output_schema["properties"]["result_key"]["default"] == "default"
    assert output_schema["properties"]["tag_camera_key"]["default"] is False
    assert "ego_trajectory_absolute_poses" in json.dumps(schema)
    assert "qwen3_8_27b_fp8" in json.dumps(schema)


@pytest.mark.parametrize("storage", ["local", "s3"])
def test_template_staging_default_follows_edited_input(storage: str, tmp_path: Path) -> None:
    """Editing only the template's input moves the derived workspace with it."""
    template = yaml.safe_load(PIPELINE_KIND.template_yaml())
    parent = "s3://real-bucket/real-run" if storage == "s3" else str(tmp_path / "real-run")
    template["input"]["episodes_lance_uri"] = f"{parent}/episodes.lance"

    resolved = ResolvedMultimodalCaptionConfig.resolve_data(template)

    assert resolved.output.staging_root_uri == f"{parent}/staging/multimodal-caption"


@pytest.mark.parametrize("tag", [False, True])
@pytest.mark.parametrize("base", [_OMITTED, "default", "experiment_02", "front_wide"])
def test_camera_tagging_preserves_reloadable_base_key(base: object, tmp_path: Path, *, tag: bool) -> None:
    """Tagging appends exactly once, including to a camera-named base."""
    output: dict[str, object] = {"tag_camera_key": tag}
    if base is not _OMITTED:
        output["result_key"] = base
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        _unresolved_config(str(tmp_path / "episodes.lance")) | {"output": output}
    )
    expected_base = "default" if base is _OMITTED else base
    assert config.output.result_key == expected_base
    assert config.effective_result_key == (f"{expected_base}_front_wide" if tag else expected_base)
    reloaded = ResolvedMultimodalCaptionConfig.resolve_data(config.model_dump(mode="json"))
    assert reloaded == config
    assert reloaded.effective_result_key == config.effective_result_key


def test_tagging_resolves_after_cli_overrides(tmp_path: Path) -> None:
    """Overrides choose the camera and base before validating the effective key."""
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        _unresolved_config(str(tmp_path / "episodes.lance")),
        overrides=["output.tag_camera_key=true", "output.result_key=run2", "context.camera_key=rear_fisheye"],
    )
    assert config.effective_result_key == "run2_rear_fisheye"


@pytest.mark.parametrize("camera", ["Front", "front.wide", "front-wide", "x" * 41])
def test_tagging_rejects_invalid_effective_keys_with_guidance(camera: str, tmp_path: Path) -> None:
    """Wider camera alphabets remain usable through explicit untagged keys."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance")) | {
        "context": {"variant": "video_only", "camera_key": camera},
        "output": {"tag_camera_key": True},
    }
    with pytest.raises(ValidationError, match="Turn tag_camera_key off"):
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)
    assert (
        ResolvedMultimodalCaptionConfig.resolve_data(
            unresolved_config | {"output": {"result_key": "camera_run"}}
        ).effective_result_key
        == "camera_run"
    )


def test_effective_key_length_boundary_and_staging_only_default(tmp_path: Path) -> None:
    """The composed key accepts 48 characters; staging-only output keeps default naming."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        unresolved_config | {"output": {"result_key": "a" * 37, "tag_camera_key": True}}
    )
    assert len(config.effective_result_key) == 48
    with pytest.raises(ValidationError, match="48 characters"):
        ResolvedMultimodalCaptionConfig.resolve_data(
            unresolved_config | {"output": {"result_key": "a" * 38, "tag_camera_key": True}}
        )
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        unresolved_config | {"output": {"staging_root_uri": str(tmp_path / "stage")}}
    )
    assert config.effective_result_key == "default"


@pytest.mark.parametrize("tag", [False, True])
@pytest.mark.parametrize("base", [_OMITTED, "default", "default_front_wide", "defaulted"])
def test_custom_prefix_is_rejected_before_tagging(base: object, tmp_path: Path, *, tag: bool) -> None:
    """Tagging does not make a reserved custom base acceptable."""
    output: dict[str, object] = {"tag_camera_key": tag}
    if base is not _OMITTED:
        output["result_key"] = base
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance")) | {
        "output": output,
        "inference": {"prompt": {"mode": "custom", "template": "Describe."}},
    }
    with pytest.raises(ValidationError, match="does not start with 'default'"):
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config)
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        unresolved_config | {"output": {"result_key": "custom", "tag_camera_key": tag}}
    )
    assert config.effective_result_key == ("custom_front_wide" if tag else "custom")


def test_explicit_null_tag_is_rejected(tmp_path: Path) -> None:
    """The tagging flag is a strict non-null boolean."""
    with pytest.raises(ValidationError):
        ResolvedMultimodalCaptionConfig.resolve_data(
            _unresolved_config(str(tmp_path / "episodes.lance")) | {"output": {"tag_camera_key": None}}
        )


def test_supported_models_are_accepted(tmp_path: Path) -> None:
    """The recipe accepts its exact model set and rejects unknown keys."""
    unresolved_config = _unresolved_config(str(tmp_path / "episodes.lance"))
    assert {
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config | {"model": {"variant": variant}}).model.variant
        for variant in ("qwen3_8_27b_fp8", "qwen3_8_27b", "cosmos3_nano", "cosmos3_super")
    } == {"qwen3_8_27b_fp8", "qwen3_8_27b", "cosmos3_nano", "cosmos3_super"}
    with pytest.raises(ValidationError):
        ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config | {"model": {"variant": "future_model"}})


def test_multicamera_examples_resolve() -> None:
    """Public examples use their recipe resolvers; runtime images may omit examples."""
    examples = Path(__file__).resolve().parents[5] / "examples"
    if not examples.exists():
        pytest.skip("examples directory is not included in runtime images")

    ResolvedMultimodalSplitConfig.resolve(examples / "multimodal-multicamera-split.yaml")
    for selection in ("front", "side", "rear-ego"):
        ResolvedMultimodalCaptionConfig.resolve(examples / f"multimodal-multicamera-{selection}-caption.yaml")
