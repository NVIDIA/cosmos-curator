# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the strict, versioned video-caption configuration."""

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cosmos_curator.next.recipes.video_caption.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_caption.config import ResolvedVideoCaptionConfig, VideoCaptionExecutionConfig
from cosmos_curator.next.recipes.video_caption.pipeline_kind import PIPELINE_KIND


def _minimal(media_root: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "kind": "video-caption",
        "input": {"media_root": media_root},
        "model": {"variant": "qwen3_8_27b_fp8"},
    }


def test_defaults_derive_contract_paths_for_s3() -> None:
    """S3 defaults remain under the normalized video-transcode media root."""
    config = ResolvedVideoCaptionConfig.resolve_data(_minimal("s3://example-bucket/curated/video-transcode/"))

    assert config.input.media_root == "s3://example-bucket/curated/video-transcode"
    assert config.input.clips_lance_uri == "s3://example-bucket/curated/video-transcode/lance"
    assert config.output.staging_root_uri == "s3://example-bucket/curated/video-transcode/staging/video-caption"
    assert config.execution.storage_profile == "default"
    assert config.execution.inference_concurrency == "auto"
    assert config.execution.media_concurrency == "auto"
    assert config.execution.inference_batch_size == 32
    assert config.execution.max_concurrent_batches == 8
    assert config.execution.lance_read_batch_size == 256
    assert config.execution.rows_per_checkpoint == 1_000
    assert config.execution.max_fragments is None


@pytest.mark.parametrize("field", ["inference_concurrency", "media_concurrency"])
def test_schema_publishes_the_concurrency_choices(field: str) -> None:
    """An author can discover the numeric lower bound and the automatic option in the field schema."""
    choices = VideoCaptionExecutionConfig.model_json_schema()["properties"][field]["anyOf"]
    assert {"type": "integer", "minimum": 1} in choices
    assert {"type": "string", "const": "auto"} in choices


def test_defaults_derive_absolute_local_paths(tmp_path: Path) -> None:
    """Local defaults resolve to absolute shared-filesystem paths."""
    config = ResolvedVideoCaptionConfig.resolve_data(_minimal(str(tmp_path / "media")))

    assert config.input.media_root == str((tmp_path / "media").resolve())
    assert config.input.clips_lance_uri == str((tmp_path / "media/lance").resolve())
    assert config.output.staging_root_uri == str((tmp_path / "media/staging/video-caption").resolve())


@pytest.mark.parametrize(
    "update",
    [
        {"schema_version": 2},
        {"kind": "video_caption"},
        {"unexpected": True},
        {"model": {"variant": "Qwen/Qwen3.8-27B-FP8"}},
        {"execution": {"inference_batch_size": "32"}},
        {"execution": {"preset": "unknown"}},
        {"execution": {"preset": "gb300_fp8"}, "model": {"variant": "qwen3_8_27b"}},
        {"execution": {"inference_concurrency": 0}},
        {"execution": {"media_concurrency": 0}},
        {"execution": {"max_model_len": 1}},
        {"execution": {"max_num_batched_tokens": 0}},
        {"execution": {"gpu_memory_utilization": 0.0}},
        {"execution": {"gpu_memory_utilization": 1.1}},
        {"execution": {"max_model_len": "32768"}},
        {"execution": {"parquet_rows_per_file": 4_096}},
        {"execution": {"max_fragments": 0}},
        {"input": {"media_root": "https://example.com/clips"}},
    ],
)
def test_config_rejects_non_contract_values(update: dict[str, object]) -> None:
    """Strict v1 config rejects aliases, extras, coercion, and arbitrary models."""
    raw = _minimal("s3://example-bucket/media") | update
    if "model" not in update:
        raw["model"] = {"variant": "qwen3_8_27b_fp8"}
    if "input" not in update:
        raw["input"] = {"media_root": "s3://example-bucket/media"}

    with pytest.raises(ValidationError):
        ResolvedVideoCaptionConfig.resolve_data(raw)


def test_max_model_len_defaults_to_vllm_and_accepts_an_override() -> None:
    """Null leaves the engine at vLLM's default; a dotted override sets the limit."""
    default = ResolvedVideoCaptionConfig.resolve_data(_minimal("s3://example-bucket/media"))
    overridden = ResolvedVideoCaptionConfig.resolve_data(
        _minimal("s3://example-bucket/media"),
        overrides=["execution.max_model_len=32768"],
    )

    assert default.execution.max_model_len is None
    assert overridden.execution.max_model_len == 32_768


def test_gb300_preset_renders_only_the_three_measured_overrides(tmp_path: Path) -> None:
    """The shortcut expands to a runnable config without changing the caption contract."""
    path = tmp_path / "caption.yaml"
    path.write_text(PIPELINE_KIND.template_yaml(), encoding="utf-8")
    defaults = ResolvedVideoCaptionConfig.resolve(path)
    rendered = json.loads(PIPELINE_KIND.render(path, ["execution.preset=gb300_fp8"]))

    assert rendered["execution"] == defaults.execution.model_dump() | {
        "max_concurrent_batches": 4,
        "max_num_batched_tokens": 16_384,
        "gpu_memory_utilization": 0.90,
    }
    assert "preset" not in rendered["execution"]
    resolved_with_preset = ResolvedVideoCaptionConfig.resolve(path, overrides=["execution.preset=gb300_fp8"])
    tuned = ResolvedVideoCaptionConfig.resolve_data(rendered)
    assert tuned == resolved_with_preset
    assert resolve_bindings(tuned).spec.contract_digest == resolve_bindings(defaults).spec.contract_digest
    with pytest.raises(ValidationError, match="has no effect"):
        ResolvedVideoCaptionConfig.resolve_data(rendered, overrides=["execution.preset=gb300_fp8"])


def test_explicit_execution_fields_win_over_the_preset() -> None:
    """A file can request vLLM's default with null, and --set still wins over the file."""
    config = ResolvedVideoCaptionConfig.resolve_data(
        _minimal("s3://example-bucket/media")
        | {"execution": {"preset": "gb300_fp8", "gpu_memory_utilization": None, "max_concurrent_batches": 2}},
        overrides=["execution.max_concurrent_batches=3"],
    )
    assert config.execution.gpu_memory_utilization is None
    assert config.execution.max_concurrent_batches == 3
    assert config.execution.max_num_batched_tokens == 16_384


def test_bf16_variant_and_execution_overrides_resolve() -> None:
    """The second pinned variant and dotted execution overrides are supported."""
    config = ResolvedVideoCaptionConfig.resolve_data(
        _minimal("s3://example-bucket/media"),
        overrides=[
            "model.variant=qwen3_8_27b",
            "execution.inference_concurrency=4",
            "execution.media_concurrency=8",
            "execution.progress=true",
        ],
    )

    assert config.model.variant == "qwen3_8_27b"
    assert config.execution.inference_concurrency == 4
    assert config.execution.media_concurrency == 8
    assert config.execution.progress is True


def test_yaml_loader_and_explicit_locations(tmp_path: Path) -> None:
    """YAML accepts explicit local Lance and recovery locations."""
    config_path = tmp_path / "caption.yaml"
    config_path.write_text(
        yaml.safe_dump(
            _minimal("s3://example-bucket/media")
            | {
                "input": {
                    "media_root": "s3://example-bucket/media",
                    "clips_lance_uri": str(tmp_path / "clips.lance"),
                },
                "output": {"staging_root_uri": str(tmp_path / "recovery")},
            }
        ),
        encoding="utf-8",
    )

    config = ResolvedVideoCaptionConfig.resolve(config_path)

    assert config.input.clips_lance_uri == str((tmp_path / "clips.lance").resolve())
    assert config.output.staging_root_uri == str((tmp_path / "recovery").resolve())


def test_template_resolves_with_an_empty_model_section() -> None:
    """The variant shown in the example can be omitted inside the required model section."""
    template = PIPELINE_KIND.template_config()
    assert {"execution", "output"}.isdisjoint(template)
    assert "clips_lance_uri" not in template["input"]
    assert ResolvedVideoCaptionConfig.resolve_data(
        {**template, "model": {}}
    ) == ResolvedVideoCaptionConfig.resolve_data(template)
