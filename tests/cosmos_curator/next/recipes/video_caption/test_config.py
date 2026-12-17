# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the strict, versioned video-caption configuration."""

import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from cosmos_curator.next.recipes.video_caption.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_caption.config import (
    EndpointCaptionModelConfig,
    EndpointVideoCaptionExecutionConfig,
    ResolvedVideoCaptionConfig,
    VideoCaptionExecutionConfig,
    VideoCaptionModelConfig,
    endpoint_model_slug,
)
from cosmos_curator.next.recipes.video_caption.pipeline_kind import PIPELINE_KIND


def _minimal(media_root: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "kind": "video-caption",
        "input": {"media_root": media_root},
        "model": {"name": "qwen3_8_27b_fp8"},
    }


def _minimal_endpoint(media_root: str) -> dict[str, object]:
    return {
        "schema_version": 1,
        "kind": "video-caption",
        "backend": "endpoint",
        "input": {"media_root": media_root},
        "model": {"name": "example/nim-vlm"},
    }


def test_defaults_derive_contract_paths_for_s3() -> None:
    """S3 defaults remain under the normalized video-transcode media root."""
    config = ResolvedVideoCaptionConfig.resolve_data(_minimal("s3://example-bucket/curated/video-transcode/"))

    assert config.backend == "vllm"
    assert isinstance(config.model, VideoCaptionModelConfig)
    assert isinstance(config.execution, VideoCaptionExecutionConfig)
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
        {"backend": "local"},
        {"backend": "openai_compatible"},
        {"unexpected": True},
        {"model": {"variant": "qwen3_8_27b_fp8"}},
        {"model": {"name": "Qwen/Qwen3.8-27B-FP8"}},
        {"execution": {"inference_batch_size": "32"}},
        {"execution": {"preset": "unknown"}},
        {"execution": {"preset": "gb300_fp8"}, "model": {"name": "qwen3_8_27b"}},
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
        raw["model"] = {"name": "qwen3_8_27b_fp8"}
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

    assert isinstance(default.execution, VideoCaptionExecutionConfig)
    assert isinstance(overridden.execution, VideoCaptionExecutionConfig)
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
    assert isinstance(config.execution, VideoCaptionExecutionConfig)
    assert config.execution.gpu_memory_utilization is None
    assert config.execution.max_concurrent_batches == 3
    assert config.execution.max_num_batched_tokens == 16_384


def test_bf16_variant_and_execution_overrides_resolve() -> None:
    """The second pinned model and dotted execution overrides are supported."""
    config = ResolvedVideoCaptionConfig.resolve_data(
        _minimal("s3://example-bucket/media"),
        overrides=[
            "model.name=qwen3_8_27b",
            "execution.inference_concurrency=4",
            "execution.media_concurrency=8",
            "execution.progress=true",
        ],
    )

    assert config.model.name == "qwen3_8_27b"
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


def test_template_resolves_with_an_empty_model_section_and_includes_endpoint_comments() -> None:
    """The model name in the example can be omitted for vLLM, and the template comments explain endpoint mode."""
    template = PIPELINE_KIND.template_config()
    assert {"backend", "execution", "output"}.isdisjoint(template)
    assert "clips_lance_uri" not in template["input"]
    assert ResolvedVideoCaptionConfig.resolve_data(
        {**template, "model": {}}
    ) == ResolvedVideoCaptionConfig.resolve_data(template)

    template_yaml = PIPELINE_KIND.template_yaml()
    assert "# backend: endpoint" in template_yaml
    assert "#   endpoint_profile: default" in template_yaml
    assert yaml.safe_load(template_yaml) == template


@pytest.mark.parametrize(
    ("model_name", "expected_slug"),
    [
        ("example/nim-vlm", "nim_vlm"),
        ("org/suborg/nemotron-3-nano-omni-30b-a3b-reasoning", "nemotron_3_nano_omni_30b_a3b_reasoning"),
        ("Qwen/Qwen3.8-27B-FP8", "qwen3_8_27b_fp8"),
        ("gpt-4.1-mini", "gpt_4_1_mini"),
        ("org/7b-vlm", "7b_vlm"),
    ],
)
def test_endpoint_model_slug_strips_prefixes_and_normalizes(model_name: str, expected_slug: str) -> None:
    """Endpoint output column slugs strip '/' prefixes and normalize punctuation to snake_case."""
    assert endpoint_model_slug(model_name) == expected_slug


def test_endpoint_config_defaults_and_render_round_trip(tmp_path: Path) -> None:
    """Endpoint mode resolves CPU-only execution defaults and round-trips through render without local GPU knobs."""
    path = tmp_path / "endpoint.yaml"
    path.write_text(yaml.safe_dump(_minimal_endpoint("s3://example-bucket/curated/video-transcode")), encoding="utf-8")

    config = ResolvedVideoCaptionConfig.resolve(path)
    assert config.backend == "endpoint"
    assert isinstance(config.model, EndpointCaptionModelConfig)
    assert isinstance(config.execution, EndpointVideoCaptionExecutionConfig)
    assert config.model.name == "example/nim-vlm"
    assert config.model.sampling.max_tokens == 8_192
    assert config.model.sampling.reasoning_effort == "none"
    assert config.model.sampling.extra_body == {}
    assert config.execution.endpoint_profile == "default"
    assert config.execution.inference_concurrency == 4
    assert config.execution.inference_batch_size == 16
    assert config.execution.max_concurrent_requests == 8
    assert config.execution.inference_cpus == 1.0
    assert config.execution.request_timeout_s == 120.0
    assert config.execution.connect_timeout_s == 15.0
    assert config.execution.max_request_attempts == 5

    rendered = json.loads(PIPELINE_KIND.render(path, []))
    assert rendered["backend"] == "endpoint"
    assert "tensor_parallel_size" not in rendered["execution"]
    assert "gpu_memory_utilization" not in rendered["execution"]
    assert "max_model_len" not in rendered["execution"]
    assert "base_url" not in rendered["model"]
    assert "api_key" not in rendered["model"]
    assert "base_url" not in rendered["execution"]
    assert "api_key" not in rendered["execution"]
    assert ResolvedVideoCaptionConfig.resolve_data(rendered) == config


def test_vllm_explicit_backend_matches_default_omitted_backend() -> None:
    """Writing backend: vllm produces the exact same config as omitting backend."""
    omitted = ResolvedVideoCaptionConfig.resolve_data(_minimal("s3://example-bucket/media"))
    explicit = ResolvedVideoCaptionConfig.resolve_data(_minimal("s3://example-bucket/media") | {"backend": "vllm"})
    assert explicit == omitted


def test_cli_overrides_can_switch_template_from_vllm_to_endpoint() -> None:
    """Unified model.name lets --set overrides switch the template directly to endpoint mode."""
    resolved = ResolvedVideoCaptionConfig.resolve_data(
        PIPELINE_KIND.template_config(),
        overrides=["backend=endpoint", "model.name=example/nim-vlm", "model.sampling.reasoning_effort=null"],
    )
    assert resolved.backend == "endpoint"
    assert isinstance(resolved.model, EndpointCaptionModelConfig)
    assert isinstance(resolved.execution, EndpointVideoCaptionExecutionConfig)
    assert resolved.model.name == "example/nim-vlm"
    assert resolved.model.sampling.reasoning_effort is None


@pytest.mark.parametrize(
    "extra_body",
    [
        {"model": "other"},
        {"stream": True},
        {"temperature": 0.3},
        {"bad": float("nan")},
        {"items": [{"weight": float("inf")}]},
        {"chat_template_kwargs": {1: False, "enable_thinking": False}},
        {"logit_bias": {123: -100}},
        {"items": [{1: "non-string"}]},
    ],
)
def test_endpoint_config_rejects_reserved_fields_and_invalid_json(extra_body: dict[str, object]) -> None:
    """Endpoint extensions must use finite JSON values and cannot override request fields."""
    config = _minimal_endpoint("s3://example-bucket/media")
    model = config["model"]
    assert isinstance(model, dict)
    model["sampling"] = {"extra_body": extra_body}
    with pytest.raises(ValidationError, match="extra_body"):
        ResolvedVideoCaptionConfig.resolve_data(config)


@pytest.mark.parametrize(("field", "value"), [("api_key", "example-key"), ("base_url", "https://nim.example.com/v1")])
def test_extra_body_rejects_endpoint_settings_without_echoing_values(field: str, value: str) -> None:
    """Connection details belong in runtime profiles and must stay out of CLI diagnostics."""
    with pytest.raises(ValidationError, match=field) as exc:
        ResolvedVideoCaptionConfig.resolve_data(
            _minimal_endpoint("s3://example-bucket/media"), overrides=[f"model.sampling.extra_body.{field}={value}"]
        )
    assert value not in str(exc.value)


@pytest.mark.parametrize(
    "update",
    [
        {"model": {}},
        {"model": {"name": "auto"}},
        {"model": {"name": "AUTO"}},
        {"model": {"name": " example/vlm "}},
        {"model": {"name": "org/---"}},
        {"model": {"name": "org/vlm/"}},
        {"model": {"name": "example/vlm", "prompt": "   "}},
        {"model": {"name": "example/vlm", "result_key": "nim"}},
        {"model": {"name": "example/vlm", "base_url": "https://nim.example.com/v1"}},
        {"execution": {"preset": "gb300_fp8"}},
        {"execution": {"tensor_parallel_size": 2}},
        {"execution": {"gpu_memory_utilization": 0.9}},
        {"execution": {"max_model_len": 32_768}},
        {"execution": {"endpoint_profile": " default "}},
        {"execution": {"request_timeout_s": 10.0, "connect_timeout_s": 15.0}},
        {"execution": {"retry_initial_backoff_s": 10.0, "retry_max_backoff_s": 5.0}},
        {"execution": {"max_concurrent_requests": 0}},
        {"execution": {"max_request_attempts": 0}},
    ],
)
def test_endpoint_config_rejects_invalid_and_vllm_only_values(update: dict[str, object]) -> None:
    """Endpoint mode rejects auto models, unslugifiable names, secrets/URLs in config, and vLLM-only knobs."""
    raw = _minimal_endpoint("s3://example-bucket/media") | update
    with pytest.raises(ValidationError):
        ResolvedVideoCaptionConfig.resolve_data(raw)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("endpoint_profile", "default"),
        ("request_timeout_s", 60.0),
        ("max_concurrent_requests", 4),
        ("max_request_attempts", 3),
    ],
)
def test_vllm_config_rejects_endpoint_only_execution_fields(field: str, value: object) -> None:
    """VLLM mode rejects remote-endpoint execution fields."""
    raw = _minimal("s3://example-bucket/media") | {"execution": {field: value}}
    with pytest.raises(ValidationError) as exc:
        ResolvedVideoCaptionConfig.resolve_data(raw)
    assert exc.value.errors()[0]["loc"] == ("execution", field)


@pytest.mark.parametrize(
    ("backend", "field", "settings"),
    [
        ("vllm", "execution", EndpointVideoCaptionExecutionConfig()),
        ("vllm", "model", EndpointCaptionModelConfig(name="example/nim-vlm")),
        ("endpoint", "execution", VideoCaptionExecutionConfig()),
        ("endpoint", "model", VideoCaptionModelConfig()),
    ],
)
def test_mismatched_backend_instances_are_rejected_at_the_field(backend: str, field: str, settings: object) -> None:
    """Programmatic validation identifies the section that belongs to the other backend."""
    config = _minimal("s3://example-bucket/media") | {"backend": backend, field: settings}
    with pytest.raises(ValidationError) as exc:
        ResolvedVideoCaptionConfig.model_validate(config)
    assert exc.value.errors()[0]["loc"] == (field,)


def test_published_schema_accepts_valid_vllm_and_endpoint_configs() -> None:
    """Published JSON Schema is valid Draft 2020-12 and accepts runnable vLLM and endpoint configs."""
    schema = json.loads(PIPELINE_KIND.schema_json())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    template = PIPELINE_KIND.template_config()
    endpoint_minimal = _minimal_endpoint("s3://example-bucket/media")
    valid_configs = [
        template,
        {**template, "model": {}},
        {**template, "backend": "vllm", "execution": {"tensor_parallel_size": 2}},
        ResolvedVideoCaptionConfig.resolve_data(template).model_dump(mode="json", by_alias=True, round_trip=True),
        endpoint_minimal,
        {
            **endpoint_minimal,
            "model": {"name": "example/nim-vlm", "prompt": "Describe.", "sampling": {"max_tokens": 1024}},
            "execution": {"endpoint_profile": "prod", "max_concurrent_requests": 4},
        },
        ResolvedVideoCaptionConfig.resolve_data(endpoint_minimal).model_dump(
            mode="json", by_alias=True, round_trip=True
        ),
    ]

    for config in valid_configs:
        assert list(validator.iter_errors(config)) == []
        ResolvedVideoCaptionConfig.resolve_data(config)


@pytest.mark.parametrize(
    "config",
    [
        _minimal_endpoint("s3://example-bucket/media") | {"model": {}},
        _minimal_endpoint("s3://example-bucket/media") | {"execution": {"preset": "gb300_fp8"}},
        _minimal_endpoint("s3://example-bucket/media") | {"execution": {"tensor_parallel_size": 2}},
        _minimal_endpoint("s3://example-bucket/media") | {"execution": {"max_model_len": 32_768}},
        _minimal("s3://example-bucket/media") | {"model": {"name": "example/nim-vlm"}},
        _minimal("s3://example-bucket/media") | {"model": {"name": "qwen3_8_27b_fp8", "prompt": "Describe."}},
        _minimal("s3://example-bucket/media")
        | {"backend": "vllm", "model": {"name": "qwen3_8_27b_fp8", "sampling": {"max_tokens": 512}}},
        _minimal("s3://example-bucket/media") | {"execution": {"endpoint_profile": "default"}},
        _minimal("s3://example-bucket/media") | {"backend": "vllm", "execution": {"request_timeout_s": 60.0}},
    ],
)
def test_published_schema_enforces_backend_specific_sections(config: dict[str, object]) -> None:
    """Published JSON Schema rejects backend-mismatched model and execution configs just like runtime validation."""
    validator = Draft202012Validator(json.loads(PIPELINE_KIND.schema_json()))

    assert list(validator.iter_errors(config))
    with pytest.raises(ValidationError):
        ResolvedVideoCaptionConfig.resolve_data(config)
