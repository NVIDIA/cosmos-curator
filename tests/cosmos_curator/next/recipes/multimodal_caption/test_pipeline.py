# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused startup tests for compositional caption selection and preflight."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment import inputs
from cosmos_curator.next.recipes.multimodal_alignment import seconds_to_ns
from cosmos_curator.next.recipes.multimodal_caption import bindings, pipeline
from cosmos_curator.next.recipes.multimodal_caption.config import ResolvedMultimodalCaptionConfig
from cosmos_curator.next.recipes.multimodal_caption.contracts import (
    CONTRACT_DIGEST_METADATA,
    EGO_DECODER_MAPPING_DIGEST,
    CaptionInputProfile,
    caption_contract_digest,
    normalized_caption_contract,
    resolve_model,
    result_field_names,
    result_fields,
)
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.recipes.video_caption.inference import caption_llm_preprocess
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.sensors.contracts import TimestampSource


def _config(
    tmp_path: Path,
    variant: str,
    *,
    prompt: dict[str, str] | None = None,
    result_key: str = "default",
) -> object:
    context: dict[str, object] = {"variant": variant, "camera_key": "front_wide"}
    if variant != "video_only":
        context["ego"] = {"sensor_key": "ego", "topic": "/ego", "frame": "world", "clock": "test_clock"}
        if variant == "ego_trajectory_absolute_poses_with_relative_motion":
            context["ego"]["pose_convention"] = "rfu_body_local_enu_v1"  # type: ignore[index]
    return ResolvedMultimodalCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-caption",
            "input": {"episodes_lance_uri": str(tmp_path / "episodes.lance")},
            "context": context,
            "inference": {"prompt": prompt or {"mode": "default"}},
            "output": {"result_key": result_key},
        }
    )


def test_video_only_does_not_load_ego_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Context-free startup never touches the Ego decoder resource."""
    monkeypatch.setattr(
        bindings,
        "_load_ego_mapping",
        lambda: pytest.fail("video_only must not load the Ego mapping"),
    )

    class ReachedModelResolutionError(Exception):
        pass

    monkeypatch.setattr(
        bindings,
        "resolve_model",
        lambda _variant: (_ for _ in ()).throw(ReachedModelResolutionError),
    )
    with pytest.raises(ReachedModelResolutionError):
        pipeline.run_config(_config(tmp_path, "video_only"))  # type: ignore[arg-type]


def test_sensorlib_mapping_shape_and_digest_are_pinned() -> None:
    """Production maps embedded measurement times and lets sampling assign alignment."""
    mapping = bindings._load_ego_mapping()
    assert mapping["fields"]["sensor_timestamp_ns"] == {  # type: ignore[index]
        "from": "timestamp",
        "type": "protobuf_timestamp",
    }
    assert "align_timestamp_ns" not in mapping["fields"]
    assert mapping["fields"]["pose_valid"] == {"default": True}  # type: ignore[index]
    assert canonical_digest(mapping) == EGO_DECODER_MAPPING_DIGEST


@pytest.mark.parametrize(
    "variant",
    ["ego_trajectory_summary", "ego_trajectory_absolute_poses", "ego_trajectory_absolute_poses_with_relative_motion"],
)
def test_selected_ego_context_requires_mapping(variant: str, tmp_path: Path) -> None:
    """An Ego identity must not bind the digest of a missing decoder mapping."""
    config = _config(tmp_path, variant)
    with pytest.raises(ValueError, match="Ego context resolution requires a decoder mapping"):
        bindings._resolve_selected_context(config, mapping=None)


@pytest.mark.parametrize(
    "variant",
    ["ego_trajectory_summary", "ego_trajectory_absolute_poses", "ego_trajectory_absolute_poses_with_relative_motion"],
)
def test_resolved_prompt_is_bound_into_ego_adapter(variant: str, tmp_path: Path) -> None:
    """The adapter receives the single already resolved run template."""
    custom = "keep {unrelated} exactly: {ego_trajectory_context}"
    config = _config(tmp_path, variant, prompt={"mode": "custom", "template": custom}, result_key="custom")
    definition, ego, resolved = bindings._resolve_selected_context(config, mapping=bindings._load_ego_mapping())  # type: ignore[arg-type]
    assert definition.input_profile is CaptionInputProfile.EGO_TRAJECTORY
    input_runtime = bindings._resolve_input_runtime(
        definition,
        ego,
        camera_key="front_wide",
        prompt_template=resolved,
        mapping=bindings._load_ego_mapping(),
        config=config,
    )
    assert isinstance(input_runtime.context_stage, partial)
    assert input_runtime.context_stage.keywords["ego_stage"].keywords["policy"].clock == "test_clock"
    assert input_runtime.context_stage.keywords["ego_stage"].keywords["prompt_template"] == custom
    assert (
        input_runtime.context_stage.keywords["ego_stage"].keywords["prompt_template"]
        != definition.default_prompt_template
    )
    assert input_runtime.carried_result_columns == ("context_digest",)


def test_camera_preflight_failure_leaves_result_fields_absent(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
) -> None:
    """Camera selection is validated before digest-tagged namespace registration."""
    uri, _ = episode_dataset_factory()
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-caption",
            "input": {"episodes_lance_uri": uri},
            "context": {"variant": "video_only", "camera_key": "missing"},
            "inference": {"prompt": {"mode": "default"}},
            "output": {"result_key": "default"},
        }
    )
    with pytest.raises(ValueError, match="0 camera descriptors"):
        pipeline.run_config(config)
    expected = result_field_names("video_only", "default", "qwen3_8_27b_fp8")
    assert set(expected).isdisjoint(lance.dataset(uri).schema.names)


def test_ego_sensor_preflight_failure_leaves_result_fields_absent(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """Non-sensor Ego rows fail before the result namespace is claimed."""
    row = episode_factory(
        0,
        sensor_media=[sensor_factory()],
        timestamp_source=TimestampSource.CONTAINER_PTS,
    )
    row["timestamp_clock"] = ""
    uri, _ = episode_dataset_factory(rows=[row])
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-caption",
            "input": {"episodes_lance_uri": uri},
            "context": {
                "variant": "ego_trajectory_summary",
                "camera_key": "front_wide",
                "ego": {"sensor_key": "ego", "topic": "/ego", "frame": "world", "clock": "test_clock"},
            },
            "inference": {"prompt": {"mode": "default"}},
            "output": {"result_key": "default"},
        }
    )
    with pytest.raises(ValueError, match="must declare timestamp_clock"):
        pipeline.run_config(config)
    expected = result_field_names("ego_trajectory_summary", "default", "qwen3_8_27b_fp8")
    assert set(expected).isdisjoint(lance.dataset(uri).schema.names)


def test_ego_invalid_span_preflight_leaves_result_fields_absent(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """A non-positive Ego span fails before the result namespace is claimed."""
    row = episode_factory(0, sensor_media=[sensor_factory()])
    row["exclusive_end_ns"] = row["start_ns"]
    uri, _ = episode_dataset_factory(rows=[row])
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-caption",
            "input": {"episodes_lance_uri": uri},
            "context": {
                "variant": "ego_trajectory_summary",
                "camera_key": "front_wide",
                "ego": {"sensor_key": "ego", "topic": "/ego", "frame": "world", "clock": "test_clock"},
            },
            "inference": {"prompt": {"mode": "default"}},
            "output": {"result_key": "default"},
        }
    )
    with pytest.raises(ValueError, match="must have a positive duration"):
        pipeline.run_config(config)
    expected = result_field_names("ego_trajectory_summary", "default", "qwen3_8_27b_fp8")
    assert set(expected).isdisjoint(lance.dataset(uri).schema.names)


def test_video_only_default_and_custom_prompts_bind_exactly(tmp_path: Path) -> None:
    """Context-free bindings preserve exact prompts, identity, and schema metadata."""
    custom = "Describe this clip while preserving {anything} literally."
    cases = (
        (_config(tmp_path, "video_only"), "default"),
        (_config(tmp_path, "video_only", prompt={"mode": "custom", "template": custom}, result_key="custom"), "custom"),
    )
    identities: list[tuple[tuple[str, str], dict[str, object], str]] = []
    for raw_config, result_key in cases:
        definition, ego, prompt = bindings._resolve_selected_context(raw_config, mapping=None)  # type: ignore[arg-type]
        input_runtime = bindings._resolve_input_runtime(
            definition,
            ego,
            camera_key="front_wide",
            prompt_template=prompt,
            mapping=None,
            config=raw_config,
        )
        assert isinstance(input_runtime.context_stage, partial)
        assert input_runtime.carried_result_columns == ()
        assert input_runtime.identity_columns
        model = resolve_model("qwen3_8_27b_fp8")
        contract = normalized_caption_contract(
            model, "front_wide", definition, ego, prompt, result_key, camera_max_delta_ns=50_000_000
        )
        digest = caption_contract_digest(
            model, "front_wide", definition, ego, prompt, result_key, camera_max_delta_ns=50_000_000
        )
        fields = result_fields(definition.variant, result_key, model.key, ego=ego, digest=digest)
        assert all(field.metadata[CONTRACT_DIGEST_METADATA] == digest.encode() for field in fields)
        row = {"video_data_url": "data:video/mp4;base64,AAAA", "download_error_type": None}
        request = caption_llm_preprocess(
            row,
            prompt_template=prompt,
            request_mm_processor_kwargs={},
            sampling_params={"max_tokens": 1},
        )
        assert request["messages"][0]["content"][1] == {"type": "text", "text": prompt}
        assert "rendered_prompt" not in row
        identities.append((result_field_names(definition.variant, result_key, model.key), contract, digest))

    assert identities[0][0] != identities[1][0]
    assert identities[0][1] != identities[1][1]
    assert identities[0][2] != identities[1][2]
    assert "{anything}" in custom


def test_changed_prompt_cannot_reuse_null_registered_namespace(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Digest-tagged fields reject a changed contract even before any terminal value exists."""
    uri, _ = episode_dataset_factory()

    def config(prompt: str) -> object:
        return ResolvedMultimodalCaptionConfig.resolve_data(
            {
                "schema_version": 1,
                "kind": "multimodal-caption",
                "input": {"episodes_lance_uri": uri},
                "context": {"variant": "video_only", "camera_key": "front_wide"},
                "inference": {"prompt": {"mode": "custom", "template": prompt}},
                "output": {"result_key": "custom"},
            }
        )

    def stop(*_args: object, **_kwargs: object) -> None:
        msg = "Model weights unavailable"
        raise FileNotFoundError(msg)

    monkeypatch.setattr(pipeline, "start_ray", stop)
    with pytest.raises(FileNotFoundError, match="Model weights"):
        pipeline.run_config(config("first prompt"))  # type: ignore[arg-type]
    fields = result_field_names("video_only", "custom", "qwen3_8_27b_fp8")
    assert set(fields) <= set(lance.dataset(uri).schema.names)
    before = lance.dataset(uri).to_table().to_pylist()
    with pytest.raises(ValueError, match="Choose a new result_key") as caught:
        pipeline.run_config(config("changed prompt"))  # type: ignore[arg-type]
    assert "model revision, tolerances, or context settings" in str(caught.value)
    assert "set tag_camera_key: true" in str(caught.value)
    assert lance.dataset(uri).to_table().to_pylist() == before


def test_ambiguous_tagged_keys_reject_incompatible_camera(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    episode_factory: Callable[..., dict[str, object]],
    camera_factory: Callable[..., dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two concatenations producing a_b_c cannot share a different camera contract."""
    uri, _ = episode_dataset_factory(
        rows=[
            episode_factory(
                0,
                camera_media=[
                    camera_factory("c", "1"),
                    camera_factory("b_c", "2"),
                ],
            )
        ]
    )
    unresolved_config = {
        "schema_version": 1,
        "kind": "multimodal-caption",
        "input": {"episodes_lance_uri": uri},
        "context": {"variant": "video_only", "camera_key": "c"},
        "inference": {"prompt": {"mode": "default"}},
        "output": {"result_key": "a_b", "tag_camera_key": True},
    }

    def stop_before_inference(*_args: object, **_kwargs: object) -> None:
        raise InterruptedError

    monkeypatch.setattr(pipeline, "start_ray", stop_before_inference)
    with pytest.raises(InterruptedError):
        pipeline.run_config(ResolvedMultimodalCaptionConfig.resolve_data(unresolved_config))
    version = lance.dataset(uri).version
    other = ResolvedMultimodalCaptionConfig.resolve_data(
        unresolved_config
        | {
            "context": {"variant": "video_only", "camera_key": "b_c"},
            "output": {"result_key": "a", "tag_camera_key": True},
        }
    )
    with pytest.raises(ValueError, match="Choose a new base result_key") as caught:
        pipeline.run_config(other)
    assert "model revision, tolerances, or context settings" in str(caught.value)
    assert "set tag_camera_key: true" not in str(caught.value)
    assert lance.dataset(uri).version == version


def test_plain_registration_value_error_propagates_unchanged(
    tmp_path: Path,
    episode_factory: Callable[..., dict[str, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unrelated registration error retains its identity and diagnostic text."""
    config = _config(tmp_path, "video_only")
    lance.write_dataset(
        pa.Table.from_pylist([episode_factory(0)], schema=EPISODE_SCHEMA),
        str(tmp_path / "episodes.lance"),
        data_storage_version="2.2",
    )
    original = ValueError("original registration diagnostic")

    def reject(*_args: object, **_kwargs: object) -> None:
        raise original

    monkeypatch.setattr(inputs, "register_fields", reject)
    with pytest.raises(ValueError, match="original registration diagnostic") as caught:
        pipeline.run_config(config)  # type: ignore[arg-type]
    assert caught.value is original
    assert str(caught.value) == "original registration diagnostic"


@pytest.mark.parametrize("field_index", [0, 1])
def test_partial_caption_pair_keeps_registration_error(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    field_index: int,
) -> None:
    """A missing half of the result pair is not diagnosed as a changed contract."""
    uri, dataset = episode_dataset_factory()
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-caption",
            "input": {"episodes_lance_uri": uri},
            "context": {"variant": "video_only", "camera_key": "front_wide"},
            "inference": {"prompt": {"mode": "default"}},
        }
    )
    fields = bindings.resolve_bindings(config).spec.output_fields
    dataset.add_columns(pa.schema([fields[field_index]]))
    version = lance.dataset(uri).version
    with pytest.raises(ValueError, match=r"^Output fields are registered as one set\. Present:") as caught:
        pipeline.run_config(config)
    assert "Choose a new" not in str(caught.value)
    assert lance.dataset(uri).version == version


@pytest.mark.parametrize(
    "variant", ["ego_trajectory_absolute_poses", "ego_trajectory_absolute_poses_with_relative_motion"]
)
def test_bindings_compose_result_identity_and_context_builder(variant: str, tmp_path: Path) -> None:
    """Selected context and result identity reach bindings without a pair table."""
    config = _config(tmp_path, variant)
    resolved = bindings.resolve_bindings(config)
    runtime = bindings.resolve_runtime(config)
    assert resolved.spec.result_contract == runtime.contract
    assert resolved.spec.owner == "multimodal-caption"
    assert resolved.spec.output_fields == runtime.fields
    assert resolved.spec.error_column == f"{runtime.metadata_field_name}.error_type"
    assert isinstance(runtime.context_stage, partial)
    builder = runtime.context_stage.keywords["ego_stage"].keywords["build_context"]
    assert builder.__name__ == f"build_{variant}"


@pytest.mark.parametrize(
    "variant",
    [
        "video_only",
        "ego_trajectory_summary",
        "ego_trajectory_absolute_poses",
        "ego_trajectory_absolute_poses_with_relative_motion",
    ],
)
def test_caption_execution_uses_the_identity_policy(variant: str) -> None:
    """Every caption variant binds its normalized camera and trajectory settings to execution."""
    value = {
        "schema_version": 1,
        "kind": "multimodal-caption",
        "input": {"episodes_lance_uri": "/data/episodes.lance"},
        "context": {"variant": variant, "camera_key": "front", "camera_max_delta_s": 0.031},
        "inference": {"prompt": {"mode": "default"}},
    }
    if variant != "video_only":
        value["context"]["ego"] = {"sensor_key": "ego", "topic": "/ego", "frame": "world", "max_delta_s": 0.009}
        if variant.endswith("with_relative_motion"):
            value["context"]["ego"]["pose_convention"] = "rfu_body_local_enu_v1"
    cfg = ResolvedMultimodalCaptionConfig.resolve_data(value)
    definition, ego, prompt = bindings._resolve_selected_context(
        cfg, mapping=None if variant == "video_only" else cfg.context.ego.resolved_mapping()
    )
    input_runtime = bindings._resolve_input_runtime(
        definition,
        ego,
        camera_key="front",
        prompt_template=prompt,
        mapping=None if ego is None else cfg.context.ego.resolved_mapping(),
        config=cfg,
    )
    assert input_runtime.context_stage.keywords["max_delta_ns"] == seconds_to_ns(cfg.context.camera_max_delta_s)
    contract = normalized_caption_contract(
        resolve_model(cfg.model.variant),
        "front",
        definition,
        ego,
        prompt,
        cfg.effective_result_key,
        camera_max_delta_ns=seconds_to_ns(cfg.context.camera_max_delta_s),
    )
    assert contract["video"]["max_delta_ns"] == 31_000_000
    if ego is not None:
        assert input_runtime.context_stage.keywords["ego_stage"].keywords["policy"].max_delta_ns == 9_000_000
        assert contract["ego_context"]["qualification"]["max_delta_ns"] == 9_000_000
