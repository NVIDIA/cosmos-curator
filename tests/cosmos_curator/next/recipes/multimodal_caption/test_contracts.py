# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for compositional multimodal caption contracts."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from typing import Any, get_args

import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_alignment import seconds_to_ns
from cosmos_curator.next.recipes.multimodal_caption import contracts
from cosmos_curator.next.recipes.multimodal_caption.config import (
    ContextVariant,
    EgoContextConfig,
    ModelVariant,
    VideoOnlyContextConfig,
)
from cosmos_curator.next.recipes.multimodal_caption.contracts import (
    ABSOLUTE_POSES_SERIALIZATION,
    CONTEXT_DEFINITIONS,
    CONTRACT_DIGEST_METADATA,
    EGO_CONTEXT_CADENCE_PERIOD_NS,
    EGO_CONTEXT_MAX_NEAREST_POSE_DELTA_NS,
    EGO_PROMPT_SENTINEL,
    EGO_PROMPT_TEMPLATE,
    FIELD_SET_METADATA,
    SUMMARY_SERIALIZATION,
    CaptionContextDefinition,
    CaptionInputProfile,
    EgoContextIdentity,
    build_terminal_result_row,
    caption_contract_digest,
    caption_inference_bindings,
    logical_result_fields,
    normalized_caption_contract,
    resolve_context_definition,
    resolve_ego_identity,
    resolve_model,
    resolve_prompt_template,
    result_field_names,
    result_fields,
    staged_result_schema,
    validate_terminal_row,
)
from cosmos_curator.next.recipes.multimodal_caption.ego_context import POSE_CONVENTION
from cosmos_curator.next.recipes.video_caption.contracts import (
    DEFAULT_PROMPT,
    resolve_model_spec,
    resolved_max_output_tokens,
    resolved_sampling_params,
)
from cosmos_curator.next.recipes.video_caption.contracts import (
    normalized_caption_contract as normalized_clip_caption_contract,
)
from cosmos_curator.next.recipes.video_caption.inference import caption_llm_preprocess

_DEFAULT_CAMERA_MAX_DELTA_NS = seconds_to_ns(
    VideoOnlyContextConfig(variant="video_only", camera_key="front").camera_max_delta_s
)
_MODELS = ("qwen3_8_27b_fp8", "qwen3_8_27b", "cosmos3_nano", "cosmos3_super")
_CONTEXTS = (
    "video_only",
    "ego_trajectory_summary",
    "ego_trajectory_absolute_poses",
    "ego_trajectory_absolute_poses_with_relative_motion",
)


def _resolved_context(variant: str) -> tuple[CaptionContextDefinition, EgoContextIdentity | None, str]:
    definition = resolve_context_definition(variant)
    ego = resolve_ego_identity(
        definition,
        sensor_key=None if variant == "video_only" else "ego",
        topic=None if variant == "video_only" else "/ego",
        frame=None if variant == "video_only" else "world",
        clock=None if variant == "video_only" else "test_clock",
        pose_convention=POSE_CONVENTION if variant == "ego_trajectory_absolute_poses_with_relative_motion" else None,
    )
    return definition, ego, resolve_prompt_template(definition, mode="default", custom_template=None)


def _identity(variant: str = "video_only", model_key: str = "qwen3_8_27b_fp8") -> tuple[Any, ...]:
    definition, ego, prompt = _resolved_context(variant)
    model = resolve_model(model_key)
    digest = caption_contract_digest(
        model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )
    return model, definition, ego, prompt, digest


def test_ego_identity_default_matches_alignment_config() -> None:
    """Identity helper defaults must track the recipe's configured pose tolerance."""
    assert (
        seconds_to_ns(EgoContextConfig(sensor_key="ego", topic="/ego", frame="world").max_delta_s)
        == EGO_CONTEXT_MAX_NEAREST_POSE_DELTA_NS
    )


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("video_only", "ca2747954e49c68d858dc58f1012d4bf046bc2277ffa6fd8f5026528006e8f20"),
        ("ego_trajectory_summary", "087074833c94a27700248fcb160633ace493e840795e68fbf730cd88768b48a4"),
        ("ego_trajectory_absolute_poses", "2fefaa0b0e70afa396d2620309e76160ca69fd872cbf3a167045d8395a9b386f"),
        (
            "ego_trajectory_absolute_poses_with_relative_motion",
            "33583c4208a5df7a2a5e43b287b52755f24a8d9be388b4ee987f96e937c9c58b",
        ),
    ],
)
def test_explicit_camera_bound_preserves_qualified_contracts(variant: str, expected: str) -> None:
    """Pin the post-camera-bound contract digests for all four context variants."""
    assert _identity(variant)[-1] == expected


def test_independent_model_and_context_selections_compose() -> None:
    """Each independent model and context choice yields one complete contract."""
    assert tuple(CONTEXT_DEFINITIONS) == _CONTEXTS
    assert get_args(ModelVariant) == _MODELS
    assert get_args(ContextVariant) == _CONTEXTS
    field_names = set()
    digests = set()
    for model_key in _MODELS:
        for variant in _CONTEXTS:
            model, definition, ego, prompt, digest = _identity(variant, model_key)
            contract = normalized_caption_contract(
                model,
                "front_wide",
                definition,
                ego,
                prompt,
                "default",
                camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS,
            )
            names = result_field_names(variant, "default", model_key)
            assert [field["name"] for field in contract["fields"]] == list(names)
            assert contract["context_variant"] == variant
            assert contract["model"]["id"] == model.model_id
            assert contract["video"]["encoding"] == {
                "codec": "h264",
                "bit_rate": 8_000_000,
                "pixel_format": "yuv420p",
                "gop_size": 30,
            }
            assert len(digest) == 64
            field_names.update(names)
            digests.add(digest)
    combinations = len(_MODELS) * len(_CONTEXTS)
    assert len(field_names) == combinations * 2
    assert len(digests) == combinations


def _normalize_model_identity(contract: dict[str, Any], model_key: str) -> dict[str, Any]:
    normalized = deepcopy(contract)
    normalized["model"]["id"] = "<model-id>"
    normalized["model"]["revision"] = "<model-revision>"
    for field in normalized["fields"]:
        field["name"] = field["name"].replace(model_key, "<model-key>")
        metadata = field["metadata"]
        ownership_key = FIELD_SET_METADATA.decode()
        metadata[ownership_key] = metadata[ownership_key].replace(model_key, "<model-key>")
    return normalized


@pytest.mark.parametrize("variant", _CONTEXTS)
def test_cosmos3_contracts_differ_only_in_model_identity(variant: str) -> None:
    """Nano and Super retain the same complete contract apart from their identities."""
    contracts = []
    for model_key in ("cosmos3_nano", "cosmos3_super"):
        model, definition, ego, prompt, _ = _identity(variant, model_key)
        contract = normalized_caption_contract(
            model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
        )
        contracts.append(_normalize_model_identity(contract, model_key))
    assert contracts[0] == contracts[1]


def test_super_uses_pinned_bf16_registry_identity() -> None:
    """Super resolves the existing pinned registry entry without a recipe override."""
    model = resolve_model("cosmos3_super")
    assert model.key == "cosmos3_super"
    assert model.model_id == "nvidia/Cosmos3-Super"
    assert model.revision == "3965ceeee07a23751d4f5625c6bee0635d24ecd2"
    assert model.precision == "BF16"


def test_unknown_model_and_context_fail_independently() -> None:
    """Neither identity axis has fallback behavior."""
    with pytest.raises(ValueError, match="Unsupported caption context"):
        resolve_context_definition("future_context")
    with pytest.raises(KeyError, match="no model binding"):
        caption_inference_bindings("future_model")
    with pytest.raises(KeyError):
        resolve_model("future_model")


def test_context_capability_and_ego_source_invariants_are_exact() -> None:
    """Camera and Ego capability definitions cannot form invalid combinations."""
    video = resolve_context_definition("video_only")
    assert video.input_profile is CaptionInputProfile.CAMERA
    assert resolve_ego_identity(video, sensor_key=None, topic=None, frame=None) is None
    with pytest.raises(ValueError, match="forbids Ego"):
        resolve_ego_identity(video, sensor_key="ego", topic="/ego", frame="world")

    for variant in _CONTEXTS[1:]:
        definition = resolve_context_definition(variant)
        assert definition.input_profile is CaptionInputProfile.EGO_TRAJECTORY
        with pytest.raises(ValueError, match="requires non-empty"):
            resolve_ego_identity(
                definition,
                sensor_key=None,
                topic=None,
                frame=None,
                pose_convention=POSE_CONVENTION
                if variant == "ego_trajectory_absolute_poses_with_relative_motion"
                else None,
            )

    with pytest.raises(ValueError, match="configured together"):
        CaptionContextDefinition(
            variant="video_only",
            input_profile=CaptionInputProfile.EGO_TRAJECTORY,
            ego_builder=None,
            ego_serialization_contract=None,
            default_prompt_template=DEFAULT_PROMPT,
        )


def test_context_defaults_and_custom_prompt_sentinel_rules_are_exact() -> None:
    """Context owns defaults while caller strings retain literal braces and exact bytes."""
    video = resolve_context_definition("video_only")
    summary = resolve_context_definition("ego_trajectory_summary")
    absolute = resolve_context_definition("ego_trajectory_absolute_poses")
    assert resolve_prompt_template(video, mode="default", custom_template=None) == DEFAULT_PROMPT
    assert summary.default_prompt_template == absolute.default_prompt_template
    assert summary.default_prompt_template.count(EGO_PROMPT_SENTINEL) == 1
    assert summary.default_prompt_template == EGO_PROMPT_TEMPLATE
    assert (
        sha256(EGO_PROMPT_TEMPLATE.encode()).hexdigest()
        == "4a5b99b1e559a340e5ec42556a351da975dba7110836d9fbe0184a7fe2ead6b1"
    )
    assert (
        sha256(DEFAULT_PROMPT.encode()).hexdigest()
        == "f2dbb18c29633caf4770541d7eb244af7c0ccfa061fbca6247107cc4391cc33c"
    )

    custom_video = "literal {unrelated} braces\n"
    assert resolve_prompt_template(video, mode="custom", custom_template=custom_video) == custom_video
    custom_ego = f"before {{unrelated}} {EGO_PROMPT_SENTINEL} after"
    assert resolve_prompt_template(summary, mode="custom", custom_template=custom_ego) == custom_ego
    with pytest.raises(ValueError, match="exactly 0"):
        resolve_prompt_template(video, mode="custom", custom_template=EGO_PROMPT_SENTINEL)
    with pytest.raises(ValueError, match="exactly 1"):
        resolve_prompt_template(summary, mode="custom", custom_template="missing")
    with pytest.raises(ValueError, match="exactly 1"):
        resolve_prompt_template(summary, mode="custom", custom_template=EGO_PROMPT_SENTINEL * 2)


def test_relative_policy_and_source_declaration_are_contract_identity() -> None:
    """Derivation precision and source convention are identity without extending metadata."""
    model, definition, ego, prompt, digest = _identity("ego_trajectory_absolute_poses_with_relative_motion")
    assert ego is not None
    contract = normalized_caption_contract(
        model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )
    assert contract["ego_context"]["pose_convention"] == POSE_CONVENTION
    assert contract["ego_context"]["relative_motion_policy"] == {
        "displacement_decimal_places": 3,
        "heading_decimal_places": 1,
        "min_horizontal_forward_norm": 1e-8,
    }
    assert digest != caption_contract_digest(
        model,
        "front_wide",
        definition,
        replace(ego, pose_convention="different"),
        prompt,
        "default",
        camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS,
    )
    with pytest.raises(ValueError, match="requires pose_convention"):
        resolve_ego_identity(definition, sensor_key="ego", topic="/ego", frame="world")
    absolute = resolve_context_definition("ego_trajectory_absolute_poses")
    with pytest.raises(ValueError, match="forbids pose_convention"):
        resolve_ego_identity(absolute, sensor_key="ego", topic="/ego", frame="world", pose_convention=POSE_CONVENTION)
    absolute_ego = resolve_ego_identity(absolute, sensor_key="ego", topic="/ego", frame="world", clock="test_clock")
    combined_metadata = logical_result_fields(definition.variant, "default", model.key, ego=ego).field(1).type
    absolute_metadata = logical_result_fields(absolute.variant, "default", model.key, ego=absolute_ego).field(1).type
    assert combined_metadata == absolute_metadata
    assert prompt.count(EGO_PROMPT_SENTINEL) == 1
    assert result_field_names(definition.variant, "default", model.key) == (
        "caption_ego_trajectory_absolute_poses_with_relative_motion_default_qwen3_8_27b_fp8_v1",
        "caption_ego_trajectory_absolute_poses_with_relative_motion_default_qwen3_8_27b_fp8_v1_metadata",
    )
    assert sha256(prompt.encode()).hexdigest() == "6bf39b3853a2e2c6b971589fe027f9a268e502300aac1b39596569b6558e01d1"
    custom = "literal {other}: {ego_trajectory_context}"
    assert resolve_prompt_template(definition, mode="custom", custom_template=custom) == custom


def test_fixed_relative_motion_precision_changes_contract_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    """The contract reads fixed precision without exposing a runtime policy override."""
    model, definition, ego, prompt, digest = _identity("ego_trajectory_absolute_poses_with_relative_motion")
    monkeypatch.setattr(
        contracts,
        "RELATIVE_MOTION_POLICY",
        replace(contracts.RELATIVE_MOTION_POLICY, displacement_decimal_places=2),
    )
    contract = normalized_caption_contract(
        model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )
    assert contract["ego_context"]["relative_motion_policy"]["displacement_decimal_places"] == 2
    assert digest != caption_contract_digest(
        model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )


def test_field_formula_and_digest_tagged_registration_are_exact() -> None:
    """Logical schema precedes digest derivation and both physical fields claim that digest."""
    model, definition, ego, prompt, digest = _identity("ego_trajectory_summary")
    names = result_field_names(definition.variant, "driving_summary_v2", model.key)
    assert names == (
        "caption_ego_trajectory_summary_driving_summary_v2_qwen3_8_27b_fp8_v1",
        "caption_ego_trajectory_summary_driving_summary_v2_qwen3_8_27b_fp8_v1_metadata",
    )
    digest = caption_contract_digest(
        model,
        "front_wide",
        definition,
        ego,
        prompt,
        "driving_summary_v2",
        camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS,
    )
    logical = logical_result_fields(definition.variant, "driving_summary_v2", model.key, ego=ego)
    physical = result_fields(definition.variant, "driving_summary_v2", model.key, ego=ego, digest=digest)
    assert all(CONTRACT_DIGEST_METADATA not in (field.metadata or {}) for field in logical)
    assert all(field.metadata[CONTRACT_DIGEST_METADATA] == digest.encode() for field in physical)
    contract = normalized_caption_contract(
        model,
        "front_wide",
        definition,
        ego,
        prompt,
        "driving_summary_v2",
        camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS,
    )
    assert digest not in str(contract)
    assert contract["field_registration"] == {
        "metadata_key": "cosmos_curator.contract_digest",
        "ownership": "both_registered_top_level_fields_carry_digest_derived_from_this_contract",
    }
    with pytest.raises(ValueError, match="Invalid caption result key"):
        result_field_names("video_only", "not-valid", model.key)


def test_metadata_and_recovery_schema_bind_direct_identity() -> None:
    """Ego schemas append only their provenance and stage sensor source explicitly."""
    model, definition, ego, _prompt, digest = _identity("ego_trajectory_absolute_poses")
    assert ego is not None
    fields = result_fields(definition.variant, "default", model.key, ego=ego, digest=digest)
    metadata = fields.field(1).type
    assert [field.name for field in metadata][:14] == [
        "caption_schema_version",
        "result_key",
        "context_variant",
        "contract_digest",
        "episode_id",
        "materialization_digest",
        "camera_key",
        "media_sha256",
        "status",
        "model_key",
        "model_id",
        "model_revision",
        "model_precision",
        "prompt",
    ]
    assert [field.name for field in metadata][-9:] == [
        "representation_version",
        "frame",
        "cadence_period_ns",
        "max_delta_ns",
        "ego_sensor_key",
        "ego_sensor_type",
        "ego_media_sha256",
        "decoder_mapping_digest",
        "context_digest",
    ]
    staged = staged_result_schema(definition.variant, "default", model.key, ego=ego, digest=digest)
    assert staged.field("timestamp_source").nullable is False


def test_normalized_ego_contract_binds_sensor_alignment_and_representation() -> None:
    """Sensor source, timestamp roles, qualification, and serialization are identity."""
    model, summary, ego, prompt, summary_digest = _identity("ego_trajectory_summary")
    assert ego is not None
    contract = normalized_caption_contract(
        model, "front_wide", summary, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )
    context = contract["ego_context"]
    assert context["alignment_domain"] == "episode_timestamp_clock"
    assert context["clock"] == "test_clock"
    assert summary_digest != caption_contract_digest(
        model,
        "front_wide",
        summary,
        replace(ego, clock="different_clock"),
        prompt,
        "default",
        camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS,
    )
    assert context["timestamp_roles"] == {
        "sensor_timestamp_ns": "mapped_sensor_timestamp_ns_used_for_span_nearest_and_summary",
        "align_timestamp_ns": "requested_episode_reference_grid",
        "log_time_ns": "recorder_timestamp_not_used_for_pose_selection",
    }
    assert context["pose_validity"] == "all_decoded_rows_must_be_true"
    assert context["prompt_rendering"] == {
        "sentinel": EGO_PROMPT_SENTINEL,
        "replacement": "literal_replace_once",
        "unrelated_braces": "preserved",
    }
    assert context["qualification"] == {
        "cadence_period_ns": EGO_CONTEXT_CADENCE_PERIOD_NS,
        "max_delta_ns": EGO_CONTEXT_MAX_NEAREST_POSE_DELTA_NS,
        "max_delta_boundary": "inclusive",
        "grid": "episode_start_plus_integer_cadence_half_open",
        "alignment": "nearest_without_interpolation_complete_split_artifact",
    }
    assert contract["failure_policy"] == {
        "item_media": "terminal_error",
        "multimodal_preparation": "fail_phase",
        "inference": "fail_phase",
        "shared_runtime_or_storage": "fail_phase",
        "ego_decode": "terminal_error",
        "ego_complete_artifact_pose_validity": "terminal_error",
        "ego_alignment": "terminal_error",
    }
    assert context["serialization"] == SUMMARY_SERIALIZATION
    absolute, absolute_ego, absolute_prompt = _resolved_context("ego_trajectory_absolute_poses")
    absolute_contract = normalized_caption_contract(
        model,
        "front_wide",
        absolute,
        absolute_ego,
        absolute_prompt,
        "default",
        camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS,
    )
    assert absolute_contract["ego_context"]["serialization"] == ABSOLUTE_POSES_SERIALIZATION
    assert summary_digest != caption_contract_digest(
        model,
        "front_wide",
        absolute,
        absolute_ego,
        absolute_prompt,
        "default",
        camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS,
    )


def test_model_owned_runtime_is_composed_once_and_clip_contract_is_unchanged() -> None:
    """All recipe models own the ceiling; contexts and clip-caption do not."""
    for model_key in _MODELS:
        runtime = caption_inference_bindings(model_key)
        assert runtime.engine_kwargs["max_model_len"] == 32_768
        model, definition, ego, prompt, _ = _identity("video_only", model_key)
        contract = normalized_caption_contract(
            model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
        )
        assert contract["model_runtime"]["engine_kwargs"]["max_model_len"] == 32_768
    for definition in CONTEXT_DEFINITIONS.values():
        assert not hasattr(definition, "max_model_len")

    clip = normalized_clip_caption_contract(resolve_model_spec("qwen3_8_27b_fp8"))
    assert "model_runtime" not in clip
    assert "cosmos_curator.contract_digest" not in str(clip["fields"])


def test_shared_sampling_matches_runtime_and_both_contracts() -> None:
    """The shared request and both result contracts use one sampling contract."""
    model, definition, ego, prompt, _ = _identity("video_only", "qwen3_8_27b_fp8")
    runtime = caption_inference_bindings(model.key)
    request = caption_llm_preprocess(
        {"video_data_url": "data:video/mp4;base64,AAAA", "download_error_type": None},
        prompt_template=prompt,
        request_mm_processor_kwargs=runtime.request_mm_processor_kwargs,
        sampling_params=resolved_sampling_params(runtime),
    )
    clip_contract = normalized_clip_caption_contract(resolve_model_spec(model.key))
    episode_contract = normalized_caption_contract(
        model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )

    assert clip_contract["sampling"] == episode_contract["sampling"] == request["sampling_params"]


@pytest.mark.parametrize("model_key", ["cosmos3_nano", "cosmos3_super"])
def test_cosmos3_contract_binds_native_runtime_and_closed_thinking(model_key: str) -> None:
    """Cosmos3 identity records its native vLLM launch and assistant prefill."""
    model, definition, ego, prompt, _ = _identity("video_only", model_key)
    runtime = caption_inference_bindings(model.key)
    request = caption_llm_preprocess(
        {"video_data_url": "data:video/mp4;base64,AAAA", "download_error_type": None},
        assistant_prefill=runtime.assistant_prefill,
        prompt_template=prompt,
        request_mm_processor_kwargs=runtime.request_mm_processor_kwargs,
        sampling_params=resolved_sampling_params(runtime),
    )
    contract = normalized_caption_contract(
        model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )

    assert request["messages"][-1] == {"role": "assistant", "content": "<think></think>"}
    assert "mm_processor_kwargs" not in request
    assert contract["message"][-1] == {"role": "assistant", "content": "<think></think>"}
    assert contract["chat_template"] == {"source": "model", "kwargs": {}}
    assert runtime.sampling_params is not None
    assert contract["sampling"] == request["sampling_params"] == dict(runtime.sampling_params)
    assert contract["terminal_states"]["truncated"]["generated_token_count_if_present"] == {
        "greater_than_or_equal": resolved_max_output_tokens(runtime)
    }
    assert contract["model_runtime"] == {
        "prepare_model_config_kwargs": {
            "hf_overrides": {"architectures": ["Cosmos3ForConditionalGeneration"]},
        },
        "engine_kwargs": {
            "hf_overrides": {"architectures": ["Cosmos3ForConditionalGeneration"]},
            "mm_encoder_tp_mode": "data",
            "allowed_local_media_path": "/",
            "limit_mm_per_prompt": {"images": 0, "video": 1},
            "max_model_len": 32_768,
        },
    }
    assert contract["video"]["fps"] == 4
    assert contract["video"]["request_mm_processor_kwargs"] == {}
    assert contract["video"]["do_sample_frames"] is None


def test_contract_is_deterministic_and_sensitive_to_every_public_axis() -> None:
    """Changes in direct result identity produce a new normalized digest."""
    model, definition, ego, prompt, digest = _identity()
    assert digest == caption_contract_digest(
        model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )
    assert digest != caption_contract_digest(
        model, "front_left", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )
    assert digest != caption_contract_digest(
        model, "front_wide", definition, ego, "custom", "custom", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )
    assert digest != caption_contract_digest(
        model, "front_wide", definition, ego, prompt, "default_front", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )
    other_model = resolve_model("qwen3_8_27b")
    assert digest != caption_contract_digest(
        other_model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )
    assert "prompt_mode" not in normalized_caption_contract(
        model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )


@pytest.mark.parametrize("model_key", ["cosmos3_nano", "cosmos3_super"])
def test_contract_runtime_mappings_are_fresh_copies(model_key: str) -> None:
    """A caller cannot mutate static Cosmos3 bindings through a returned contract."""
    model, definition, ego, prompt, _ = _identity("video_only", model_key)
    contract = normalized_caption_contract(
        model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS
    )
    original = deepcopy(contract)
    contract["model_runtime"]["prepare_model_config_kwargs"]["hf_overrides"]["architectures"].append("Mutated")
    contract["model_runtime"]["engine_kwargs"]["limit_mm_per_prompt"]["video"] = 99
    contract["sampling"]["temperature"] = 99
    contract["chat_template"]["kwargs"]["mutated"] = True
    contract["video"]["request_mm_processor_kwargs"]["mutated"] = True
    for fresh_key in ("cosmos3_nano", "cosmos3_super"):
        fresh_model = resolve_model(fresh_key)
        fresh = normalized_caption_contract(
            fresh_model,
            "front_wide",
            definition,
            ego,
            prompt,
            "default",
            camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS,
        )
        assert _normalize_model_identity(fresh, fresh_key) == _normalize_model_identity(original, model_key)


def test_terminal_row_repeats_identity_and_sensor_binding() -> None:
    """Recovery validates contract metadata and the staged sensor-source evidence."""
    model, definition, ego, prompt, digest = _identity("ego_trajectory_summary")
    assert ego is not None
    source = {
        "fragment_id": 4,
        "row_offset": 2,
        "episode_id": "episode",
        "materialization_digest": "materialization",
        "timestamp_source": "sensor",
        "camera_key": "front_wide",
        "media_location": "/front-wide.mp4",
        "media_size_bytes": 123,
        "media_sha256": "a" * 64,
        "ego_sensor_key": "ego",
        "ego_sensor_type": "egotrajectory",
        "ego_media_location": "/ego.mcap",
        "ego_media_size_bytes": 456,
        "ego_media_sha256": "b" * 64,
        "context_digest": "c" * 64,
    }
    row = build_terminal_result_row(
        source,
        model=model,
        definition=definition,
        ego=ego,
        prompt_template=prompt,
        result_key="default",
        digest=digest,
        caption="caption",
        status="success",
        prompt_token_count=10,
        generated_token_count=20,
        error_type=None,
        error_message=None,
    )
    schema = staged_result_schema(definition.variant, "default", model.key, ego=ego, digest=digest)
    assert pa.Table.from_pylist([row], schema=schema).num_rows == 1
    validate_terminal_row(
        row,
        model=model,
        camera_key="front_wide",
        definition=definition,
        ego=ego,
        prompt_template=prompt,
        result_key="default",
        digest=digest,
    )
    _, metadata_name = result_field_names(definition.variant, "default", model.key)
    assert row[metadata_name]["prompt"] == prompt
    assert row[metadata_name]["model_precision"] == model.precision
    row["ego_media_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="ego_media_sha256"):
        validate_terminal_row(
            row,
            model=model,
            camera_key="front_wide",
            definition=definition,
            ego=ego,
            prompt_template=prompt,
            result_key="default",
            digest=digest,
        )
    converted = build_terminal_result_row(
        source | {"timestamp_source": "container_pts"},
        model=model,
        definition=definition,
        ego=ego,
        prompt_template=prompt,
        result_key="default",
        digest=digest,
        caption="caption",
        status="success",
        prompt_token_count=10,
        generated_token_count=20,
        error_type=None,
        error_message=None,
    )
    assert converted["timestamp_source"] == "container_pts"


def test_ego_terminal_error_allows_null_context_digest_and_validates_non_null_digest() -> None:
    """Current Ego item errors omit context identity; any carried digest still fails closed."""
    model, definition, ego, prompt, digest = _identity("ego_trajectory_summary")
    assert ego is not None
    source = {
        "fragment_id": 4,
        "row_offset": 2,
        "episode_id": "episode",
        "materialization_digest": "materialization",
        "timestamp_source": "sensor",
        "camera_key": "front_wide",
        "media_location": "/front-wide.mp4",
        "media_size_bytes": 123,
        "media_sha256": "a" * 64,
        "ego_sensor_key": "ego",
        "ego_sensor_type": "egotrajectory",
        "ego_media_location": "/ego.mcap",
        "ego_media_size_bytes": 456,
        "ego_media_sha256": "b" * 64,
        "context_digest": None,
    }
    row = build_terminal_result_row(
        source,
        model=model,
        definition=definition,
        ego=ego,
        prompt_template=prompt,
        result_key="default",
        digest=digest,
        caption=None,
        status="error",
        prompt_token_count=None,
        generated_token_count=None,
        error_type="ValueError",
        error_message="Ego context construction failed",
    )
    validate_terminal_row(
        row,
        model=model,
        camera_key="front_wide",
        definition=definition,
        ego=ego,
        prompt_template=prompt,
        result_key="default",
        digest=digest,
    )
    _, metadata_name = result_field_names(definition.variant, "default", model.key)
    assert row[metadata_name]["context_digest"] is None

    row[metadata_name]["context_digest"] = "invalid"
    with pytest.raises(ValueError, match="context_digest"):
        validate_terminal_row(
            row,
            model=model,
            camera_key="front_wide",
            definition=definition,
            ego=ego,
            prompt_template=prompt,
            result_key="default",
            digest=digest,
        )


def test_clock_mapping_evidence_changes_caption_identity() -> None:
    """The same media and prompt cannot reuse results under different measured clock relationships."""
    model, definition, ego, prompt, baseline = _identity("ego_trajectory_summary")
    clocks = {
        "camera_mapping": None,
        "ego_mapping": "to_episode",
        "mappings": {
            "to_episode": {
                "kind": "paired_values",
                "source_clock": "gps_reference",
                "target_clock": "ptp_shared",
                "source_timestamps_ns": [0, 10],
                "target_timestamps_ns": [100, 110],
            }
        },
    }
    mapped = caption_contract_digest(
        model,
        "front_wide",
        definition,
        ego,
        prompt,
        "default",
        clock_config=clocks,
        camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS,
    )
    clocks["mappings"]["to_episode"]["target_timestamps_ns"] = [101, 111]
    changed = caption_contract_digest(
        model,
        "front_wide",
        definition,
        ego,
        prompt,
        "default",
        clock_config=clocks,
        camera_max_delta_ns=_DEFAULT_CAMERA_MAX_DELTA_NS,
    )
    assert len({baseline, mapped, changed}) == 3
