# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical CoC result schema, strict acceptance and versioned effective identity."""

import copy
import json
from dataclasses import asdict
from importlib import metadata
from typing import Any

import coc_labeling  # type: ignore[import-untyped]
import pyarrow as pa
from coc_labeling import api
from pydantic import ValidationError

from cosmos_curator.next.recipes.multimodal_split.identities import MEDIA_CONTRACT_VERSION
from cosmos_curator.next.recipes.multimodal_split.records import RECORD_SCHEMA_VERSION
from cosmos_curator.next.recipes.result_keys import is_valid_result_key

from .labeling import ANNOTATION_FIELDS, LabelingMode, accept_structured, labeling_identity, response_schema

OWNER = "multimodal-alpamayo-coc"
SUPPORTED_RECORD_SCHEMA = RECORD_SCHEMA_VERSION
SUPPORTED_MEDIA_CONTRACT = MEDIA_CONTRACT_VERSION
MOTION_HZ = 10
TICK_NS = 1_000_000_000 // MOTION_HZ
MIN_FORWARD_PROJECTION = 1e-6
COMPONENT_VERSION = "2.0.0"
COMPONENT_SOURCE_SHA256 = "4d03210aa1bbb575f4f710bd6cc0a9891e4e196c423dce3ddd77cf7ee0313124"
VLLM_VERSION = "0.34.0"
MARKER_BYPASS = "coc_episode_marker"
EVENT_ID_VERSION = 1
EVENT_VIDEO: dict[str, Any] = {
    "codec": "libopenh264",
    "format": "mp4",
    "pixel_format": "yuv420p",
    "bit_rate": 8_000_000,
    "frames": api.DEFAULT_EVENT_TIMING.num_frames,
    "fps": int(api.DEFAULT_EVENT_TIMING.sampled_fps),
}

UNIT_SCHEMA = pa.schema(
    [
        pa.field("fragment_id", pa.int64(), nullable=False),
        pa.field("row_offset", pa.int64(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("unit", pa.string(), nullable=False),
        pa.field("event_index", pa.int32(), nullable=False),
        pa.field("payload_json", pa.large_string(), nullable=False),
        pa.field("video_data_url", pa.large_string()),
        pa.field("generated_text", pa.large_string()),
        pa.field("inference_error", pa.large_string()),
        pa.field("prompt_token_count", pa.int64()),
        pa.field("prepared_token_count", pa.int64()),
        pa.field("generated_token_count", pa.int64()),
        pa.field("__inference_error__", pa.string(), nullable=False),
    ]
)
EVENT_TYPE = pa.struct(
    [
        pa.field("event_id", pa.string(), nullable=False),
        pa.field("action", pa.string(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("start_tick", pa.int32(), nullable=False),
        pa.field("end_tick", pa.int32(), nullable=False),
        pa.field("anchor_timestamp_ns", pa.int64(), nullable=False),
        pa.field("explanation", pa.large_string()),
        pa.field("generated_text", pa.large_string()),
        pa.field("error_message", pa.large_string()),
        pa.field("generated_token_count", pa.int32()),
        pa.field("prompt_token_count", pa.int32()),
        pa.field("invalid_reason", pa.string()),
        pa.field("error_type", pa.string()),
    ]
)
ANNOTATION_TYPE = pa.struct([pa.field(name, pa.large_string()) for name in ANNOTATION_FIELDS])


def event_type(mode: LabelingMode) -> pa.StructType:
    """Keep upstream explanation and custom annotation in separate schemas."""
    if mode == "upstream":
        return EVENT_TYPE
    return pa.struct(
        [pa.field("annotation", ANNOTATION_TYPE) if field.name == "explanation" else field for field in EVENT_TYPE]
    )


META_TYPE = pa.struct(
    [
        pa.field("schema_version", pa.int32(), nullable=False),
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("model_revision", pa.string(), nullable=False),
        pa.field("contract_digest", pa.string(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("excluded_motion_count", pa.int32()),
        pa.field("excluded_camera_count", pa.int32()),
        pa.field("error_type", pa.string()),
        pa.field("error_message", pa.large_string()),
    ]
)


def field_names(config: dict[str, Any]) -> tuple[str, str]:
    """Derive the versioned output namespace."""
    key = config["result_key"]
    if not is_valid_result_key(key):
        msg = "invalid effective result key"
        raise ValueError(msg)
    events = f"alpamayo_coc_{config['labeling_mode']}_{key}_{config['model']['key']}_v1"
    return events, events + "_metadata"


def sampling_params_for(mode: LabelingMode, *, max_tokens: int) -> dict[str, Any]:
    """Return generation settings actually sent to shared inference."""
    return {
        "temperature": 0.0,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "max_tokens": max_tokens,
        "top_k": -1,
        "presence_penalty": 0.0,
        "min_p": 0.0,
        "structured_outputs": {"json": response_schema(mode)},
    }


def verify_component(expected: dict[str, Any]) -> None:
    """Fail an attempt when an importing worker differs from the driver-bound package."""
    required = ("version", "source_sha256")
    missing = [key for key in required if key not in expected]
    if missing:
        msg = f"bound CoC component identity is missing required fields: {', '.join(missing)}"
        raise RuntimeError(msg)
    actual = installed_component_identity()
    if any(actual[key] != expected[key] for key in required):
        msg = "worker CoC component identity differs from the bound installed artifact"
        raise RuntimeError(msg)


def installed_component_identity() -> dict[str, Any]:
    """Require the qualified build before binding its version and source digest."""
    distribution = metadata.distribution("coc-autolabeling")
    digest = getattr(coc_labeling, "component_source_sha256", None)
    if (
        distribution.version != getattr(coc_labeling, "__version__", None)
        or distribution.version != COMPONENT_VERSION
        or digest != COMPONENT_SOURCE_SHA256
    ):
        msg = (
            f"CoC requires distribution/module version {COMPONENT_VERSION} and source SHA-256 {COMPONENT_SOURCE_SHA256}"
        )
        raise RuntimeError(msg)
    return {
        "version": distribution.version,
        "source_sha256": digest,
    }


def verify_vllm_runtime() -> None:
    """Reject a missing or unsupported engine installation before constructing inference."""
    try:
        installed = metadata.version("vllm")
    except metadata.PackageNotFoundError as exc:
        msg = f"CoC inference requires vLLM {VLLM_VERSION}; use the default environment"
        raise RuntimeError(msg) from exc
    if installed != VLLM_VERSION:
        msg = f"CoC requires vLLM {VLLM_VERSION}, found {installed}"
        raise RuntimeError(msg)


def result_contract(config: dict[str, Any]) -> dict[str, Any]:
    """Bind every result-defining adapter, media and effective model setting."""
    component = installed_component_identity()
    labeling = labeling_identity(config["labeling_mode"], prompt=config["labeling_prompt"])
    profile = config["model_profile"]
    unknown = set(config["inputs"]["selection"]["selected_actions"] or ()) - set(api.EGO_META_ACTIONS)
    if unknown:
        msg = f"unknown CoC actions: {sorted(unknown)}"
        raise ValueError(msg)
    return {
        "kind": OWNER,
        "labeling": labeling,
        "component": {
            **component,
            "prompt_identity": list(api.prompt_identity()),
        },
        "source": {
            "record_schema_version": SUPPORTED_RECORD_SCHEMA,
            "media_contract_version": SUPPORTED_MEDIA_CONTRACT,
            "clock_policy": config["inputs"]["clock_policy"],
            "clock_mappings": config["inputs"]["clock_mappings"],
            "camera_clock_mapping": config["inputs"]["camera_clock_mapping"],
            "camera_key": config["inputs"]["camera_key"],
            "ego_sensor_key": config["inputs"]["ego_sensor_key"],
        },
        "motion": {
            **config["inputs"]["ego_config"],
            "cadence_ns": TICK_NS,
            "pose_delta_ns": config["inputs"]["max_pose_delta_ns"],
            "selection_clock": "mapped_sensor_timestamps_ns",
            "velocity_clock": "mapped_sensor_timestamps_ns",
            "velocity": "numpy.gradient selected xy relative mapped measurement seconds",
            "nearest_tie": "earlier",
            "min_horizontal_forward_norm": MIN_FORWARD_PROJECTION,
            "point": "producer_reported_no_correction",
            "require_all_decoded_poses_valid": True,
        },
        "selection": config["inputs"]["selection"],
        "timing": asdict(api.DEFAULT_EVENT_TIMING),
        "media": {
            "frame_delta_ns": config["inputs"]["max_frame_delta_ns"],
            "grid": "indexed_source_measurement_times_v1",
            "nearest_tie": "earlier",
            **EVENT_VIDEO,
            "pts": "one_frame_per_sample",
        },
        "model": {
            **copy.deepcopy(profile),
            "id": config["model"]["id"],
            "revision": config["model"]["revision"],
            "precision": config["model"]["precision"],
            "tokenizer_revision": config["model"]["revision"],
            "processor_revision": config["model"]["revision"],
            "engine_kwargs": {
                **copy.deepcopy(profile["engine_kwargs"]),
                "max_model_len": profile["max_model_len"],
            },
            "sampling_params": sampling_params_for(config["labeling_mode"], max_tokens=profile["max_tokens"]),
            # The exact runtime version is checked before inference and bound to result identity.
            "vllm_version": VLLM_VERSION,
            "effective_greedy_top_k": 0,
        },
        "budget": "effective_processor_apply_chat_template_tokenize_capped_frames_before_encoding_v1",
        "acceptance": {
            "policy": labeling["acceptance"],
            "invalid_precedence": ["token_limit", "blank", "unparseable", "schema"],
            "max_tokens": profile["max_tokens"],
        },
        "event_identity_version": EVENT_ID_VERSION,
    }


def accept_response(text: str, count: int | None, mode: LabelingMode, *, max_tokens: int) -> tuple[Any, str | None]:
    """Return the accepted explanation or the precedence-ordered invalid reason."""
    if mode == "custom":
        return accept_structured(text, count, max_tokens=max_tokens)
    reason = None
    effect = None
    if not text.strip():
        reason = "blank"
    else:
        try:
            parsed = json.loads(text, parse_constant=_reject_json_constant)
        except (ValueError, TypeError, RecursionError):
            reason = "unparseable"
        else:
            try:
                effect = api.OutputSchema.model_validate(parsed).ego_behavior_schema.effect_on_ego_behavior
            except ValidationError:
                reason = "schema"
            else:
                if not effect.strip():
                    reason = "blank"
    if reason and count is not None and count >= max_tokens:
        reason = "token_limit"
    return (effect, None) if reason is None else (None, reason)


def _reject_json_constant(value: str) -> None:
    msg = f"non-JSON constant: {value}"
    raise ValueError(msg)


def episode_outcome(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Roll up the complete retained event set."""
    successes = sum(event["status"] == "success" for event in events)
    error = bool(events) and not successes
    return {
        "status": "no_eligible_events"
        if not events
        else "success"
        if successes == len(events)
        else "partial"
        if successes
        else "error",
        "error_type": "AllEventsFailed" if error else None,
        "error_message": "No retained event produced an accepted annotation" if error else None,
    }


def terminal_metadata(
    digest: str, *, model: dict[str, Any], motion: int | None, camera: int | None, **outcome: object
) -> dict[str, Any]:
    """Construct one metadata record for a terminal episode."""
    return {
        "schema_version": 1,
        "model_id": model["id"],
        "model_revision": model["revision"],
        "contract_digest": digest,
        "excluded_motion_count": motion,
        "excluded_camera_count": camera,
        **outcome,
    }


def validate_batch(  # noqa: C901, PLR0912, PLR0913 -- independent persisted schema and outcome invariants
    batch: pa.RecordBatch,
    *,
    events_field: str,
    meta_field: str,
    contract_digest: str,
    model: dict[str, Any],
    selection: dict[str, Any],
    component: dict[str, Any],
    labeling_mode: LabelingMode,
) -> None:
    """Validate terminal persisted outcomes independently of input/media access."""
    verify_component(component)
    for row in batch.to_pylist():
        events, meta = row[events_field], row[meta_field]
        if meta is None:
            msg = "pending metadata cannot be checkpointed"
            raise ValueError(msg)
        expected = (1, model["id"], model["revision"], contract_digest)
        if tuple(meta[k] for k in ("schema_version", "model_id", "model_revision", "contract_digest")) != expected:
            msg = "persisted schema/model/contract identity differs"
            raise ValueError(msg)
        if meta["status"] == "error":
            if (
                not meta["error_type"]
                or not meta["error_type"].strip()
                or not meta["error_message"]
                or not meta["error_message"].strip()
            ):
                msg = "error episodes require typed diagnostics"
                raise ValueError(msg)
        elif meta["error_type"] is not None or meta["error_message"] is not None:
            msg = "non-error episodes cannot contain error fields"
            raise ValueError(msg)
        if events is None:
            if meta["error_type"] == "AllEventsFailed":
                msg = "AllEventsFailed requires a retained event list"
                raise ValueError(msg)
            if meta["status"] != "error" or any(
                meta[k] is not None for k in ("excluded_motion_count", "excluded_camera_count")
            ):
                msg = "preparation failures require null event accounting"
                raise ValueError(msg)
            continue
        if any(meta[k] is None or meta[k] < 0 for k in ("excluded_motion_count", "excluded_camera_count")):
            msg = "complete accounting requires nonnegative exclusion counts"
            raise ValueError(msg)
        if any(meta[k] != v for k, v in episode_outcome(events).items()):
            msg = "episode status disagrees with event outcomes"
            raise ValueError(msg)
        ids = [event["event_id"] for event in events]
        if any(not event_id or not event_id.strip() for event_id in ids) or len(ids) != len(set(ids)):
            msg = "event IDs must be unique and nonempty"
            raise ValueError(msg)
        order = [(event["start_tick"], event["end_tick"], event["action"]) for event in events]
        if order != sorted(order):
            msg = "events are not in plan order"
            raise ValueError(msg)
        for event in events:
            _validate_event(event, selection, labeling_mode, max_tokens=model["max_tokens"])


def _validate_event(event: dict[str, Any], selection: dict[str, Any], mode: LabelingMode, *, max_tokens: int) -> None:
    accepted_field = "annotation" if mode == "custom" else "explanation"
    start, end = event["start_tick"], event["end_tick"]
    maximum = selection.get("max_start_tick")
    actions = selection["selected_actions"]
    if (
        start < max(selection["min_start_tick"], api.DEFAULT_EVENT_TIMING.history_ticks)
        or end <= start
        or end - start < selection["min_duration_ticks"]
        or (maximum is not None and start > maximum)
        or event["action"] not in api.EGO_META_ACTIONS
        or (actions is not None and event["action"] not in actions)
    ):
        msg = "event violates configured selection or motion bounds"
        raise ValueError(msg)
    count = event["generated_token_count"]
    prompt_count = event["prompt_token_count"]
    if prompt_count is not None and not 0 <= prompt_count < 2**31:
        msg = "prompt token count must be nonnegative int32"
        raise ValueError(msg)
    if count is not None and not 0 <= count < 2**31:
        msg = "generated token count must be nonnegative int32"
        raise ValueError(msg)
    status, text = event["status"], event["generated_text"]
    if status == "error":
        if (
            text is not None
            or event[accepted_field] is not None
            or event["invalid_reason"] is not None
            or count is not None
            or prompt_count is not None
            or not event["error_type"]
            or not event["error_type"].strip()
            or not event["error_message"]
            or not event["error_message"].strip()
        ):
            msg = "inconsistent event error fields"
            raise ValueError(msg)
        return
    if status not in {"success", "invalid"} or not isinstance(text, str):
        msg = "unknown event status or missing original response"
        raise ValueError(msg)
    explanation, reason = accept_response(text, count, mode, max_tokens=max_tokens)
    if (event[accepted_field], event["invalid_reason"]) != (explanation, reason):
        msg = "persisted response acceptance differs"
        raise ValueError(msg)
    if (
        (status == "success") != (reason is None)
        or event["error_type"] is not None
        or event["error_message"] is not None
    ):
        msg = "inconsistent generated outcome fields"
        raise ValueError(msg)
