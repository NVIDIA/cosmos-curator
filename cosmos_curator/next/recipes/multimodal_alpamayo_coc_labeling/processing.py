# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-rooted event preparation, shared inference and selection-wide episode regroup."""

import base64
import copy
import json
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
from loguru import logger

from cosmos_curator.core.utils.pixi_runtime_envs import ray_data_gpu_runtime_env
from cosmos_curator.models.registry import RegisteredModel, validate_model_directory
from cosmos_curator.next.core.ray_autoscaling import configure_model_actor_autoscaling
from cosmos_curator.next.enrichment.execution import ProcessingScope
from cosmos_curator.next.inference.vllm import VllmProcessorConfig, VllmStageMemory, build_vllm_transform, replica_range
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.next.utils.media_reader import MediaObjectError, MediaSizeLimitError
from cosmos_curator.sensors.exceptions import AlignmentError

from . import preparation as cp
from .contracts import (
    EVENT_ID_VERSION,
    EVENT_VIDEO,
    MARKER_BYPASS,
    TICK_NS,
    UNIT_SCHEMA,
    accept_response,
    episode_outcome,
    field_names,
    sampling_params_for,
    terminal_metadata,
    verify_component,
    verify_vllm_runtime,
)
from .labeling import LabelingMode, event_messages
from .model_profiles import load_processor

if TYPE_CHECKING:
    import ray.data
    from coc_labeling.api import CocEventRequest  # type: ignore[import-untyped]

type TokenCounter = Callable[[list[dict[str, Any]], list[np.ndarray[Any, Any]]], int]


def _units_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=UNIT_SCHEMA)


def _cast_units(batch: pa.Table) -> pa.Table:
    return batch.select(UNIT_SCHEMA.names).cast(UNIT_SCHEMA)


def _terminal_inference_units(batch: pa.Table) -> pa.Table:
    """Normalize recognized preseeded errors and discard all transient media before shuffle."""
    rows = batch.to_pylist()
    for row in rows:
        error = row.get("__inference_error__")
        if row.get("unit") == "episode" and error == MARKER_BYPASS:
            row["__inference_error__"] = ""
            continue
        if error:
            # Only recipe-owned bypasses are terminal. Engine/system failures must abort.
            if not str(error).startswith("over_budget:"):
                raise RuntimeError(str(error))
            row["inference_error"] = str(error)
            row["generated_text"] = None
            row["generated_token_count"] = None
        if row.get("unit") == "event":
            _drop_request_payload(row)
    return _units_table(rows).drop_columns(["video_data_url"])


def _drop_request_payload(row: dict[str, Any]) -> None:
    """Remove messages and media while retaining canonical event identity and geometry."""
    row["video_data_url"] = None
    row.pop("messages", None)
    payload = json.loads(row["payload_json"])
    payload.pop("messages", None)
    row["payload_json"] = json.dumps(payload)


def event_id(row: dict[str, Any], event: "CocEventRequest", inputs: dict[str, Any]) -> str:
    """Stable event identity independent of inference and output namespace."""
    ego = next(
        s
        for s in row["sensor_media"]
        if s["sensor_key"] == inputs["ego_sensor_key"] and s["sensor_type"] == "egotrajectory"
    )
    return canonical_digest(
        {
            "episode_id": row["episode_id"],
            "ego_media_sha256": ego["media_sha256"],
            "tick_origin_ns": row["start_ns"],
            "tick_period_ns": TICK_NS,
            "action": event.action,
            "start_tick": event.start_tick,
            "end_tick": event.end_tick,
            "kind": "multimodal-alpamayo-coc-event",
            "event_id_version": EVENT_ID_VERSION,
        }
    )


def _unit(
    base: dict[str, Any], *, kind: str, index: int, payload: dict[str, Any], video: bytes | None = None
) -> dict[str, Any]:
    return {
        **base,
        "unit": kind,
        "event_index": index,
        "payload_json": json.dumps(payload),
        "video_data_url": None if video is None else "data:video/mp4;base64," + base64.b64encode(video).decode("ascii"),
        "generated_text": None,
        "inference_error": None,
        "prompt_token_count": None,
        "prepared_token_count": None,
        "generated_token_count": None,
        "__inference_error__": "",
    }


def prepare_episode(  # noqa: C901, PLR0912, PLR0915 -- complete episode preparation has one failure boundary
    row: dict[str, Any], *, config: dict[str, Any], contract: dict[str, Any], count_tokens: TokenCounter
) -> list[dict[str, Any]]:
    """Complete all episode preparation before exposing any requests or the authoritative marker."""
    inputs = config["inputs"]
    base = {key: row[key] for key in ("fragment_id", "row_offset", "episode_id")}
    digest = canonical_digest(contract)
    verify_component(contract["component"])
    cp.validate_row(row, inputs)
    try:
        motion = cp.prepare_motion(row, inputs)
        plan = cp.plan_events(motion, inputs)
        if [plan.prompt_version, plan.prompt_sha256] != contract["component"]["prompt_identity"]:
            msg = "installed plan prompt identity differs from the bound contract"
            raise RuntimeError(msg)
        errors = cp.check_plan(plan, motion["num_ticks"], inputs)["errors"]
        if errors:
            msg = f"component plan contract violation: {errors}"
            raise RuntimeError(msg)
        retained = []
        camera_exclusions = 0
        camera_index, camera_payload = None, None
        if plan.events:
            camera_index, camera_payload = cp.read_camera_media(row, inputs)
        for event in plan.events:
            try:
                mapping = cp.frame_positions(row, event.frame_ticks, inputs, camera_index=camera_index)
            except cp.CameraCoverageError:
                camera_exclusions += 1
            else:
                retained.append((event, mapping))
        if len(retained) > config["execution"]["max_events_per_episode"]:
            msg = "episode exceeds execution.max_events_per_episode"
            raise cp.PreparationLimitError(msg)  # noqa: TRY301 -- propagate tunable guards from preparation
        units = []
        if retained:
            positions = np.unique(np.concatenate([mapping["positions"] for _, mapping in retained]))
            profile = config["model_profile"]
            frames = cp.decode_positions(
                row,
                positions,
                inputs,
                frame_policy=profile["video_frame_policy"],
                camera_index=camera_index,
                payload=camera_payload,
            )
            for number, (event, mapping) in enumerate(retained):
                payload = {
                    "event_id": event_id(row, event, inputs),
                    "action": event.action,
                    "start_tick": event.start_tick,
                    "end_tick": event.end_tick,
                    "anchor_timestamp_ns": row["start_ns"] + event.start_tick * TICK_NS,
                    "messages": event_messages(
                        config["labeling_mode"], event, motion, prompt=config["labeling_prompt"]
                    ),
                }
                event_frames = [frames[int(position)] for position in mapping["positions"]]
                token_count = count_tokens(
                    chat_messages(payload["messages"], {"type": "video"}, profile.get("assistant_prefill")),
                    event_frames,
                )
                diagnostic = ""
                video = None
                if token_count + profile["max_tokens"] > profile["max_model_len"]:
                    diagnostic = (
                        f"over_budget: prompt={token_count}, output={profile['max_tokens']}, "
                        f"context={profile['max_model_len']}"
                    )
                    payload.pop("messages")
                else:
                    video = cp.encode_event_video(event_frames, EVENT_VIDEO["fps"])
                    if len(video) > config["execution"]["max_event_video_bytes"]:
                        msg = "event exceeds execution.max_event_video_bytes"
                        raise cp.PreparationLimitError(msg)  # noqa: TRY301 -- recoverable operator limit
                unit = _unit(base, kind="event", index=number, payload=payload, video=video)
                unit.update(prepared_token_count=token_count, __inference_error__=diagnostic)
                units.append(unit)
        marker: dict[str, Any] = {
            "expected": [json.loads(unit["payload_json"])["event_id"] for unit in units],
            "events": [
                {k: v for k, v in json.loads(unit["payload_json"]).items() if k != "messages"} for unit in units
            ],
            "metadata": terminal_metadata(
                digest,
                model=contract["model"],
                motion=len(plan.excluded_candidates),
                camera=camera_exclusions,
                status="no_eligible_events",
                error_type=None,
                error_message=None,
            ),
        }
    except (MediaSizeLimitError, cp.PreparationLimitError):
        raise
    except (MediaObjectError, cp.EpisodePreparationError, AlignmentError) as exc:
        # Transport, credentials, storage and engine failures are deliberately absent.
        marker = {
            "expected": None,
            "metadata": terminal_metadata(
                digest,
                model=contract["model"],
                motion=None,
                camera=None,
                status="error",
                error_type=type(exc).__name__,
                error_message=str(exc) or type(exc).__name__,
            ),
        }
        units = []
    return [_unit(base, kind="episode", index=-1, payload=marker), *units]


def chat_messages(
    messages: list[dict[str, Any]], video_block: dict[str, Any], assistant_prefill: str | None
) -> list[dict[str, Any]]:
    """Adapt the component request and assistant prefill identically for counting and inference."""
    adapted = cp.to_chat_messages(tuple(messages), video_block)
    if assistant_prefill is not None:
        adapted.append({"role": "assistant", "content": assistant_prefill})
    return adapted


def coc_preprocess(
    row: dict[str, Any],
    *,
    sampling_params: dict[str, Any],
    request_mm_processor_kwargs: dict[str, Any],
    assistant_prefill: str | None = None,
) -> dict[str, Any]:
    """Fill the component's ordered video slot without changing text or content grouping."""
    if row["unit"] == "episode":
        return {"__inference_error__": MARKER_BYPASS}
    if row.get("__inference_error__"):
        return {"__inference_error__": row["__inference_error__"]}
    payload = json.loads(row["payload_json"])
    url = row["video_data_url"]
    messages = chat_messages(payload["messages"], {"type": "video_url", "video_url": {"url": url}}, assistant_prefill)
    return {
        "video_data_url": None,
        "messages": messages,
        "sampling_params": copy.deepcopy(sampling_params),
        "mm_processor_kwargs": copy.deepcopy(request_mm_processor_kwargs),
    }


class ProcessorTokenCounter:
    """Lazily count capped event frames with the bound processor and Ray's template flags."""

    def __init__(self, *, model_dir: str, profile: dict[str, Any]) -> None:
        """Retain the local model path before worker initialization."""
        self.model_dir = model_dir
        self.profile = copy.deepcopy(profile)
        self.processor: Any = None

    def __call__(self, messages: list[dict[str, Any]], frames: list[np.ndarray[Any, Any]]) -> int:
        """Count exact processor tokens before encoding, without decoding another video."""
        from transformers.video_utils import VideoMetadata  # noqa: PLC0415

        if self.processor is None:
            self.processor = load_processor(self.model_dir)
        # Match Ray's ChatTemplateUDF, including assistant-prefill continuation.
        add_generation_prompt = messages[-1]["role"] == "user"
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=not add_generation_prompt,
            **self.profile["chat_template_kwargs"],
        )
        encoded = self.processor(
            text=[text],
            videos=[np.stack(frames)],
            video_metadata=[
                VideoMetadata(
                    total_num_frames=len(frames), fps=EVENT_VIDEO["fps"], frames_indices=list(range(len(frames)))
                )
            ],
            return_tensors="pt",
            **self.profile["request_mm_processor_kwargs"],
        )
        return int(encoded["input_ids"].shape[-1])


def coc_postprocess(row: dict[str, Any]) -> dict[str, Any]:
    """Keep identity and generated output; remove transient request/media payloads."""
    result = {
        **{key: row.get(key) for key in UNIT_SCHEMA.names},
        "prompt_token_count": row.get("num_input_tokens"),
        "generated_token_count": row.get("num_generated_tokens"),
        "__inference_error__": "",
    }
    _drop_request_payload(result)
    return result


def build_processor(
    config: dict[str, Any], *, max_event_requests: int, model_dir: str
) -> Callable[["ray.data.Dataset"], "ray.data.Dataset"]:
    """Build shared vLLM with an event-work bound and the pinned media/generation profile."""
    import ray  # noqa: PLC0415

    verify_vllm_runtime()
    profile = config["model_profile"]
    ex = config["execution"]
    concurrency = replica_range(
        ex["inference_concurrency"],
        rows=max_event_requests,
        batch_size=ex["inference_batch_size"],
        gpus_per_replica=ex["tensor_parallel_size"] * ex["pipeline_parallel_size"],
        available_gpus=ray.available_resources().get("GPU", 0.0),  # type: ignore[no-untyped-call]
    )
    processor_config = VllmProcessorConfig(
        model=str(model_dir),
        max_model_len=profile["max_model_len"],
        batch_size=ex["inference_batch_size"],
        concurrency=concurrency,
        max_concurrent_batches=ex["max_concurrent_batches"],
        tensor_parallel_size=ex["tensor_parallel_size"],
        pipeline_parallel_size=ex["pipeline_parallel_size"],
        runtime_env=ray_data_gpu_runtime_env("default"),
        prepare_multimodal=True,
        prepare_multimodal_content_format=profile["prepare_multimodal_content_format"],
        exact_batches=True,
        stage_memory=VllmStageMemory.for_decoded_media(
            media_bytes_per_row=EVENT_VIDEO["frames"] * profile["video_frame_policy"]["max_pixels_per_frame"] * 3,
            batch_size=ex["inference_batch_size"],
        ),
        chat_template_kwargs=profile["chat_template_kwargs"],
        prepare_model_config_kwargs=profile["prepare_model_config_kwargs"],
        engine_kwargs=profile["engine_kwargs"],
    )
    return build_vllm_transform(
        processor_config,
        preprocess=partial(
            coc_preprocess,
            sampling_params=sampling_params_for(config["labeling_mode"], max_tokens=profile["max_tokens"]),
            request_mm_processor_kwargs=profile["request_mm_processor_kwargs"],
            assistant_prefill=profile.get("assistant_prefill"),
        ),
        postprocess=coc_postprocess,
    )


def assemble(  # noqa: C901, PLR0912, PLR0913, PLR0915 -- explicit mode, limit, schema and outcome accounting
    group: pa.Table,
    *,
    result_schema: pa.Schema,
    events_field: str,
    meta_field: str,
    labeling_mode: LabelingMode,
    max_tokens: int,
    component: dict[str, Any],
) -> pa.Table:
    """Reject missing, extra or duplicated outcomes; checkpoint one complete episode."""
    verify_component(component)
    rows = group.to_pylist()
    accepted_field = "annotation" if labeling_mode == "custom" else "explanation"
    markers = [row for row in rows if row["unit"] == "episode"]
    if len(markers) != 1:
        msg = "regroup requires exactly one authoritative episode marker"
        raise ValueError(msg)
    marker = markers[0]
    payload = json.loads(marker["payload_json"])
    metadata = payload["metadata"]
    results = sorted((row for row in rows if row["unit"] == "event"), key=lambda row: row["event_index"])
    expected = payload["expected"]
    if expected is None:
        if results:
            msg = "preparation-error episode cannot contain inference results"
            raise ValueError(msg)
        events = None
    else:
        observed = [json.loads(row["payload_json"])["event_id"] for row in results]
        if observed != expected or [row["event_index"] for row in results] != list(range(len(expected))):
            msg = "incomplete, duplicate or extra retained event outcomes"
            raise ValueError(msg)
        if [json.loads(row["payload_json"]) for row in results] != payload["events"]:
            msg = "event geometry differs from the authoritative episode plan"
            raise ValueError(msg)
        events = []
        for row in results:
            event = json.loads(row["payload_json"])
            error, text = row["inference_error"], row["generated_text"]
            if error:
                if not error.startswith("over_budget:"):
                    raise RuntimeError(error)
                outcome = {
                    "status": "error",
                    "generated_text": None,
                    accepted_field: None,
                    "generated_token_count": None,
                    "prompt_token_count": None,
                    "invalid_reason": None,
                    "error_type": "over_budget",
                    "error_message": error,
                }
            else:
                if not isinstance(text, str):
                    msg = "engine returned no generated_text"
                    raise RuntimeError(msg)
                count = row["generated_token_count"]
                prompt_count = row["prompt_token_count"]
                if prompt_count is not None and not 0 <= prompt_count < 2**31:
                    msg = "invalid prompt token count"
                    raise ValueError(msg)
                prepared_count = row["prepared_token_count"]
                if prepared_count is not None and prompt_count is not None and prepared_count != prompt_count:
                    logger.warning(
                        "Prompt token count mismatch for event {}: preparation={} engine={}",
                        event["event_id"],
                        prepared_count,
                        prompt_count,
                    )
                if count is not None and not 0 <= count < 2**31:
                    msg = "invalid generated token count"
                    raise ValueError(msg)
                explanation, reason = accept_response(text, count, labeling_mode, max_tokens=max_tokens)
                outcome = {
                    "status": "success" if reason is None else "invalid",
                    "generated_text": text,
                    accepted_field: explanation,
                    "generated_token_count": count,
                    "prompt_token_count": prompt_count,
                    "invalid_reason": reason,
                    "error_type": None,
                    "error_message": None,
                }
            events.append(
                {
                    **{
                        key: event[key]
                        for key in ("event_id", "action", "start_tick", "end_tick", "anchor_timestamp_ns")
                    },
                    **outcome,
                }
            )
        metadata.update(episode_outcome(events))
    return pa.Table.from_pylist(
        [
            {
                **{key: marker[key] for key in ("fragment_id", "row_offset", "episode_id")},
                events_field: events,
                meta_field: metadata,
            }
        ],
        schema=result_schema,
    )


def _no_event_counter(_messages: list[dict[str, Any]], _frames: list[np.ndarray[Any, Any]]) -> int:
    """Fail clearly if an immutable empty action selection unexpectedly creates events."""
    msg = "empty action selection cannot create an inference event"
    raise AssertionError(msg)


def process(
    scope: ProcessingScope,
    *,
    config: dict[str, Any],
    columns: list[str],
    contract: dict[str, Any],
) -> None:
    """Prepare each episode once in one checkpoint-filtered stream, then regroup all terminal units."""
    ex = config["execution"]
    model_dir = ""
    count_tokens: TokenCounter = _no_event_counter
    if config["inputs"]["selection"]["selected_actions"] != []:
        bound = config["model"]
        model = RegisteredModel(
            key=bound["key"], model_id=bound["id"], revision=bound["revision"], precision=bound["precision"]
        )
        model_dir = str(validate_model_directory(model.runtime_model_dir, model_key=model.key))
        count_tokens = ProcessorTokenCounter(model_dir=model_dir, profile=config["model_profile"])
    units = (
        scope.read(columns)
        .repartition(target_num_rows_per_block=1, strict=True)
        .flat_map(
            partial(prepare_episode, config=config, contract=contract, count_tokens=count_tokens),
            num_cpus=1,
            memory=ex["preparation_memory_bytes"],
        )
        .map_batches(_cast_units, batch_format="pyarrow")
    )
    # This immutable selection can never create an event. Avoid constructing model actors entirely.
    if config["inputs"]["selection"]["selected_actions"] == []:
        results = units
    else:
        configure_model_actor_autoscaling(units.context)
        bound = scope.selected_rows * ex["max_events_per_episode"]
        results = build_processor(config, max_event_requests=bound, model_dir=model_dir)(units)
    combined = results.map_batches(_terminal_inference_units, batch_format="pyarrow")
    events_field, meta_field = field_names(config)
    final = combined.groupby("episode_id").map_groups(
        partial(
            assemble,
            result_schema=scope.result_schema,
            events_field=events_field,
            meta_field=meta_field,
            labeling_mode=config["labeling_mode"],
            max_tokens=config["model_profile"]["max_tokens"],
            component=contract["component"],
        ),
        batch_format="pyarrow",
        memory=ex["regroup_memory_bytes"],
    )
    scope.write(final)
