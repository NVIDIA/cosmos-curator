# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actual synthetic motion/media preparation and event outcome boundaries."""

import base64
import copy
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import Mock

import av
import lance
import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.core import recovery_bindings
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling import (
    contracts,
    model_profiles,
    pipeline,
    preparation,
    processing,
)
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_bindings, resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.contracts import field_names, result_contract
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.labeling import (
    ANNOTATION_FIELDS,
    event_messages,
    resolve_prompt,
)
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.model_profiles import resolve_model_profile
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.utils.media_reader import MediaSystemicError, MediaTransportError
from tests.cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.conftest import (
    VALID,
    synthetic_rows,
)
from tests.cosmos_curator.next.recipes.multimodal_caption.conftest import episode


@pytest.fixture
def prepared(config: ResolvedConfig, tmp_path: Path) -> tuple[dict, list[dict], dict]:
    """Prepare an event-bearing synthetic episode through the public planner."""
    runtime = resolve_runtime(config)
    row = synthetic_rows(tmp_path, count=1)[0]
    row.update(fragment_id=0, row_offset=0)
    units = processing.prepare_episode(
        row, config=runtime, contract=result_contract(runtime), count_tokens=lambda *_args: 100
    )
    assert len(units) > 1
    return runtime, units, row


def _assemble(runtime: dict, units: list[dict], config: ResolvedConfig) -> dict:
    events, meta = field_names(runtime)
    schema = processing.UNIT_SCHEMA
    table = processing._terminal_inference_units(pa.Table.from_pylist(units, schema=schema))
    result = processing.assemble(
        table,
        result_schema=resolve_bindings(config).spec.result_schema,
        events_field=events,
        meta_field=meta,
        labeling_mode=runtime["labeling_mode"],
        max_tokens=runtime["model_profile"]["max_tokens"],
        component=result_contract(runtime)["component"],
    )
    return result.to_pylist()[0]


def test_assembly_rejects_component_mismatch_before_acceptance(
    prepared: tuple[dict, list[dict], dict], config: ResolvedConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An assembly-only worker must match the bound build before interpreting any response."""
    runtime, units, _ = prepared
    for unit in units[1:]:
        unit.update(generated_text=VALID, generated_token_count=12, prompt_token_count=100)
    table = processing._terminal_inference_units(processing._units_table(units))
    binding = resolve_bindings(config)
    component = binding.spec.result_contract["component"]
    events, meta = field_names(runtime)
    accept = Mock()
    monkeypatch.setattr(processing, "accept_response", accept)
    monkeypatch.setattr(contracts.coc_labeling, "component_source_sha256", "f" * 64)
    with pytest.raises(RuntimeError, match="source SHA-256"):
        processing.assemble(
            table,
            result_schema=binding.spec.result_schema,
            events_field=events,
            meta_field=meta,
            labeling_mode=runtime["labeling_mode"],
            max_tokens=runtime["model_profile"]["max_tokens"],
            component=component,
        )
    accept.assert_not_called()


def test_request_binding_and_order(prepared: tuple[dict, list[dict], dict]) -> None:
    """Preserve ordered component text, one 16-frame video and frame presentation order."""
    _, units, _ = prepared
    for unit in units[1:]:
        payload = json.loads(unit["payload_json"])
        request = processing.coc_preprocess(unit.copy(), sampling_params={}, request_mm_processor_kwargs={})
        native = payload["messages"]
        chat = request["messages"]
        assert [m["content"] for m in native if m["m_type"] == "text"] == [chat[0]["content"]] + [
            block["text"] for block in chat[1]["content"] if block["type"] == "text"
        ]
        assert ["video" if block["type"] == "video_url" else "text" for block in chat[1]["content"]] == [
            m["m_type"] for m in native[1:]
        ]
        video = base64.b64decode(unit["video_data_url"].split(",", 1)[1])
        with av.open(io.BytesIO(video)) as container:
            assert len(list(container.decode(video=0))) == 16
            assert float(container.streams.video[0].average_rate) == 2.0
    terminal = processing._terminal_inference_units(processing._units_table(units)).to_pylist()
    assert "video_data_url" not in terminal[0]
    assert all("messages" not in json.loads(unit["payload_json"]) for unit in terminal[1:])


def test_event_video_contains_expected_source_window(config: ResolvedConfig, tmp_path: Path) -> None:
    """The stop at 3 s uses source frames 30..255 at 15-frame intervals, in order."""
    config = config.model_copy(update={"selection": config.selection.model_copy(update={"selected_actions": ["stop"]})})
    runtime = resolve_runtime(config)
    row = synthetic_rows(tmp_path, count=1)[0]
    # Ten wide grayscale bit bands encode each source position and survive H.264 compression.
    row.update(fragment_id=0, row_offset=0)
    camera = row["camera_media"][0]
    source = Path(camera["media_location"])
    frames = []
    for position in range(570):
        levels = np.where((position >> np.arange(10)) & 1, 224, 32).astype(np.uint8)
        frames.append(np.broadcast_to(np.repeat(levels, 16)[None, :, None], (48, 160, 3)).copy())
    payload = preparation.encode_event_video(frames, 30)
    source.write_bytes(payload)
    camera.update(media_size_bytes=len(payload), media_sha256=hashlib.sha256(payload).hexdigest())
    from tests.cosmos_curator.next.recipes.multimodal_caption.index_fixtures import camera_index  # noqa: PLC0415

    camera.update(camera_index(source))
    units = processing.prepare_episode(
        row, config=runtime, contract=result_contract(runtime), count_tokens=lambda *_args: 100
    )
    assert len(units) == 2
    event = json.loads(units[1]["payload_json"])
    assert (event["action"], event["start_tick"]) == ("stop", 30)
    video = base64.b64decode(units[1]["video_data_url"].split(",", 1)[1])
    observed_positions = []
    with av.open(io.BytesIO(video)) as container:
        for frame in container.decode(video=0):
            bands = np.array_split(frame.to_ndarray(format="rgb24"), 10, axis=1)
            observed_positions.append(sum(1 << bit for bit, band in enumerate(bands) if band.mean() > 128))
    # Independent 30 Hz source positions for the 1.0..8.5 s window, sampled at 2 Hz.
    expected_positions = [30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180, 195, 210, 225, 240, 255]
    assert observed_positions == expected_positions


@pytest.mark.parametrize(
    ("response", "status", "error"), [(VALID, "success", None), ("{}", "error", "AllEventsFailed")]
)
def test_success_and_all_failed(
    prepared: tuple[dict, list[dict], dict], config: ResolvedConfig, response: str, status: str, error: str | None
) -> None:
    """Retain every invalid response and make shared errors count all-events-failed episodes."""
    runtime, units, _ = prepared
    for unit in units[1:]:
        unit["generated_text"] = response
    row = _assemble(runtime, units, config)
    events, meta = field_names(runtime)
    assert row[meta]["status"] == status
    assert row[meta]["error_type"] == error
    assert all(event["generated_text"] == response for event in row[events])


@pytest.mark.parametrize("mode", ["upstream", "custom"])
def test_budget_counts_with_bound_processor_kwargs(prepared: tuple[dict, list[dict], dict], mode: str) -> None:
    """Exercise real request decoding/counting while checking chat and media kwargs reach the processor."""
    _, units, _ = prepared
    profile = resolve_model_profile("qwen3_8_27b_fp8")
    profile["chat_template_kwargs"] = {"enable_thinking": True}
    profile["request_mm_processor_kwargs"] = {"do_sample_frames": False, "max_pixels": 4096}
    processor = Mock(return_value={"input_ids": np.zeros((1, 100), dtype=np.int64)})
    processor.apply_chat_template.return_value = "rendered request"
    hook = processing.ProcessorTokenCounter(model_dir="unused", profile=profile)
    hook.processor = processor
    source = units[1]
    if mode == "custom":
        motion = preparation.prepare_motion(prepared[2], prepared[0]["inputs"])
        event = preparation.plan_events(motion, prepared[0]["inputs"]).events[0]
        payload = json.loads(source["payload_json"])
        payload["messages"] = event_messages("custom", event, motion, prompt=resolve_prompt(None))
        source["payload_json"] = json.dumps(payload)
    original = source.copy()
    request = processing.coc_preprocess(source, sampling_params={}, request_mm_processor_kwargs={})
    messages = processing.chat_messages(json.loads(source["payload_json"])["messages"], {"type": "video"}, None)
    with av.open(io.BytesIO(base64.b64decode(source["video_data_url"].split(",", 1)[1]))) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert hook(messages, frames) == 100
    assert source == original
    assert request["video_data_url"] is None
    assert any(block["type"] == "video_url" for block in request["messages"][1]["content"])
    template_kwargs = processor.apply_chat_template.call_args.kwargs
    assert template_kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "continue_final_message": False,
        "enable_thinking": True,
    }
    kwargs = processor.call_args.kwargs
    assert kwargs["text"] == ["rendered request"]
    assert (
        processor.apply_chat_template.call_args.args[0][0]["content"]
        == json.loads(source["payload_json"])["messages"][0]["content"]
    )
    assert kwargs["do_sample_frames"] is False
    assert kwargs["max_pixels"] == 4096
    assert kwargs["videos"][0].shape == (16, 48, 64, 3)
    assert kwargs["video_metadata"][0].fps == 2


@pytest.mark.parametrize("mode", ["upstream", "custom"])
def test_budget_bypass_preserves_successful_sibling(
    prepared: tuple[dict, list[dict], dict], config: ResolvedConfig, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preseeded budget rejection keeps identity, discards payloads, and preserves siblings."""
    config = ResolvedConfig.resolve_data({**config.model_dump(), "labeling": {"mode": mode}})
    runtime = resolve_runtime(config)
    counts = iter([32768] + [100] * 64)
    counted_frames = []

    def count_tokens(_messages: list[dict], frames: list[np.ndarray]) -> int:
        counted_frames.append(frames)
        return next(counts)

    encoder = Mock(wraps=preparation.encode_event_video)
    monkeypatch.setattr(preparation, "encode_event_video", encoder)
    units = processing.prepare_episode(
        prepared[2], config=runtime, contract=result_contract(runtime), count_tokens=count_tokens
    )
    assert len(units) > 2
    assert encoder.call_count == len(units) - 2
    assert all(call.args[0] is frames for call, frames in zip(encoder.call_args_list, counted_frames[1:], strict=True))
    rejected = units[1]
    original = rejected.copy()
    bypass = processing.coc_preprocess(rejected, sampling_params={}, request_mm_processor_kwargs={})
    assert rejected == original
    assert bypass == {"__inference_error__": rejected["__inference_error__"]}
    assert rejected["video_data_url"] is None
    assert "messages" not in json.loads(rejected["payload_json"])
    for unit in units[2:]:
        unit["generated_text"] = VALID if mode == "upstream" else json.dumps(dict.fromkeys(ANNOTATION_FIELDS))
    row = _assemble(runtime, units, config)
    events, meta = field_names(runtime)
    assert row[meta]["status"] == "partial"
    assert row[events][0]["error_type"] == "over_budget"
    assert row[events][0]["annotation" if mode == "custom" else "explanation"] is None
    assert all(event["status"] == "success" for event in row[events][1:])
    bindings = resolve_bindings(config)
    bindings.spec.validate_batch(pa.RecordBatch.from_pylist([row], schema=bindings.spec.result_schema))


@pytest.mark.parametrize("mode", ["upstream", "custom"])
def test_resolved_profile_limits_are_authoritative(
    prepared: tuple[dict, list[dict], dict], config: ResolvedConfig, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A deliberately distinct test limit reaches sampling, admission, assembly and persisted acceptance."""
    monkeypatch.setitem(model_profiles.QWEN3_8_27B, "max_tokens", 8)
    monkeypatch.setitem(model_profiles.QWEN3_8_27B, "max_model_len", 128)
    config = ResolvedConfig.resolve_data({**config.model_dump(), "labeling": {"mode": mode}})
    runtime = resolve_runtime(config)
    contract = result_contract(runtime)
    assert contract["acceptance"]["max_tokens"] == contract["model"]["sampling_params"]["max_tokens"] == 8
    assert contract["model"]["engine_kwargs"]["max_model_len"] == 128
    units = processing.prepare_episode(prepared[2], config=runtime, contract=contract, count_tokens=lambda *_args: 120)
    rejected = processing.prepare_episode(
        prepared[2], config=runtime, contract=contract, count_tokens=lambda *_args: 121
    )
    request = processing.coc_preprocess(
        units[1], sampling_params=contract["model"]["sampling_params"], request_mm_processor_kwargs={}
    )
    assert request["sampling_params"]["max_tokens"] == 8
    assert not request.get("__inference_error__")
    assert rejected[1]["__inference_error__"].startswith("over_budget:")
    for unit in units[1:]:
        unit.update(generated_text="{}", generated_token_count=8)
    units[1]["generated_text"] = VALID if mode == "upstream" else json.dumps(dict.fromkeys(ANNOTATION_FIELDS))
    row = _assemble(runtime, units, config)
    events, _ = field_names(runtime)
    assert row[events][0]["status"] == "success"
    assert all(event["invalid_reason"] == "token_limit" for event in row[events][1:])
    bindings = resolve_bindings(config)
    bindings.spec.validate_batch(pa.RecordBatch.from_pylist([row], schema=bindings.spec.result_schema))


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "geometry"])
def test_assembly_rejects_unaccounted_outcomes(
    prepared: tuple[dict, list[dict], dict], config: ResolvedConfig, corruption: str
) -> None:
    """No missing/duplicate request or changed geometry can be checkpointed."""
    runtime, units, _ = prepared
    for unit in units[1:]:
        unit["generated_text"] = VALID
    if corruption == "missing":
        units.pop()
    elif corruption == "duplicate":
        units.append(copy.deepcopy(units[-1]))
    else:
        payload = json.loads(units[1]["payload_json"])
        payload["anchor_timestamp_ns"] += 1
        units[1]["payload_json"] = json.dumps(payload)
    with pytest.raises(ValueError, match=r"outcomes|geometry"):
        _assemble(runtime, units, config)


@pytest.mark.parametrize("error", [MediaSystemicError("credentials"), MediaTransportError("transport")])
def test_source_system_failures_propagate(
    prepared: tuple[dict, list[dict], dict], monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Credential and exhausted transport failures retain recoverable attempt state."""
    runtime, _, row = prepared
    monkeypatch.setattr(preparation, "_verified_bytes", Mock(side_effect=error))
    with pytest.raises(type(error), match=r"credentials|transport"):
        processing.prepare_episode(
            row, config=runtime, contract=result_contract(runtime), count_tokens=lambda *_args: 100
        )


def test_corrupt_media_is_terminal_and_no_event_still_checks_motion(
    prepared: tuple[dict, list[dict], dict], config: ResolvedConfig
) -> None:
    """Deterministic artifact failure emits one error marker and no model requests."""
    runtime, _, row = prepared
    row["sensor_media"][0]["media_sha256"] = "0" * 64
    runtime["inputs"]["selection"]["selected_actions"] = []
    units = processing.prepare_episode(
        row, config=runtime, contract=result_contract(runtime), count_tokens=lambda *_args: 100
    )
    assert len(units) == 1
    result = _assemble(runtime, units, config)
    events, meta = field_names(runtime)
    assert result[events] is None
    assert result[meta]["status"] == "error"


def test_empty_action_selection_has_no_camera_io(
    prepared: tuple[dict, list[dict], dict], monkeypatch: pytest.MonkeyPatch, config: ResolvedConfig
) -> None:
    """Static no-event publication prepares motion but never opens camera media."""
    runtime, _, row = prepared
    runtime["inputs"]["selection"]["selected_actions"] = []
    monkeypatch.setattr(preparation, "decode_positions", Mock(side_effect=AssertionError("camera opened")))
    units = processing.prepare_episode(
        row, config=runtime, contract=result_contract(runtime), count_tokens=lambda *_args: 100
    )
    result = _assemble(runtime, units, config)
    events, meta = field_names(runtime)
    assert result[events] == []
    assert result[meta]["status"] == "no_eligible_events"


@pytest.mark.parametrize(
    ("height", "width", "expected"), [(48, 64, (48, 64)), (2160, 3840, (928, 1664)), (2161, 3841, (928, 1664))]
)
def test_frame_policy_shrinks_only_above_cap(height: int, width: int, expected: tuple[int, int]) -> None:
    """Small fixtures survive; large frames shrink on the grid without distorting the aspect ratio materially."""
    policy = resolve_model_profile("qwen3_8_27b_fp8")["video_frame_policy"]
    actual = preparation.capped_frame_size(height, width, policy)
    assert actual == expected
    assert actual[0] * actual[1] <= policy["max_pixels_per_frame"]
    if height * width > policy["max_pixels_per_frame"]:
        assert actual[0] % 32 == actual[1] % 32 == 0
        assert abs(actual[1] / actual[0] - width / height) < 0.03


def test_decode_caps_rgb_and_encoded_video_before_byte_accounting(prepared: tuple[dict, list[dict], dict]) -> None:
    """A tight RGB allowance admits the resized frames and rejects one byte less than their retained size."""
    runtime, _, row = prepared
    policy = {**runtime["model_profile"]["video_frame_policy"], "max_pixels_per_frame": 2048}
    positions = np.arange(16, dtype=np.int64)
    limit = len(positions) * 32 * 32 * 3
    runtime["inputs"]["media_execution"]["max_decoded_bytes"] = limit
    frames = preparation.decode_positions(row, positions, runtime["inputs"], frame_policy=policy)
    assert {pixels.shape for pixels in frames.values()} == {(32, 32, 3)}
    assert sum(pixels.nbytes for pixels in frames.values()) == limit
    video = preparation.encode_event_video([frames[int(position)] for position in positions], 2)
    with av.open(io.BytesIO(video)) as container:
        decoded = list(container.decode(video=0))
    assert len(decoded) == 16
    assert {(frame.height, frame.width) for frame in decoded} == {(32, 32)}
    runtime["inputs"]["media_execution"]["max_decoded_bytes"] = limit - 1
    with pytest.raises(preparation.PreparationLimitError, match="max_decoded_bytes"):
        preparation.decode_positions(row, positions, runtime["inputs"], frame_policy=policy)


@pytest.mark.parametrize("count", [-1, 2**31])
def test_assembly_rejects_invalid_prompt_count(
    prepared: tuple[dict, list[dict], dict], config: ResolvedConfig, count: int
) -> None:
    """Reject a wide engine count before narrowing the event output to int32."""
    runtime, units, _ = prepared
    for unit in units[1:]:
        unit.update(generated_text=VALID, prompt_token_count=count)
    with pytest.raises(ValueError, match="invalid prompt token count"):
        _assemble(runtime, units, config)


@pytest.mark.parametrize(("height", "width"), [(48, 65), (1, 2_000_000)])
def test_unsupported_frame_geometry_is_an_episode_error(height: int, width: int) -> None:
    """Odd passthrough and zero-sized downscale targets fail before encoding."""
    with pytest.raises(preparation.EpisodePreparationError, match="positive, even"):
        preparation.capped_frame_size(height, width, resolve_model_profile("qwen3_8_27b_fp8")["video_frame_policy"])


def test_counter_failure_aborts_preparation(prepared: tuple[dict, list[dict], dict]) -> None:
    """Processor failures remain attempt failures and never become source-error markers."""
    runtime, _, row = prepared
    with pytest.raises(RuntimeError, match="processor failed"):
        processing.prepare_episode(
            row,
            config=runtime,
            contract=result_contract(runtime),
            count_tokens=Mock(side_effect=RuntimeError("processor failed")),
        )


def test_prompt_count_drift_warning(
    prepared: tuple[dict, list[dict], dict],
    config: ResolvedConfig,
    loguru_records: list[dict],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Persist engine counts and warn only when both counts exist and differ."""
    runtime, units, _ = prepared
    for unit in units[1:]:
        unit.update(generated_text=VALID, prompt_token_count=101)
    row = _assemble(runtime, units, config)
    events, _ = field_names(runtime)
    assert all(event["prompt_token_count"] == 101 for event in row[events])
    warnings = [record for record in loguru_records if record["level"].name == "WARNING"]
    assert [record["message"] for record in warnings] == [
        f"Prompt token count mismatch for event {event['event_id']}: preparation=100 engine=101"
        for event in row[events]
    ]
    captured = capfd.readouterr()
    assert "preparation=100 engine=101" in captured.err
    loguru_records.clear()
    for unit in units[1:]:
        unit["prompt_token_count"] = None
    _assemble(runtime, units, config)
    assert not loguru_records
    assert not capfd.readouterr().err


def test_selection_canonicalization(config: ResolvedConfig) -> None:
    """Render/runtime/identity share one canonical selection while preserving null versus empty."""
    updated = ResolvedConfig.resolve_data(
        {**config.model_dump(), "selection": {"selected_actions": ["stop", "go", "stop"]}}
    )
    assert updated.selection.selected_actions == ["go", "stop"]
    assert updated.runtime_dict()["inputs"]["selection"]["selected_actions"] == ["go", "stop"]


def test_local_table_remote_media_setup_is_independent_of_readiness(
    prepared: tuple[dict, list[dict], dict],
    config: ResolvedConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resume/later selection still configures remote camera and Ego access when readiness proof is reused."""
    _, _, original = prepared
    camera = {**original["camera_media"][0], "media_location": "s3://camera-bucket/front.mp4"}
    ego = {**original["sensor_media"][0], "media_location": "s3://ego-bucket/ego.mcap"}
    row = episode(0, camera_media=[camera], sensor_media=[ego], exclusive_end_ns=19_000_000_000)
    lance.write_dataset(
        pa.Table.from_pylist([row], schema=EPISODE_SCHEMA), config.input.episodes_lance_uri, data_storage_version="2.2"
    )
    environment = Mock(return_value={"TEST_REMOTE_MEDIA": "configured"})
    start = Mock()
    monkeypatch.setattr(recovery_bindings, "s3_compatibility_env_vars", environment)
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", start)
    monkeypatch.setattr(pipeline, "configure_ray_data_progress", Mock())
    monkeypatch.setattr(pipeline, "configure_ray_data_stability", Mock())
    pipeline._start_ray(resolve_bindings(config), config=config)
    assert environment.call_args.args == (
        config.input.episodes_lance_uri,
        config.output.staging_root_uri,
        camera["media_location"],
    )
    start.assert_called_once_with(runtime_env_vars={"TEST_REMOTE_MEDIA": "configured"})
