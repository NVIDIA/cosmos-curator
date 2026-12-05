# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mode acceptance, motion frames, actual requests and shared persistence boundaries."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import lance
import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment import inputs
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling import contracts, labeling, pipeline, processing
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_bindings, resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.model_profiles import resolve_model_profile
from cosmos_curator.next.recipes.multimodal_split.aligned_records import EPISODE_SCHEMA
from cosmos_curator.next.utils.identity import canonical_digest
from tests.cosmos_curator.next.enrichment.helpers import attempt_all, publish_attempt
from tests.cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.conftest import synthetic_rows, terminal_rows

NULL_ANNOTATION = dict.fromkeys(labeling.ANNOTATION_FIELDS)


@pytest.mark.parametrize("count", [None, 4096, 5000])
def test_all_null_is_success(count: int | None) -> None:
    """Accepted is independent of causal field presence and token count."""
    assert contracts.accept_response(json.dumps(NULL_ANNOTATION), count, "custom", max_tokens=4096) == (
        NULL_ANNOTATION,
        None,
    )


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("{}", "schema"),
        (json.dumps({**NULL_ANNOTATION, "extra": None}), "schema"),
        (json.dumps({**NULL_ANNOTATION, "trajectory_analysis": 12}), "schema"),
        (json.dumps({**NULL_ANNOTATION, "trajectory_analysis": False}), "schema"),
        (json.dumps({**NULL_ANNOTATION, "trajectory_analysis": []}), "schema"),
        (json.dumps({**NULL_ANNOTATION, "trajectory_analysis": "  "}), "blank"),
        (json.dumps({"trajectory_analysis": "  "}), "schema"),
        (json.dumps({**NULL_ANNOTATION, "trajectory_analysis": "  ", "extra": None}), "schema"),
        (json.dumps({**NULL_ANNOTATION, "trajectory_analysis": "  ", "chain_of_causation": 12}), "schema"),
        (json.dumps(NULL_ANNOTATION).replace("null", "NaN", 1), "unparseable"),
        ("```json\n" + json.dumps(NULL_ANNOTATION) + "\n```", "unparseable"),
    ],
)
def test_strict_rejections(text: str, reason: str) -> None:
    """Never repair output or coerce blanks/types; token ceiling wins for rejected output."""
    assert contracts.accept_response(text, None, "custom", max_tokens=4096) == (None, reason)
    assert contracts.accept_response(text, 4096, "custom", max_tokens=4096) == (None, "token_limit")


def test_mode_defaults_and_profile(config: ResolvedConfig) -> None:
    """Omitted block and empty block resolve identically; unsupported profiles fail."""
    data = config.model_dump(exclude={"labeling"})
    assert ResolvedConfig.resolve_data(data).labeling.mode == "upstream"
    assert ResolvedConfig.resolve_data({**data, "labeling": {}}).labeling.mode == "upstream"
    runtime = resolve_runtime(config)
    contract = contracts.result_contract(runtime)
    identity = contract["labeling"]
    assert identity["mode"] == "upstream"
    assert contract["event_identity_version"] == contracts.EVENT_ID_VERSION == 1
    assert [identity["prompt_version"], identity["prompt_sha256"]] == contract["component"]["prompt_identity"]
    assert contracts.field_names(runtime)[0] == "alpamayo_coc_upstream_default_qwen3_8_27b_fp8_v1"
    profile = resolve_model_profile(config.model.variant)
    assert (profile["max_model_len"], profile["max_tokens"]) == (32768, 4096)
    assert profile["engine_kwargs"]["media_io_kwargs"]["video"] == {"num_frames": 16, "fps": 2}
    with pytest.raises(ValueError, match="unsupported"):
        resolve_model_profile("cosmos3_super")
    profile["chat_template_kwargs"].clear()
    assert resolve_model_profile(config.model.variant)["chat_template_kwargs"] == {"enable_thinking": False}


def _event() -> SimpleNamespace:
    return SimpleNamespace(
        start_tick=20,
        end_tick=40,
        speed_ticks=tuple(range(0, 81, 5)),
        frame_ticks=tuple(range(0, 80, 5)),
        action="turn_left",
    )


def test_structured_logical_request_golden() -> None:
    """Review the complete logical request and its bound prompt/rendering identities together."""
    motion = {
        "heading": np.zeros(81),
        "velocity_xy": np.tile([1.0, 2.0], (81, 1)),
        "xy": np.column_stack((np.arange(81), np.arange(81) * 2)),
    }
    prompt = labeling.resolve_prompt(None)
    messages = labeling.event_messages("custom", _event(), motion, prompt=prompt)
    messages[-1]["content"] = "<ordered-16-frame-video-at-2-hz>"
    expected = json.loads(Path(__file__).with_name("structured_request_golden.json").read_text())
    assert {"messages": messages, "labeling_identity": labeling.labeling_identity("custom", prompt=prompt)} == expected


def test_motion_frames_reverse_and_wrap() -> None:
    """Instantaneous velocity and fixed anchor displacement differ across a wrapped turn."""
    event = _event()
    heading = np.deg2rad(np.linspace(170, 210, 81))
    heading = np.arctan2(np.sin(heading), np.cos(heading))
    forward = np.column_stack((np.cos(heading), np.sin(heading)))
    motion = {"heading": heading, "velocity_xy": -2 * forward, "xy": np.column_stack((np.arange(81), np.zeros(81)))}
    text = labeling.render_motion(event, motion)
    assert text.count("longitudinal=-2.00, lateral=0.00") == 3
    assert "heading_change=10.0" in text
    assert "heading_change=30.0" in text
    assert "16 ordered frames at 2 Hz, from t=-2.0s through t=5.5s" in text
    assert "terminal motion at t=6.0s" in text
    motion["velocity_xy"][:] = 0
    assert labeling.render_motion(event, motion).count("longitudinal=0.00, lateral=0.00") == 3
    assert "-0.00" not in labeling.render_motion(event, motion)
    event.frame_ticks = event.frame_ticks[1:-1]
    assert "14 ordered frames at 2 Hz, from t=-1.5s through t=5.0s" in labeling.render_motion(event, motion)


def test_left_positive_displacement() -> None:
    """History is past-to-anchor and both displacements use anchor heading."""
    motion = {
        "heading": np.zeros(81),
        "velocity_xy": np.tile([1.0, 2.0], (81, 1)),
        "xy": np.column_stack((np.arange(81), np.arange(81) * 2)),
    }
    text = labeling.render_motion(_event(), motion)
    assert "history past-to-anchor: longitudinal=20.00, lateral=40.00" in text
    assert "future anchor-to-end: longitudinal=60.00, lateral=120.00" in text
    assert text.count("longitudinal=1.00, lateral=2.00") == 3


def test_turn_accumulation_preserves_complete_rotations() -> None:
    """Endpoint subtraction alone loses complete turns; accumulate consecutive wrapped deltas."""
    heading = np.linspace(0, 4 * np.pi, 81)
    wrapped = np.arctan2(np.sin(heading), np.cos(heading))
    motion = {"heading": wrapped, "velocity_xy": np.zeros((81, 2)), "xy": np.zeros((81, 2))}
    text = labeling.render_motion(_event(), motion)
    assert "heading_change=180.0" in text
    assert "heading_change=540.0" in text


@pytest.mark.parametrize(
    "system_prompt", [None, "Analyze the supplied evidence using the four nullable annotation fields."]
)
def test_structured_prepare_assemble_and_validation(  # noqa: PLR0915 -- one request-to-persistence scenario per prompt source
    config: ResolvedConfig, tmp_path: Path, system_prompt: str | None
) -> None:
    """Real planner/media use the structured prompt and persist typed nulls without explanation."""
    data = config.model_dump()
    data["labeling"] = {"mode": "custom", "system_prompt": system_prompt}
    data["output"]["result_key"] = "prompt_trial"
    config = ResolvedConfig.resolve_data(data)
    runtime = resolve_runtime(config)
    row = synthetic_rows(tmp_path, count=1)[0]
    row.update(fragment_id=0, row_offset=0)
    contract = contracts.result_contract(runtime)
    units = processing.prepare_episode(row, config=runtime, contract=contract, count_tokens=lambda *_args: 100)
    assert len(units) > 1
    upstream_runtime = {**runtime, "labeling_mode": "upstream"}
    component = processing.prepare_episode(
        row,
        config=upstream_runtime,
        contract=contracts.result_contract(upstream_runtime),
        count_tokens=lambda *_args: 100,
    )
    assert [json.loads(u["payload_json"])["event_id"] for u in units[1:]] == [
        json.loads(u["payload_json"])["event_id"] for u in component[1:]
    ]
    for unit in units[1:]:
        payload = json.loads(unit["payload_json"])
        messages = payload["messages"]
        expected_prompt = labeling.prompt_bytes() if system_prompt is None else system_prompt.encode()
        assert messages[0]["content"].encode() == expected_prompt
        assert f"Selected action: {payload['action']}" in messages[1]["content"]
        assert "Half-open interval:" in messages[1]["content"]
        assert messages[1]["content"].count("Video context:") == 1
        assert "16 ordered frames at 2 Hz, from t=-2.0s through t=5.5s" in messages[1]["content"]
        assert "terminal motion at t=6.0s" in messages[1]["content"]
        request = processing.coc_preprocess(
            unit.copy(),
            sampling_params=contracts.sampling_params_for("custom", max_tokens=runtime["model_profile"]["max_tokens"]),
            request_mm_processor_kwargs=runtime["model_profile"]["request_mm_processor_kwargs"],
        )
        assert request["sampling_params"]["structured_outputs"]["json"] == labeling.response_schema("custom")
        unit["generated_text"] = json.dumps(NULL_ANNOTATION)
        unit["generated_token_count"] = 4096
    events, meta = contracts.field_names(runtime)
    bindings = resolve_bindings(config, runtime=runtime)
    table = processing.assemble(
        processing._terminal_inference_units(processing._units_table(units)),
        result_schema=bindings.spec.result_schema,
        events_field=events,
        meta_field=meta,
        labeling_mode=runtime["labeling_mode"],
        max_tokens=runtime["model_profile"]["max_tokens"],
        component=contract["component"],
    )
    bindings.spec.validate_batch(table.to_batches()[0])
    annotation = table.to_pylist()[0][events][0]
    assert annotation["annotation"] == NULL_ANNOTATION
    assert "explanation" not in annotation
    assert annotation["status"] == "success"
    schema = table.schema.field(events).type.value_type.field("annotation").type
    assert all(field.nullable and field.type == pa.large_string() for field in schema)
    assert contract["labeling"]["prompt_sha256"] == hashlib.sha256(expected_prompt).hexdigest()
    assert contract["labeling"]["prompt_version"] == ("structured_v1" if system_prompt is None else "inline")
    assert contract["labeling"]["motion_rendering"] == "structured_motion_v1"
    assert "prompt_source" not in contract["labeling"]
    assert contract["labeling"]["prompt_sha256"] != contract["component"]["prompt_identity"][1]
    assert canonical_digest(contract) != canonical_digest(contracts.result_contract(upstream_runtime))
    assert contracts.field_names(upstream_runtime)[0] != events
    if system_prompt is not None:
        default = {**runtime, "labeling_prompt": labeling.resolve_prompt(None)}
        changed = {**runtime, "labeling_prompt": labeling.resolve_prompt(system_prompt + "\n")}
        assert canonical_digest(contract) != canonical_digest(contracts.result_contract(default))
        assert canonical_digest(contract) != canonical_digest(contracts.result_contract(changed))

    # Mutate one accepted record; keep all other fields and the persisted Arrow schema intact.
    for corruption, message in (
        ("error_annotation", "event error fields"),
        ("invalid_annotation", "response acceptance"),
        ("null_success", "response acceptance"),
        ("different_annotation", "response acceptance"),
    ):
        changed = deepcopy(table.to_pylist()[0])
        event = changed[events][0]
        if corruption == "error_annotation":
            event.update(
                status="error",
                generated_text=None,
                generated_token_count=None,
                error_type="over_budget",
                error_message="over_budget: test",
            )
        elif corruption == "invalid_annotation":
            event.update(status="invalid", generated_text="{}", generated_token_count=1, invalid_reason="schema")
        elif corruption == "null_success":
            event["annotation"] = None
        else:
            event["annotation"]["trajectory_analysis"] = "Different from the generated response."
        changed[meta].update(contracts.episode_outcome(changed[events]))
        with pytest.raises(ValueError, match=message):
            bindings.spec.validate_batch(pa.RecordBatch.from_pylist([changed], schema=table.schema))


def test_custom_summary_without_success(config: ResolvedConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty/recovered summaries use the event rollup as denominator and retain inline config text."""
    data = config.model_dump()
    data["labeling"] = {"mode": "custom", "system_prompt": "Use the four nullable annotation fields."}
    data["output"]["result_key"] = "summary_trial"
    config = ResolvedConfig.resolve_data(data)
    outcome = SimpleNamespace(attempt=SimpleNamespace(selected=()), dataset=SimpleNamespace(version=1), summary=dict)
    monkeypatch.setattr(pipeline, "run_enrichment", Mock(return_value=outcome))
    monkeypatch.setattr(pipeline, "ensure_event_encoder", Mock())
    summary = pipeline.run_config(config)
    report = summary["alpamayo_coc"]
    assert report["events"].get("success", 0) == 0
    assert report["annotation_presence"] == dict.fromkeys(labeling.ANNOTATION_FIELDS, 0)
    assert "successful_events" not in report
    assert summary["resolved_config"]["labeling"]["system_prompt"] == config.labeling.system_prompt
    assert report["prompt_sha256"] == hashlib.sha256(config.labeling.system_prompt.encode()).hexdigest()


def test_modes_coexist_without_checkpoint_reuse(config: ResolvedConfig, tmp_path: Path) -> None:
    """Publish both modes to one table/root; shared recovery namespaces remain disjoint."""
    original = pa.Table.from_pylist(synthetic_rows(tmp_path, count=1), schema=EPISODE_SCHEMA)
    lance.write_dataset(original, config.input.episodes_lance_uri, data_storage_version="2.2")
    upstream_input = inputs.open_enrichment_input(resolve_bindings(config))
    upstream_attempt = attempt_all(upstream_input)
    source = [{**row, "fragment_id": 0, "row_offset": i} for i, row in enumerate(original.to_pylist())]
    upstream_result = terminal_rows(source, config, upstream_input.bindings.spec.result_schema)
    publish_attempt(upstream_result, upstream_attempt)
    structured = ResolvedConfig.resolve_data({**config.model_dump(), "labeling": {"mode": "custom"}})
    structured_input = inputs.open_enrichment_input(resolve_bindings(structured))
    structured_attempt = attempt_all(structured_input)
    assert structured_attempt.selected == upstream_attempt.selected
    assert structured_attempt.workspace.root != upstream_attempt.workspace.root
    structured_result = terminal_rows(source, structured, structured_input.bindings.spec.result_schema)
    outcome = publish_attempt(structured_result, structured_attempt)
    final = outcome.dataset.to_table()
    assert final.select(original.column_names).equals(original)
    for mode in (config, structured):
        fields = contracts.field_names(resolve_runtime(mode))
        assert final[fields[1]].null_count == 0
        assert attempt_all(inputs.open_enrichment_input(resolve_bindings(mode))).selected == ()
