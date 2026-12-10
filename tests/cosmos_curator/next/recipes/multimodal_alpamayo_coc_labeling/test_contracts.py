# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result acceptance, effective identity and strict public configuration."""

import copy
import json
import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow as pa
import pytest
import yaml
from coc_labeling.api import CocEventRequest  # type: ignore[import-untyped]
from pydantic import ValidationError

from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling import contracts, pipeline_kind, processing
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_bindings, resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.model_profiles import (
    MAX_MODEL_LEN,
    resolve_model_profile,
)
from cosmos_curator.next.utils.identity import canonical_digest
from tests.cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.conftest import VALID


@pytest.mark.parametrize("directory", ["", "distributable"])
def test_component_and_engine_pins_match_installed_lock_selection(repo_root: Path, directory: str) -> None:
    """Check default/dev wheel pins and default engine pins in the applicable manifests and locks."""
    root = repo_root / directory
    manifest = tomllib.loads((root / "pixi.toml").read_text())
    assert manifest["feature"]["vllm"]["pypi-dependencies"]["vllm"] == f"=={contracts.VLLM_VERSION}"
    component = manifest["feature"]["alpamayo-coc"]["pypi-dependencies"]["coc-autolabeling"]
    assert component == f"=={contracts.COMPONENT_VERSION}"
    lock = yaml.safe_load((root / "pixi.lock").read_text())
    packages = {package["pypi"]: package for package in lock["packages"] if "pypi" in package}
    for environment in ("default", "dev") if not directory else ("default",):
        for references in lock["environments"][environment]["packages"].values():
            selected = [packages[reference["pypi"]] for reference in references if "pypi" in reference]
            if environment == "default":
                (engine,) = [package for package in selected if package["name"] == "vllm"]
                assert engine["version"] == contracts.VLLM_VERSION
            (installed,) = [package for package in selected if package["name"] == "coc-autolabeling"]
            assert installed["version"] == contracts.COMPONENT_VERSION
            assert re.fullmatch(r"[0-9a-f]{64}", installed["sha256"])
            source = urlsplit(installed["pypi"])
            assert source.scheme == "https"
            assert source.netloc == "files.pythonhosted.org"
            assert source.path.endswith(".whl")


def test_event_id_v1_regression_vector() -> None:
    """Freeze the v1 sorted compact-JSON SHA-256 derivation with public synthetic inputs."""
    row = {
        "episode_id": "synthetic-episode-v1",
        "start_ns": 123_000_000_000,
        "sensor_media": [
            {
                "sensor_key": "ego",
                "sensor_type": "egotrajectory",
                "media_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            }
        ],
    }
    event = CocEventRequest(
        action="stop",
        start_tick=70,
        end_tick=90,
        frame_ticks=(),
        speed_ticks=(),
        meta_action_text="",
        ego_text="",
        messages=(),
    )
    assert contracts.EVENT_ID_VERSION == 1
    assert processing.event_id(row, event, {"ego_sensor_key": "ego"}) == (
        "f407872ec6165b34f6a2c7381ab93fa2d5b84200cd0a73afd9570641e0380733"
    )


@pytest.mark.parametrize(
    ("text", "count", "reason"),
    [
        (VALID, 4096, None),
        ("", None, "blank"),
        (" ", 4096, "token_limit"),
        ("```json\n" + VALID + "\n```", None, "unparseable"),
        ("broken", None, "unparseable"),
        ("{}", None, "schema"),
        ("{}", 4096, "token_limit"),
        (json.dumps({"ego_behavior_schema": {"effect_on_ego_behavior": "  "}}), None, "blank"),
        ("NaN", None, "unparseable"),
        ("[" * 20_000, None, "unparseable"),
    ],
)
def test_direct_acceptance(text: str, count: int | None, reason: str | None) -> None:
    """Reject repairable output and retain token-limit precedence only for invalid responses."""
    explanation, observed = contracts.accept_response(text, count, "upstream", max_tokens=4096)
    assert observed == reason
    assert bool(explanation) == (reason is None)


def test_identity_separates_tuning_and_result_settings(config: ResolvedConfig) -> None:
    """Resume tolerates resource changes but rejects changes in selection and source binding."""
    original = contracts.result_contract(resolve_runtime(config))
    tuned = config.model_copy(update={"execution": config.execution.model_copy(update={"inference_batch_size": 4})})
    assert contracts.result_contract(resolve_runtime(tuned)) == original
    for section, change in (("selection", {"min_duration_ticks": 11}), ("context", {"camera_key": "other"})):
        modified = config.model_copy(update={section: getattr(config, section).model_copy(update=change)})
        assert canonical_digest(contracts.result_contract(resolve_runtime(modified))) != canonical_digest(original)


@pytest.mark.parametrize("variant", ["qwen3_8_27b_fp8", "qwen3_8_27b", "cosmos3_nano"])
def test_resize_rule_is_bound_to_identity(config: ResolvedConfig, variant: str) -> None:
    """Changing the resize backend/rule invalidates identity even when all numeric caps stay the same."""
    config = ResolvedConfig.resolve_data({**config.model_dump(), "model": {"variant": variant}})
    runtime = resolve_runtime(config)
    original = contracts.result_contract(runtime)
    policy = original["model"]["video_frame_policy"]
    assert policy["resize"] == "pyav_shrink_only_floor_grid_v1"
    runtime["model_profile"]["video_frame_policy"]["resize"] = "different_resize_rule"
    assert canonical_digest(contracts.result_contract(runtime)) != canonical_digest(original)
    assert resolve_model_profile(variant)["video_frame_policy"] == policy


def test_config_bounds_and_defaults(config: ResolvedConfig, tmp_path: Path) -> None:
    """Use one public strict model for selection bounds, tagged keys and resolved staging."""
    values = config.model_dump()
    assert values["selection"]["max_start_tick"] is None
    assert config.output.staging_root_uri == str(tmp_path / "staging/multimodal-alpamayo-coc")
    for invalid in ({"min_start_tick": 3, "max_start_tick": 2}, {"min_duration_ticks": 0}, {"unknown": 1}):
        with pytest.raises(ValidationError):
            ResolvedConfig.resolve_data({**values, "selection": invalid})
    values["output"].update(result_key="baseline", tag_camera_key=True)
    assert ResolvedConfig.resolve_data(values).effective_result_key == "baseline_front"
    values["context"]["camera_key"] = "front/bad"
    with pytest.raises(ValidationError, match="effective"):
        ResolvedConfig.resolve_data(values)


@pytest.mark.parametrize("uri", ["s3://bucket", "s3://bucket/", "S3://bucket///"])
def test_bucket_root_table_is_rejected(config: ResolvedConfig, uri: str) -> None:
    """A table without an object path cannot accidentally change the default staging bucket."""
    values = {**config.model_dump(), "input": {"episodes_lance_uri": uri}, "output": {}}
    with pytest.raises(ValidationError, match="object path"):
        ResolvedConfig.resolve_data(values)


def test_bucket_level_table_preserves_staging_authority(config: ResolvedConfig) -> None:
    """A table at the bucket's top level derives staging inside that same bucket."""
    values = {**config.model_dump(), "input": {"episodes_lance_uri": "s3://bucket/episodes.lance"}, "output": {}}
    assert ResolvedConfig.resolve_data(values).output.staging_root_uri == "s3://bucket/staging/multimodal-alpamayo-coc"


@pytest.mark.parametrize("model_key", ["qwen3_8_27b_fp8", "qwen3_8_27b", "cosmos3_nano"])
def test_template_policy_is_derived_from_messages(config: ResolvedConfig, model_key: str) -> None:
    """Admission and inference derive continuation from the request, without independent profile flags."""
    values = {**config.model_dump(), "model": {"variant": model_key}}
    model = contracts.result_contract(resolve_runtime(ResolvedConfig.resolve_data(values)))["model"]
    assert not {"template_source", "add_generation_prompt", "continue_final_message"} & model.keys()


def test_effective_context_limit(config: ResolvedConfig) -> None:
    """Record the context limit actually supplied to the shared processor."""
    model = contracts.result_contract(resolve_runtime(config))["model"]
    assert "max_model_len" not in resolve_model_profile(config.model.variant)["engine_kwargs"]
    assert model["engine_kwargs"]["max_model_len"] == model["max_model_len"] == MAX_MODEL_LEN


@pytest.mark.parametrize(
    ("labeling", "output", "message"),
    [
        ({"mode": "upstream", "system_prompt": "instructions"}, {"result_key": "trial"}, "requires labeling.mode"),
        ({"mode": "custom", "system_prompt": " \n "}, {"result_key": "trial"}, "nonblank"),
        ({"mode": "custom", "system_prompt": 42}, {"result_key": "trial"}, "string"),
        ({"mode": "custom", "system_prompt": "instructions"}, {}, "does not start"),
        ({"mode": "custom", "system_prompt": "instructions"}, {"result_key": "default_trial"}, "does not start"),
        (
            {"mode": "custom", "system_prompt": "instructions"},
            {"result_key": "default", "tag_camera_key": True},
            "does not start",
        ),
        ({"mode": "structured"}, {"result_key": "trial"}, "literal"),
        ({"mode": "component"}, {"result_key": "trial"}, "literal"),
    ],
)
def test_custom_prompt_config_rejections(config: ResolvedConfig, labeling: dict, output: dict, message: str) -> None:
    """Keep instructions custom-only and validate the base namespace before camera tagging."""
    with pytest.raises(ValidationError, match=message):
        ResolvedConfig.resolve_data({**config.model_dump(), "labeling": labeling, "output": output})


@pytest.mark.parametrize("execution", [None, {}, {"inference_concurrency": 1}])
def test_consistent_execution_defaults(config: ResolvedConfig, execution: dict | None) -> None:
    """Omitted, empty and partial tuning share batching defaults and bound new work to one fragment."""
    values = config.model_dump(exclude={"execution"})
    if execution is not None:
        values["execution"] = execution
    resolved = ResolvedConfig.resolve_data(values).execution
    shared = EnrichmentExecutionConfig()
    assert resolved.lance_read_batch_size == shared.lance_read_batch_size
    assert resolved.rows_per_checkpoint == shared.rows_per_checkpoint
    assert resolved.max_fragments == 1
    values["execution"] = {"max_fragments": None}
    assert ResolvedConfig.resolve_data(values).execution.max_fragments is None


@pytest.mark.parametrize("field", ["error_type", "error_message"])
def test_persisted_event_requires_nonblank_diagnostics(results: pa.Table, config: ResolvedConfig, field: str) -> None:
    """An event error cannot hide its diagnosis in whitespace."""
    runtime = resolve_runtime(config)
    events, meta = contracts.field_names(runtime)
    row = results.to_pylist()[0]
    event = row[events][0]
    event.update(
        status="error",
        generated_text=None,
        generated_token_count=None,
        prompt_token_count=None,
        explanation=None,
        invalid_reason=None,
        error_type="runtime",
        error_message="failed",
    )
    event[field] = " \t\n"
    row[meta].update(contracts.episode_outcome(row[events]))
    with pytest.raises(ValueError, match="event error fields"):
        contracts.validate_batch(
            pa.RecordBatch.from_pylist([row], schema=results.schema),
            events_field=events,
            meta_field=meta,
            contract_digest=canonical_digest(contracts.result_contract(runtime)),
            model=contracts.result_contract(runtime)["model"],
            selection=runtime["inputs"]["selection"],
            component=contracts.result_contract(runtime)["component"],
            labeling_mode=runtime["labeling_mode"],
        )


@pytest.mark.parametrize(("status", "count"), [("success", -1), ("success", 2**31), ("error", 100)])
def test_persisted_prompt_count_rules(results: pa.Table, config: ResolvedConfig, status: str, count: int) -> None:
    """Reject invalid engine counts independently of Arrow's int32 cast, including pre-engine failures."""
    runtime = resolve_runtime(config)
    events, meta = contracts.field_names(runtime)
    row = results.to_pylist()[0]
    event = row[events][0]
    event["prompt_token_count"] = count
    if status == "error":
        event.update(
            status="error",
            generated_text=None,
            generated_token_count=None,
            explanation=None,
            invalid_reason=None,
            error_type="over_budget",
            error_message="over_budget: request",
        )
    row[meta].update(contracts.episode_outcome(row[events]))
    bindings = resolve_bindings(config)
    with pytest.raises(ValueError, match=r"prompt token count|event error fields"):
        bindings.spec.validate_batch(pa.RecordBatch.from_pylist([row]))


def test_all_events_failed_requires_retained_events(results: pa.Table, config: ResolvedConfig) -> None:
    """Preparation failure accounting cannot masquerade as failure of retained events."""
    runtime = resolve_runtime(config)
    events, meta = contracts.field_names(runtime)
    row = results.to_pylist()[0]
    row[events] = None
    row[meta].update(
        status="error",
        error_type="AllEventsFailed",
        error_message="failed",
        excluded_motion_count=None,
        excluded_camera_count=None,
    )
    with pytest.raises(ValueError, match="AllEventsFailed requires"):
        contracts.validate_batch(
            pa.RecordBatch.from_pylist([row], schema=results.schema),
            events_field=events,
            meta_field=meta,
            contract_digest=canonical_digest(contracts.result_contract(runtime)),
            model=contracts.result_contract(runtime)["model"],
            selection=runtime["inputs"]["selection"],
            component=contracts.result_contract(runtime)["component"],
            labeling_mode=runtime["labeling_mode"],
        )


def test_persisted_contract_and_status_guards(results: pa.Table, config: ResolvedConfig) -> None:
    """Reject changed identities and inconsistent rollups before checkpoint reuse."""
    runtime = resolve_runtime(config)
    events, meta = contracts.field_names(runtime)
    digest = canonical_digest(contracts.result_contract(runtime))
    row = results.to_pylist()[0]
    assert row[events], "synthetic fixture must actually contain eligible events"
    for key, invalid in (("contract_digest", "different"), ("status", "no_eligible_events"), ("error_type", "failure")):
        changed = copy.deepcopy(row)
        changed[meta][key] = invalid
        batch = pa.RecordBatch.from_pylist([changed], schema=results.schema)
        with pytest.raises(ValueError, match=r"identity|status|error"):
            contracts.validate_batch(
                batch,
                events_field=events,
                meta_field=meta,
                contract_digest=digest,
                model=contracts.result_contract(runtime)["model"],
                selection=runtime["inputs"]["selection"],
                component=contracts.result_contract(runtime)["component"],
                labeling_mode=runtime["labeling_mode"],
            )


def test_unknown_engine_error_propagates() -> None:
    """System failures cannot silently become ordinary event outcomes."""
    with pytest.raises(RuntimeError, match="engine unavailable"):
        processing._terminal_inference_units(
            pa.Table.from_pylist(
                [{"unit": "event", "payload_json": "malformed", "__inference_error__": "engine unavailable"}]
            )
        )


def test_missing_optional_component(config: ResolvedConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runtime dispatch names the missing feature before loading model/runtime modules."""

    def missing(_name: str) -> None:
        msg = "missing coc_labeling"
        raise ModuleNotFoundError(msg)

    monkeypatch.setattr(pipeline_kind.importlib, "import_module", missing)
    with pytest.raises(ValueError, match="pinned alpamayo-coc feature"):
        pipeline_kind._run(config)


@pytest.mark.parametrize("sensor_clock", [None, "gps", "recorder"])
def test_configured_trajectory_clock_matches_selected_mapping(config: ResolvedConfig, sensor_clock: str | None) -> None:
    """An explicit input clock assertion must match the selected mapping, including chains."""
    value = config.model_dump(mode="json")
    value["context"]["ego"].update(clock=sensor_clock, clock_mapping="pose_chain")
    value["clock_mappings"] = {
        "pose": {
            "kind": "paired_values",
            "source_clock": "gps",
            "target_clock": "ptp",
            "source_timestamps_ns": [0, 100],
            "target_timestamps_ns": [10, 110],
        },
        "pose_chain": {"kind": "chain", "steps": [{"mapping": "pose"}]},
    }
    if sensor_clock == "recorder":
        with pytest.raises(ValidationError, match="source clock"):
            ResolvedConfig.resolve_data(value)
    else:
        ResolvedConfig.resolve_data(value)


def test_default_coc_identity_is_preserved(config: ResolvedConfig) -> None:
    """Configurable tolerances preserve the default CoC contract byte for byte."""
    assert config.context.camera_max_delta_s == 0.017
    assert config.context.ego.max_delta_s == 0.02
    assert canonical_digest(contracts.result_contract(resolve_runtime(config))) == (
        "07c2805c91bc65c2f759100a21c5ab56556036fb0319154683b1940e10e8015c"
    )
    changed = config.model_dump()
    changed["context"]["camera_max_delta_s"] = 0.03
    changed["context"]["ego"]["max_delta_s"] = 0.01
    runtime = resolve_runtime(ResolvedConfig.resolve_data(changed))
    assert runtime["inputs"]["max_frame_delta_ns"] == 30_000_000
    assert runtime["inputs"]["max_pose_delta_ns"] == 10_000_000
    assert contracts.result_contract(runtime) != contracts.result_contract(resolve_runtime(config))


@pytest.mark.parametrize("target", ["ptp", "utc"])
def test_configured_sensor_views_require_one_destination(config: ResolvedConfig, target: str) -> None:
    """Input clocks may differ but selected camera and pose mappings must agree on output clock."""
    value = config.model_dump(mode="json")
    value["context"]["camera_clock_mapping"] = "camera"
    value["context"]["ego"].update(clock="gps", clock_mapping="pose")
    value["clock_mappings"] = {
        name: {
            "kind": "paired_values",
            "source_clock": source,
            "target_clock": destination,
            "source_timestamps_ns": [0, 100],
            "target_timestamps_ns": [10, 110],
        }
        for name, source, destination in (("camera", "camera_pts", "ptp"), ("pose", "gps", target))
    }
    if target == "utc":
        with pytest.raises(ValidationError, match="target clock"):
            ResolvedConfig.resolve_data(value)
    else:
        ResolvedConfig.resolve_data(value)


@pytest.mark.parametrize("sensor", ["camera", "ego"])
def test_context_fields_reject_negative_tolerances(config: ResolvedConfig, sensor: str) -> None:
    """Both concrete CoC tolerance fields retain the shared validation."""
    value = config.model_dump()
    if sensor == "camera":
        value["context"]["camera_max_delta_s"] = -1
    else:
        value["context"]["ego"]["max_delta_s"] = -1
    with pytest.raises(ValidationError, match="max_delta_s"):
        ResolvedConfig.resolve_data(value)


def test_prior_rendered_config_remains_supported(config: ResolvedConfig) -> None:
    """Saved CoC configurations keep their original clock fields and acquire defaults."""
    value = config.model_dump(mode="json")
    value["context"].pop("camera_max_delta_s")
    value["context"]["ego"].pop("max_delta_s")
    assert ResolvedConfig.resolve_data(value) == config
