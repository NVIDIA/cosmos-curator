# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for data-integrity config resolution."""

import json
import pathlib
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from cosmos_curator.core.sensors.data_integrity.instruments import DEFAULT_THRESHOLDS, MAX_PERCENT
from cosmos_curator.next.core.config import apply_dotted_overrides
from cosmos_curator.next.recipes.data_integrity import config
from cosmos_curator.next.utils.uris import normalize_location


def _config_data(**overrides: Any) -> dict[str, Any]:  # noqa: ANN401 -- test builder, one block per key
    """Build the smallest config a test can vary one block of."""
    data: dict[str, Any] = {
        "schema_version": 1,
        "kind": "data-integrity",
        "input": {"sessions": ["/data/clips/one"]},
        "output": {"store_root": "/data/di-store"},
    }
    data.update(overrides)
    return data


def test_the_template_is_a_valid_config() -> None:
    """``pipeline template`` output must be runnable after editing, not just readable."""
    resolved = config.resolve_config_data(config.config_template())

    assert resolved.kind == config.KIND_NAME
    assert resolved.input.sessions


def test_the_template_shows_every_setting() -> None:
    """Nulls are rendered rather than dropped, so the template documents what can be set."""
    template = config.config_template()

    assert template["input"]["session_list_uri"] is None
    assert template["checks"]["expected_hz"] is None
    assert set(template["checks"]["thresholds"]) == {
        "max_strict_violations",
        "max_rate_deviation_percent",
        "max_gaps",
        "max_jitter_percent",
        "allow_frame_reordering",
        # Session-grain, and settable here for the same reason the rest are: a pipeline
        # run judges sessions too, so the policy it applies to them has to be stateable.
        "max_sensor_spread_ns",
        "max_non_overlap_percent",
    }
    assert template["execution"]["s3_profile_name"] is None
    assert yaml.safe_load(config.config_template_yaml()) == template


def test_the_template_leaves_gps_off_and_shows_how_to_turn_it_on() -> None:
    """A template filled in with only sessions must stay camera-only, or every camera-only session errors."""
    assert config.config_template()["gps"] is None
    assert "gps: {globs: [recorder-*/gps.mcap]}" in config.config_template_yaml()


def test_the_template_comment_turns_gps_on_from_the_command_line() -> None:
    """The override the template comment shows has to work on the template it ships in."""
    override = "gps={globs: [recorder-*/gps.mcap]}"
    assert f"--set '{override}'" in config.config_template_yaml()
    data = config.config_template()

    apply_dotted_overrides(data, [override])

    resolved = config.ResolvedDataIntegrityConfig.model_validate(data)
    assert resolved.gps is not None
    assert resolved.gps.globs == ("recorder-*/gps.mcap",)


def test_gps_is_off_unless_configured() -> None:
    """A config without the block checks cameras only, as before."""
    assert config.resolve_config_data(_config_data()).gps is None


def test_a_gps_block_resolves_with_its_defaults() -> None:
    """Only the globs are required; topic and rate default to the fleet's recordings."""
    resolved = config.resolve_config_data(_config_data(gps={"globs": ["recorder-*/gps.mcap"]}))

    assert resolved.gps == config.GpsConfig(globs=("recorder-*/gps.mcap",), topic="/gps", expected_hz=1.0)


@pytest.mark.parametrize(
    "gps",
    [
        {},
        {"globs": []},
        {"globs": [" "]},
        {"globs": ["gps.mcap"], "expected_hz": 0},
        {"globs": ["gps.mcap"], "topic": ""},
        {"globs": ["gps.mcap"], "unknown": 1},
    ],
)
def test_an_unusable_gps_block_is_rejected(gps: dict[str, Any]) -> None:
    """A block that could find or judge nothing is refused at load, not mid-run."""
    with pytest.raises(ValidationError):
        config.resolve_config_data(_config_data(gps=gps))


def test_thresholds_default_to_the_kernel_policy() -> None:
    """An omitted ``thresholds`` block must mean the same policy the CLIs apply."""
    resolved = config.resolve_config_data(_config_data())

    assert resolved.checks.thresholds.to_thresholds() == DEFAULT_THRESHOLDS


def test_a_non_overlap_share_above_a_hundred_percent_is_rejected() -> None:
    """The one threshold with a ceiling: a share of a session cannot exceed all of it.

    So a limit above 100 describes no session that exists, and asking for one is a
    typo rather than a laxer policy -- 100 already tolerates everything. The config is
    the surface that enforces it, off ``MAX_PERCENT``: ``Thresholds`` validates nothing
    and takes whatever it is handed.
    """
    assert config.resolve_config_data(
        _config_data(checks={"thresholds": {"max_non_overlap_percent": 100.0}})
    ).checks.thresholds.max_non_overlap_percent == pytest.approx(MAX_PERCENT)

    with pytest.raises(ValidationError, match="less than or equal to 100"):
        config.resolve_config_data(_config_data(checks={"thresholds": {"max_non_overlap_percent": 101}}))


def test_a_negative_sensor_spread_limit_is_rejected() -> None:
    """The other session threshold has a floor rather than a ceiling: a spread is a distance.

    Zero is a real policy -- a rig that claims perfect synchronisation -- so the bound
    is ``ge``, not ``gt``.
    """
    resolved = config.resolve_config_data(_config_data(checks={"thresholds": {"max_sensor_spread_ns": 0}}))
    assert resolved.checks.thresholds.max_sensor_spread_ns == 0

    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        config.resolve_config_data(_config_data(checks={"thresholds": {"max_sensor_spread_ns": -1}}))


def test_dotted_overrides_apply_before_validation() -> None:
    """``--set`` values are validated like any other input rather than trusted."""
    resolved = config.resolve_config_data(
        _config_data(),
        overrides=["checks.expected_hz=30", "execution.session_concurrency=4"],
    )

    assert resolved.checks.expected_hz == 30.0
    assert resolved.execution.session_concurrency == 4

    with pytest.raises(ValidationError):
        config.resolve_config_data(_config_data(), overrides=["execution.session_concurrency=0"])


def test_an_empty_input_block_is_rejected() -> None:
    """No input form at all would run over nothing, which is a mistake, not a result."""
    with pytest.raises(ValidationError, match="at least one of"):
        config.resolve_config_data(_config_data(input={}))


@pytest.mark.parametrize(
    "input_block",
    [
        {"sessions": ["/data/clips/one"]},
        {"session_list_uri": "/data/sessions.txt"},
        {"session_roots": ["/data/clips"]},
        {"sessions": ["/data/clips/one"], "session_roots": ["/data/other"]},
    ],
)
def test_any_combination_of_input_forms_is_accepted(input_block: dict[str, Any]) -> None:
    """The three forms are combinable: a root plus a few extra sessions is normal."""
    assert config.resolve_config_data(_config_data(input=input_block)).input is not None


def test_an_azure_store_root_is_rejected() -> None:
    """``get_lance_storage_options`` cannot authenticate an az:// store, so refuse it here."""
    with pytest.raises(ValidationError, match="az://"):
        config.resolve_config_data(_config_data(output={"store_root": "az://container/di-store"}))


def test_an_unknown_store_scheme_is_rejected() -> None:
    """Anything else with a scheme would become a local directory named after the URI."""
    with pytest.raises(ValidationError, match="unsupported"):
        config.resolve_config_data(_config_data(output={"store_root": "gs://bucket/di-store"}))


def test_a_bucketless_s3_store_root_is_rejected() -> None:
    """``s3://`` alone fails far deeper, where the message belongs to Lance rather than us."""
    with pytest.raises(ValidationError, match="names no bucket"):
        config.resolve_config_data(_config_data(output={"store_root": "s3://"}))


def test_a_local_store_root_keeps_its_home_expansion() -> None:
    """``~`` is expanded once, here, so every writer downstream sees one path."""
    resolved = config.resolve_config_data(_config_data(output={"store_root": "~/di-store"}))

    assert resolved.output.store_root == str(pathlib.Path("~/di-store").expanduser())


def test_an_s3_store_root_is_left_verbatim() -> None:
    """An object key is opaque: normalizing it would rename the store."""
    resolved = config.resolve_config_data(_config_data(output={"store_root": "s3://bucket/di-store/"}))

    assert resolved.output.store_root == "s3://bucket/di-store/"


@pytest.mark.parametrize("output_block", [None, {}, {"store_root": None}])
def test_a_config_may_name_no_store_at_all(output_block: dict[str, Any] | None) -> None:
    """The Ray-free ``di`` tool reports without persisting, which is what keeps it Ray-free.

    ``store_cli.persist_run`` defers its ``lance`` / ``pyarrow`` import, so a run that
    asked for no store never loads either -- and the ``di`` environment does not ship
    them. Accepted at the model level for every caller because both executors share one
    ``kind``, leaving no discriminator a field validator could key on; a pipeline run is
    held to a non-null root by ``require_store_root`` instead.
    """
    data = _config_data() if output_block is None else _config_data(output=output_block)
    if output_block is None:
        del data["output"]

    assert config.resolve_config_data(data).output.store_root is None


def test_a_pipeline_run_is_refused_a_config_with_no_store() -> None:
    """A pipeline run's committed rows are its whole output, so a null root measures for nothing."""
    resolved = config.resolve_config_data(_config_data(output={"store_root": None}))
    with pytest.raises(ValueError, match=r"output\.store_root is required"):
        config.require_store_root(resolved)

    with_store = config.resolve_config_data(_config_data(output={"store_root": "/data/di-store"}))
    assert config.require_store_root(with_store) == "/data/di-store"


def test_stream_concurrency_is_serial_by_default() -> None:
    """The second concurrency axis: streams within one session, as opposed to sessions.

    Defaulted to 1 because the Ray path parallelises across sessions instead -- a session
    is its unit of work -- so raising it there would oversubscribe a worker. The
    single-session tool has no sessions to spread over and is where it gets raised.
    """
    assert config.resolve_config_data(_config_data()).execution.stream_concurrency == 1

    resolved = config.resolve_config_data(_config_data(), overrides=["execution.stream_concurrency=8"])
    assert resolved.execution.stream_concurrency == 8

    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        config.resolve_config_data(_config_data(), overrides=["execution.stream_concurrency=0"])


def test_no_mp4_index_is_the_default() -> None:
    """Reading from an index is opt-in, so a config that says nothing gets the old behaviour."""
    assert config.resolve_config_data(_config_data()).input.mp4_index_uri is None


def test_an_mp4_index_is_normalized_the_way_mp4_index_normalizes_its_output() -> None:
    """The two recipes have to arrive at one spelling or the lookup silently misses."""
    resolved = config.resolve_config_data(_config_data(input={"sessions": ["/data/clips/one"]}))
    assert resolved.input.mp4_index_uri is None

    named = config.resolve_config_data(
        _config_data(input={"sessions": ["/data/clips/one"], "mp4_index_uri": "~/di_index/smoke/manifest.lance"})
    )

    assert named.input.mp4_index_uri == normalize_location("~/di_index/smoke/manifest.lance")


def test_an_s3_mp4_index_survives_resolution() -> None:
    """The shared case: an index built once and read by every machine checking the corpus."""
    resolved = config.resolve_config_data(
        _config_data(input={"sessions": ["/data/clips/one"], "mp4_index_uri": "s3://bucket/mp4-index/manifest.lance"})
    )

    assert resolved.input.mp4_index_uri == "s3://bucket/mp4-index/manifest.lance"


def test_the_old_index_manifest_uri_name_is_rejected_rather_than_ignored() -> None:
    """The rename must not read as "no index configured", which would quietly scan every video."""
    with pytest.raises(ValidationError, match="index_manifest_uri"):
        config.resolve_config_data(
            _config_data(
                input={"sessions": ["/data/clips/one"], "index_manifest_uri": "s3://bucket/mp4-index/manifest.lance"}
            )
        )


def test_stream_globs_reach_the_resolved_input_as_a_tuple() -> None:
    """A YAML list becomes the tuple discovery takes, so the filter survives resolution."""
    resolved = config.resolve_config_data(
        _config_data(input={"sessions": ["/data/clips/one"], "stream_globs": ["recorder-*/*"]})
    )

    assert resolved.input.stream_globs == ("recorder-*/*",)


def test_a_blank_stream_glob_is_rejected() -> None:
    """An empty pattern matches nothing, so it would silently empty every session."""
    with pytest.raises(ValidationError, match="non-empty"):
        config.resolve_config_data(_config_data(input={"sessions": ["/data/clips/one"], "stream_globs": [" "]}))


def test_the_no_progress_window_defaults_well_past_rays_own() -> None:
    """Ray's 30 minutes reads a session measuring a multi-gigabyte stream as a wedged one."""
    assert config.resolve_config_data(_config_data()).execution.no_progress_timeout_s == 2 * 60 * 60


@pytest.mark.parametrize("timeout_s", [7200 * 4, -1])
def test_the_no_progress_window_can_be_widened_or_disabled(timeout_s: float) -> None:
    """Neither the stream count nor the stream size is bounded, so the default cannot fit everyone."""
    resolved = config.resolve_config_data(_config_data(execution={"no_progress_timeout_s": timeout_s}))

    assert resolved.execution.no_progress_timeout_s == timeout_s


@pytest.mark.parametrize("timeout_s", [0, -2])
def test_a_no_progress_window_no_session_could_meet_is_rejected(timeout_s: float) -> None:
    """``-1`` is Ray's spelling of off; other non-positive values would fail the first task."""
    with pytest.raises(ValidationError, match="no_progress_timeout_s"):
        config.resolve_config_data(_config_data(execution={"no_progress_timeout_s": timeout_s}))


def test_a_deeper_session_depth_is_rejected() -> None:
    """Only immediate children are supported today, and silently ignoring depth would lie."""
    with pytest.raises(ValidationError):
        config.resolve_config_data(_config_data(input={"session_roots": ["/data/clips"], "session_depth": 2}))


def test_an_unknown_key_is_rejected() -> None:
    """``extra="forbid"`` turns a typo'd knob into an error instead of a silent default."""
    with pytest.raises(ValidationError):
        config.resolve_config_data(_config_data(execution={"stream_concurency": 4}))


def test_the_underscored_kind_is_not_this_recipe() -> None:
    """``data_integrity`` is not a spelling of ``data-integrity``; it is not a kind at all."""
    with pytest.raises(ValidationError):
        config.resolve_config_data(_config_data(kind="data_integrity"))


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
def test_a_config_file_resolves_from_either_format(tmp_path: pathlib.Path, suffix: str) -> None:
    """Both spellings a caller might hand ``pipeline validate`` load the same way."""
    path = tmp_path / f"config{suffix}"
    data = _config_data()
    path.write_text(yaml.safe_dump(data) if suffix == ".yaml" else json.dumps(data))

    assert config.resolve_config(path).output.store_root == "/data/di-store"


def test_a_missing_config_file_is_reported_as_missing(tmp_path: pathlib.Path) -> None:
    """The runtime turns this into exit 2; a bare KeyError would not say why."""
    with pytest.raises(FileNotFoundError):
        config.resolve_config(tmp_path / "absent.yaml")


def test_the_schema_and_render_helpers_round_trip() -> None:
    """``pipeline schema`` and ``pipeline render`` both emit parseable JSON."""
    schema = json.loads(config.config_schema_json())
    rendered = json.loads(config.resolved_config_to_json(config.resolve_config_data(_config_data())))

    assert schema["title"] == "ResolvedDataIntegrityConfig"
    assert rendered["kind"] == config.KIND_NAME
    assert rendered["execution"]["azure_profile_name"] == "default"


def test_the_template_payload_names_the_input_alternatives() -> None:
    """An agent reading the payload should see that the input forms are alternatives."""
    payload = config.config_template_payload()
    paths = [field["path"] for field in payload["required_fields"]]

    assert payload["kind"] == config.KIND_NAME
    assert "input.sessions|input.session_list_uri|input.session_roots" in paths


def test_streams_are_measured_on_the_recorders_eof_clock_by_default() -> None:
    """The same default as ``multimodal-split``: a camera without EOF is an error until a run opts out."""
    resolved = config.resolve_config_data(_config_data())

    assert resolved.checks.camera_alignment_fields == ("eof_ns",)
    assert config.config_template()["checks"]["camera_alignment_fields"] == ["eof_ns"]


def test_a_clock_preference_is_kept_in_the_order_written() -> None:
    """Order is the preference: the first field a stream can supply is the one it is measured on."""
    resolved = config.resolve_config_data(
        _config_data(checks={"camera_alignment_fields": ["eof_ns", "sof_ns", "edited_pts_ns"]})
    )

    assert resolved.checks.camera_alignment_fields == ("eof_ns", "sof_ns", "edited_pts_ns")


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param([], id="empty"),
        pytest.param(["dts_ns"], id="dts-is-not-a-timing-clock"),
        pytest.param(["capture_ns"], id="unknown"),
        pytest.param(["eof_ns", "eof_ns"], id="repeated"),
    ],
)
def test_an_unusable_clock_preference_is_refused_at_load(fields: list[str]) -> None:
    """Refused before a run starts, rather than as an error on every stream it measures."""
    with pytest.raises(ValidationError, match="camera_alignment_fields"):
        config.resolve_config_data(_config_data(checks={"camera_alignment_fields": fields}))
