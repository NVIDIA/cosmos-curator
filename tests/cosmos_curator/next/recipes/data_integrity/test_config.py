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

import pathlib
from typing import Any

import pytest
from pydantic import ValidationError

from cosmos_curator.next.recipes.data_integrity.config import (
    DataIntegrityPipelineConfig,
    McapContainerConfig,
    Mp4ContainerConfig,
    ResolvedDataIntegrityConfig,
)
from cosmos_curator.next.recipes.data_integrity.pipeline_kind import PIPELINE_KIND
from cosmos_curator.next.utils.uris import normalize_location
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data_integrity.instruments import (
    DEFAULT_THRESHOLDS,
    INSTRUMENTS,
    MAX_PERCENT,
    SESSION_INSTRUMENTS,
    instrument,
)
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import (
    CAMERA_INSTRUMENTS,
    GPS_METRICS,
    GPS_POSITION_METRICS,
    declared_checks,
)


def _config_data(**overrides: Any) -> dict[str, Any]:  # noqa: ANN401 -- test builder, one block per key
    """Build the smallest config a test can vary one block of: cameras and GPS, every metric declared."""
    data: dict[str, Any] = {
        "schema_version": 2,
        "kind": "data-integrity",
        "input": {"sessions": ["/data/clips/one"]},
        "output": {"store_root": "/data/di-store"},
        **declared_checks(gps_glob="recorder-*/gps.mcap"),
    }
    data.update(overrides)
    return data


def _resolve(data: dict[str, Any]) -> ResolvedDataIntegrityConfig:
    return ResolvedDataIntegrityConfig.resolve_data(data)


def _refused(data: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _resolve(data)


def test_the_template_resolves() -> None:
    """The template is a complete v2 config."""
    resolved = ResolvedDataIntegrityConfig.model_validate(PIPELINE_KIND.template_config())
    assert set(resolved.sensors) == {"front_camera", "rear_camera", "gps"}


def test_the_example_config_declares_one_sensor_per_file_and_topic() -> None:
    """``examples/data-integrity.yaml`` resolves: a sensor per file or topic, GPS positions, spread in two groups."""
    example = pathlib.Path(__file__).parents[5] / "examples" / "data-integrity.yaml"
    resolved = DataIntegrityPipelineConfig.resolve(example)

    for camera in ("front_camera", "rear_camera"):
        assert [spec.name for spec in resolved.stream_specs(camera)] == [spec.name for spec in CAMERA_INSTRUMENTS]
    gps_metrics = [spec.name for spec in INSTRUMENTS if spec.accepts(GpsData)]
    assert [spec.name for spec in resolved.stream_specs("gps")] == gps_metrics
    assert [spec.name for spec in resolved.stream_specs("gps_raw")] == GPS_METRICS
    assert resolved.sensors["gps"].source == resolved.sensors["gps_raw"].source
    camera_sync, rig_sync = resolved.cross_sensor_groups()
    assert camera_sync.sensors == ("front_camera", "rear_camera")
    assert [spec.name for spec in camera_sync.specs] == [spec.name for spec in SESSION_INSTRUMENTS]
    assert rig_sync.sensors == ("front_camera", "rear_camera", "gps")
    assert [spec.name for spec in rig_sync.specs] == [SESSION_INSTRUMENTS[0].name]


def test_a_v1_config_is_refused() -> None:
    """A hard break: the declared form replaces the implicit one."""
    _refused(_config_data(schema_version=1), "schema_version")


def test_a_config_must_declare_its_sources_sensors_and_metrics() -> None:
    """Nothing runs unless it is declared."""
    for block in ("sources", "sensors", "metrics"):
        data = _config_data()
        del data[block]
        _refused(data, block)


def test_each_sensor_gets_its_own_container_options() -> None:
    """``kind`` picks the container model, so ``topic`` exists only for MCAP."""
    resolved = _resolve(_config_data())

    assert resolved.sensors["gps"].container == McapContainerConfig(kind="mcap", topic="/gps")
    camera = resolved.sensors["camera"].container
    assert isinstance(camera, Mp4ContainerConfig)
    assert camera.timestamp_fields == ("eof_ns", "edited_pts_ns")


def test_a_camera_is_measured_on_the_recorders_eof_clock_by_default() -> None:
    """The same default as ``multimodal-split``."""
    indexed = Mp4ContainerConfig(kind="mp4", index_uri="s3://bucket/mp4-index/manifest.lance")
    assert indexed.timestamp_fields == ("eof_ns",)


def test_an_unindexed_camera_must_list_a_clock_the_video_supplies() -> None:
    """EOF/SOF/MOE exist only in an index, so without one every stream would fail."""
    with pytest.raises(ValidationError, match=r"need container\.index_uri"):
        Mp4ContainerConfig(kind="mp4")
    with pytest.raises(ValidationError, match=r"need container\.index_uri"):
        Mp4ContainerConfig(kind="mp4", timestamp_fields=("eof_ns", "sof_ns"))

    assert Mp4ContainerConfig(kind="mp4", timestamp_fields=("eof_ns", "edited_pts_ns")).index_uri is None


@pytest.mark.parametrize(
    ("container", "match"),
    [
        ({"kind": "mp4", "topic": "/gps"}, "topic"),
        ({"kind": "rosbag"}, "kind"),
        ({"kind": "mcap"}, "topic"),
    ],
)
def test_a_container_option_another_kind_owns_is_refused(container: dict[str, Any], match: str) -> None:
    """An option for another kind, or an unknown kind, is refused at load."""
    data = _config_data()
    data["sensors"]["camera"]["container"] = container
    _refused(data, match)


def test_a_sensor_read_from_the_wrong_container_is_refused() -> None:
    """A GPS sensor is an MCAP topic."""
    data = _config_data()
    data["sensors"]["gps"]["container"] = {"kind": "mp4", "timestamp_fields": ["edited_pts_ns"]}
    _refused(data, "mcap container")


def test_imu_sensors_are_refused_until_they_can_be_read() -> None:
    """Declared in the schema, refused at load rather than mid-run."""
    data = _config_data()
    data["sensors"]["gps"]["type"] = "imu"
    _refused(data, "imu sensors are not supported yet")


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        pytest.param([], "timestamp_fields", id="empty"),
        pytest.param(["dts_ns"], "timestamp_fields", id="dts-is-not-a-timing-clock"),
        pytest.param(["eof_ns", "eof_ns"], "more than once", id="repeated"),
    ],
)
def test_an_unusable_clock_preference_is_refused_at_load(fields: list[str], match: str) -> None:
    """Refused before a run starts, rather than as an error on every stream it measures."""
    data = _config_data()
    data["sensors"]["camera"]["container"]["timestamp_fields"] = fields
    _refused(data, match)


def test_an_mp4_index_is_normalized_the_way_mp4_index_normalizes_its_output() -> None:
    """The two recipes have to arrive at one spelling or the lookup silently misses."""
    resolved = _resolve(_config_data(**declared_checks(index_uri="~/di_index/smoke/manifest.lance")))

    assert resolved.index_uris() == (normalize_location("~/di_index/smoke/manifest.lance"),)


def test_sensors_sharing_an_index_open_it_once() -> None:
    """Index URIs are deduplicated across sensors."""
    data = _config_data(**declared_checks(index_uri="s3://bucket/mp4-index/manifest.lance"))
    data["sensors"]["rear"] = {**data["sensors"]["camera"]}
    data["metrics"]["rear_timing"] = {"sensor": "rear", "metrics": ["rate"]}
    assert _resolve(data).index_uris() == ("s3://bucket/mp4-index/manifest.lance",)


def test_unknown_references_are_refused() -> None:
    """A sensor's source and a group's sensors must be declared."""
    data = _config_data()
    data["sensors"]["camera"]["source"] = "nowhere"
    _refused(data, "unknown source 'nowhere'")

    data = _config_data()
    data["metrics"]["rig"]["sensors"] = ["camera", "lidar"]
    _refused(data, "unknown sensor 'lidar'")


def test_a_sensor_no_group_measures_is_refused() -> None:
    """A declared sensor is read in every session, so one nothing measures is a config mistake."""
    data = _config_data()
    del data["metrics"]["gps_timing"]
    _refused(data, "sensor 'gps' is declared but no metric group measures it")


def test_rate_metrics_on_mcap_need_an_expected_rate() -> None:
    """MCAP declares no nominal rate, so rate, gap and jitter would always be skipped."""
    data = _config_data()
    data["sensors"]["gps"]["expected_hz"] = None
    _refused(data, "'rate' needs an expected rate, but sensor 'gps' sets no expected_hz")

    data["metrics"]["gps_timing"]["metrics"] = ["timestamp_ordering"]
    assert _resolve(data).sensors["gps"].expected_hz is None


def _rig_with_gps(data: dict[str, Any]) -> dict[str, Any]:
    data["metrics"]["rig"]["sensors"] = ["camera", "gps"]
    return data


def test_sensors_are_compared_only_on_a_clock_they_declare() -> None:
    """Two sensors are never assumed to share a clock."""
    assert _resolve(_config_data()).sensor_clock("gps") == "gps"

    _refused(_rig_with_gps(_config_data()), "compares sensor 'gps', which declares no clock")

    data = _rig_with_gps(_config_data())
    data["sensors"]["gps"]["clock"] = "gps"
    _refused(data, "compares sensors on different clocks")

    data["sensors"]["gps"]["clock"] = "vehicle"
    assert _resolve(data).sensor_clock("gps") == "vehicle"


def test_one_sensors_files_are_compared_only_on_a_declared_clock() -> None:
    """A glob matching several videos does not put them on one clock by naming them ``camera``."""
    data = _config_data()
    data["sensors"]["camera"]["clock"] = None
    _refused(data, "compares sensor 'camera', which declares no clock")


def test_a_clock_mapping_joins_two_clocks() -> None:
    """A mapping from one sensor's clock onto the other's lets a group compare them."""
    data = _rig_with_gps(_config_data())
    data["sensors"]["camera"]["clock"] = "vehicle"
    data["sensors"]["gps"]["clock"] = "gps"
    data["sensors"]["gps"]["clock_mapping"] = "gps_to_vehicle"
    data["clock_mappings"] = {
        "gps_to_vehicle": {
            "kind": "paired_values",
            "source_clock": "gps",
            "target_clock": "vehicle",
            "source_timestamps_ns": [0, 100],
            "target_timestamps_ns": [5, 105],
        }
    }

    plan = _resolve(data).metric_plan()

    assert set(plan.clock_mappings) == {"gps"}
    assert plan.clock_mappings["gps"].target_clock == "vehicle"


def test_a_clock_mapping_must_start_on_its_sensors_clock() -> None:
    """A mapping from the wrong clock, or one never declared, is refused at load."""
    data = _config_data()
    data["sensors"]["gps"]["clock_mapping"] = "missing"
    _refused(data, "Unknown or cyclic clock mapping")

    data["clock_mappings"] = {
        "missing": {
            "kind": "paired_values",
            "source_clock": "utc",
            "target_clock": "camera",
            "source_timestamps_ns": [0, 100],
            "target_timestamps_ns": [5, 105],
        }
    }
    _refused(data, "does not match sensor 'gps' clock 'gps'")


def test_an_unknown_metric_is_refused() -> None:
    """Named with the known metrics, so a typo is fixable from the message."""
    data = _config_data()
    data["metrics"]["camera_timing"]["metrics"] = ["timestamp_order"]
    _refused(data, "unknown metric 'timestamp_order'")


def test_a_metric_declared_under_the_wrong_key_is_refused() -> None:
    """Per-stream metrics take one ``sensor``; cross-sensor ones take ``sensors``."""
    data = _config_data()
    data["metrics"]["camera_timing"]["metrics"] = ["multi_sensor_spread"]
    _refused(data, "declare it under 'sensors'")

    data = _config_data()
    data["metrics"]["rig"]["metrics"] = ["rate"]
    _refused(data, "declare it under 'sensor'")


def test_a_group_names_exactly_one_subject() -> None:
    """``sensor`` and ``sensors`` are exclusive."""
    data = _config_data()
    data["metrics"]["rig"]["sensor"] = "camera"
    _refused(data, "exactly one of")


def test_a_metric_that_cannot_read_the_sensors_data_is_refused() -> None:
    """Frame reordering reads camera batches; GPS yields GpsData."""
    data = _config_data()
    data["metrics"]["gps_timing"]["metrics"] = ["frame_reordering_present"]
    _refused(data, "reads CameraData batches, but sensor 'gps' yields GpsData")


@pytest.mark.parametrize("metric", ["gps_invalid_position", "gps_max_speed"])
def test_a_gps_position_metric_is_refused_on_a_camera(metric: str) -> None:
    """The position metrics read GPS batches; a camera yields CameraData."""
    data = _config_data()
    data["metrics"]["camera_timing"]["metrics"] = [metric]
    _refused(data, "reads GpsData batches, but sensor 'camera' yields CameraData")


def test_the_gps_position_limits_reach_the_kernel_policy() -> None:
    """Both limits are stated in the thresholds block and judged by the kernel."""
    resolved = ResolvedDataIntegrityConfig.resolve_data(
        _config_data(checks={"thresholds": {"max_invalid_position_percent": 2.5, "max_gps_speed_m_s": 45.0}})
    )

    thresholds = resolved.checks.thresholds.to_thresholds()
    assert (thresholds.max_invalid_position_percent, thresholds.max_gps_speed_m_s) == (2.5, 45.0)


def test_an_invalid_position_limit_above_a_hundred_percent_is_refused() -> None:
    """A share cannot exceed 100, so a larger limit is a mistake rather than a looser policy."""
    with pytest.raises(ValidationError, match="less than or equal to 100"):
        ResolvedDataIntegrityConfig.resolve_data(
            _config_data(checks={"thresholds": {"max_invalid_position_percent": 101}})
        )


def test_a_negative_gps_speed_limit_is_refused() -> None:
    """No speed is below zero, so a negative limit would fail every recording."""
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(checks={"thresholds": {"max_gps_speed_m_s": -1}}))


@pytest.mark.parametrize(
    "thresholds",
    [{"max_invalid_position_percent": -1}, {"max_gps_speed_m_s": float("inf")}, {"max_gps_speed_m_s": float("nan")}],
    ids=["negative_share", "infinite_speed", "nan_speed"],
)
def test_a_gps_limit_that_is_not_a_usable_number_is_refused(thresholds: dict[str, float]) -> None:
    """A negative share or a non-finite speed limit judges nothing meaningfully."""
    with pytest.raises(ValidationError):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(checks={"thresholds": thresholds}))


def test_the_gps_position_metrics_need_no_expected_rate() -> None:
    """A GPS sensor with no declared rate can still have its positions checked."""
    data = _config_data(**declared_checks(gps_glob="recorder-*/gps.mcap", gps_metrics=GPS_POSITION_METRICS))
    data["sensors"]["gps"]["expected_hz"] = None

    resolved = _resolve(data)

    assert [spec.name for spec in resolved.stream_specs("gps")] == list(GPS_POSITION_METRICS)


def test_the_template_declares_the_gps_position_metrics() -> None:
    """A config started from the template checks GPS positions without the user adding them."""
    resolved = ResolvedDataIntegrityConfig.model_validate(PIPELINE_KIND.template_config())

    assert {"gps_invalid_position", "gps_max_speed"} <= {spec.name for spec in resolved.stream_specs("gps")}


def test_a_metric_is_declared_once_per_sensor() -> None:
    """The store keys a sensor's rows by metric, so a repeat would overwrite itself."""
    data = _config_data()
    data["metrics"]["again"] = {"sensor": "camera", "metrics": ["rate"]}
    _refused(data, "declared more than once for sensor 'camera'")


def test_a_cross_sensor_metric_can_run_in_several_groups() -> None:
    """The store keys cross-sensor rows by group too, so a cameras-only check can sit beside a rig check."""
    data = _config_data()
    data["sensors"]["gps"]["clock"] = "vehicle"
    data["metrics"]["rig_with_gps"] = {"sensors": ["camera", "gps"], "metrics": ["multi_sensor_spread"]}

    groups = _resolve(data).cross_sensor_groups()

    assert [(group.name, group.sensors) for group in groups] == [
        ("rig", ("camera",)),
        ("rig_with_gps", ("camera", "gps")),
    ]


def test_the_plan_carries_each_sensors_declared_type() -> None:
    """A GPS sensor is measured as GPS, never as a defaulted camera."""
    plan = _resolve(_config_data()).metric_plan()
    assert {name: metrics.sensor_type for name, metrics in plan.sensors.items()} == {"camera": "camera", "gps": "gps"}


def test_session_attempts_replaces_stream_attempts() -> None:
    """Retries are per session now, since one attempt reopens every source."""
    data = _config_data(execution={"session_attempts": 5})
    assert _resolve(data).execution.session_attempts == 5
    _refused(_config_data(execution={"stream_attempts": 5}), "stream_attempts")
    _refused(_config_data(execution={"session_attempts": 0}), "session_attempts")


def test_a_source_glob_promises_one_file_per_session() -> None:
    """The schema tells authors a source resolves to exactly one file."""
    description = ResolvedDataIntegrityConfig.model_json_schema()["$defs"]["SourceConfig"]["properties"]["glob"][
        "description"
    ]
    assert "exactly one file per session" in description


def test_declared_metrics_resolve_in_declaration_order() -> None:
    """Report order is declaration order, and only declared metrics run."""
    data = _config_data()
    data["metrics"]["gps_timing"]["metrics"] = ["rate", "timestamp_ordering"]
    resolved = _resolve(data)

    assert resolved.stream_specs("gps") == (instrument("rate"), instrument("timestamp_ordering"))
    (group,) = resolved.cross_sensor_groups()
    assert (group.name, group.sensors) == ("rig", ("camera",))


@pytest.mark.parametrize("source", [{"glob": []}, {"glob": [" "]}, {"glob": ["a"], "exclude_glob": [""]}])
def test_an_unusable_source_is_refused(source: dict[str, Any]) -> None:
    """A source that matches nothing by construction is refused at load."""
    data = _config_data()
    data["sources"]["cameras"] = source
    with pytest.raises(ValidationError):
        _resolve(data)


def test_thresholds_default_to_the_kernel_policy() -> None:
    """An omitted ``thresholds`` block must mean the same policy the CLIs apply."""
    resolved = ResolvedDataIntegrityConfig.resolve_data(_config_data())

    assert resolved.checks.thresholds.to_thresholds() == DEFAULT_THRESHOLDS


def test_a_non_overlap_share_above_a_hundred_percent_is_rejected() -> None:
    """The one threshold with a ceiling: a share of a session cannot exceed all of it.

    So a limit above 100 describes no session that exists, and asking for one is a
    typo rather than a laxer policy -- 100 already tolerates everything. The config is
    the surface that enforces it, off ``MAX_PERCENT``: ``Thresholds`` validates nothing
    and takes whatever it is handed.
    """
    assert ResolvedDataIntegrityConfig.resolve_data(
        _config_data(checks={"thresholds": {"max_non_overlap_percent": 100.0}})
    ).checks.thresholds.max_non_overlap_percent == pytest.approx(MAX_PERCENT)

    with pytest.raises(ValidationError, match="less than or equal to 100"):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(checks={"thresholds": {"max_non_overlap_percent": 101}}))


def test_a_negative_sensor_spread_limit_is_rejected() -> None:
    """The other session threshold has a floor rather than a ceiling: a spread is a distance.

    Zero is a real policy -- a rig that claims perfect synchronisation -- so the bound
    is ``ge``, not ``gt``.
    """
    resolved = ResolvedDataIntegrityConfig.resolve_data(
        _config_data(checks={"thresholds": {"max_sensor_spread_ns": 0}})
    )
    assert resolved.checks.thresholds.max_sensor_spread_ns == 0

    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(checks={"thresholds": {"max_sensor_spread_ns": -1}}))


def test_dotted_overrides_apply_before_validation() -> None:
    """``--set`` values are validated like any other input rather than trusted."""
    resolved = ResolvedDataIntegrityConfig.resolve_data(
        _config_data(),
        overrides=["sensors.camera.expected_hz=30", "execution.session_concurrency=4"],
    )

    assert resolved.sensors["camera"].expected_hz == 30.0
    assert resolved.execution.session_concurrency == 4

    with pytest.raises(ValidationError):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(), overrides=["execution.session_concurrency=0"])


def test_an_empty_input_block_is_rejected() -> None:
    """No input form at all would run over nothing, which is a mistake, not a result."""
    with pytest.raises(ValidationError, match="at least one of"):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(input={}))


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
    assert ResolvedDataIntegrityConfig.resolve_data(_config_data(input=input_block)).input is not None


def test_an_azure_store_root_is_rejected() -> None:
    """``get_lance_storage_options`` cannot authenticate an az:// store, so refuse it here."""
    with pytest.raises(ValidationError, match="az://"):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(output={"store_root": "az://container/di-store"}))


def test_an_unknown_store_scheme_is_rejected() -> None:
    """Anything else with a scheme would become a local directory named after the URI."""
    with pytest.raises(ValidationError, match="unsupported"):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(output={"store_root": "gs://bucket/di-store"}))


def test_a_bucketless_s3_store_root_is_rejected() -> None:
    """``s3://`` alone fails far deeper, where the message belongs to Lance rather than us."""
    with pytest.raises(ValidationError, match="names no bucket"):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(output={"store_root": "s3://"}))


def test_a_local_store_root_keeps_its_home_expansion() -> None:
    """``~`` is expanded once, here, so every writer downstream sees one path."""
    resolved = ResolvedDataIntegrityConfig.resolve_data(_config_data(output={"store_root": "~/di-store"}))

    assert resolved.output.store_root == str(pathlib.Path("~/di-store").expanduser())


def test_an_s3_store_root_is_left_verbatim() -> None:
    """An object key is opaque: normalizing it would rename the store."""
    resolved = ResolvedDataIntegrityConfig.resolve_data(_config_data(output={"store_root": "s3://bucket/di-store/"}))

    assert resolved.output.store_root == "s3://bucket/di-store/"


@pytest.mark.parametrize("output_block", [None, {}, {"store_root": None}])
def test_a_config_may_name_no_store_at_all(output_block: dict[str, Any] | None) -> None:
    """The Ray-free ``di`` tool reports without persisting, which is what keeps it Ray-free.

    ``store_cli.persist_run`` defers its ``lance`` / ``pyarrow`` import, so a run that
    asked for no store never loads either -- and the ``di`` environment does not ship
    them. Accepted at the model level for every caller because both executors share one
    ``kind``, leaving no discriminator a field validator could key on; a pipeline run is
    held to a non-null root by ``DataIntegrityPipelineConfig`` instead.
    """
    data = _config_data() if output_block is None else _config_data(output=output_block)
    if output_block is None:
        del data["output"]

    assert ResolvedDataIntegrityConfig.resolve_data(data).output.store_root is None


@pytest.mark.parametrize("output_block", [None, {}, {"store_root": None}])
def test_a_pipeline_config_must_name_a_store(output_block: dict[str, Any] | None) -> None:
    """A pipeline run's committed rows are its whole output, so its model requires the store ``di`` may omit."""
    data = _config_data() if output_block is None else _config_data(output=output_block)
    if output_block is None:
        del data["output"]

    with pytest.raises(ValidationError) as excinfo:
        DataIntegrityPipelineConfig.resolve_data(data)
    assert {error["loc"][0] for error in excinfo.value.errors()} == {"output"}
    assert DataIntegrityPipelineConfig.resolve_data(_config_data()).output.store_root == "/data/di-store"


def test_stream_concurrency_is_serial_by_default() -> None:
    """The second concurrency axis: streams within one session, as opposed to sessions.

    Defaulted to 1 because the Ray path parallelises across sessions instead -- a session
    is its unit of work -- so raising it there would oversubscribe a worker. The
    single-session tool has no sessions to spread over and is where it gets raised.
    """
    assert ResolvedDataIntegrityConfig.resolve_data(_config_data()).execution.stream_concurrency == 1

    resolved = ResolvedDataIntegrityConfig.resolve_data(_config_data(), overrides=["execution.stream_concurrency=8"])
    assert resolved.execution.stream_concurrency == 8

    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(), overrides=["execution.stream_concurrency=0"])


def test_the_old_index_input_is_rejected_rather_than_ignored() -> None:
    """Moved to ``container.index_uri``; an old config must not read as "no index"."""
    _refused(
        _config_data(input={"sessions": ["/data/clips/one"], "mp4_index_uri": "s3://bucket/manifest.lance"}),
        "mp4_index_uri",
    )


def test_the_no_progress_window_defaults_well_past_rays_own() -> None:
    """Ray's 30 minutes reads a session measuring a multi-gigabyte stream as a wedged one."""
    assert ResolvedDataIntegrityConfig.resolve_data(_config_data()).execution.no_progress_timeout_s == 2 * 60 * 60


@pytest.mark.parametrize("timeout_s", [7200 * 4, -1])
def test_the_no_progress_window_can_be_widened_or_disabled(timeout_s: float) -> None:
    """Neither the stream count nor the stream size is bounded, so the default cannot fit everyone."""
    resolved = ResolvedDataIntegrityConfig.resolve_data(_config_data(execution={"no_progress_timeout_s": timeout_s}))

    assert resolved.execution.no_progress_timeout_s == timeout_s


@pytest.mark.parametrize("timeout_s", [0, -2])
def test_a_no_progress_window_no_session_could_meet_is_rejected(timeout_s: float) -> None:
    """``-1`` is Ray's spelling of off; other non-positive values would fail the first task."""
    with pytest.raises(ValidationError, match="no_progress_timeout_s"):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(execution={"no_progress_timeout_s": timeout_s}))


def test_a_deeper_session_depth_is_rejected() -> None:
    """Only immediate children are supported today, and silently ignoring depth would lie."""
    with pytest.raises(ValidationError):
        ResolvedDataIntegrityConfig.resolve_data(
            _config_data(input={"session_roots": ["/data/clips"], "session_depth": 2})
        )


def test_an_unknown_key_is_rejected() -> None:
    """``extra="forbid"`` turns a typo'd knob into an error instead of a silent default."""
    with pytest.raises(ValidationError):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(execution={"stream_concurency": 4}))


def test_the_underscored_kind_is_not_this_recipe() -> None:
    """``data_integrity`` is not a spelling of ``data-integrity``; it is not a kind at all."""
    with pytest.raises(ValidationError):
        ResolvedDataIntegrityConfig.resolve_data(_config_data(kind="data_integrity"))
