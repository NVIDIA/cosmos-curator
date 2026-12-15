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

"""Unit tests for rendering a session result as text and JSON."""

import json
from fractions import Fraction
from typing import cast

import attrs
import numpy as np
import pytest

from cosmos_curator.next.recipes.data_integrity.report import render_text, report_to_dict, to_json
from cosmos_curator.next.recipes.data_integrity.session_runner import SessionResult
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data_integrity.results import SENSOR_TYPE_GPS, OverallStatus
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import incomplete_result, make_result

_P = 10_000_000  # one 100 Hz period


def _perfect(n: int = 10, *, start: int = 0) -> list[int]:
    return [start + i * _P for i in range(n)]


def _rig(*, rear_start: int = 0, **kwargs: object) -> SessionResult:
    return make_result(
        {"front": _perfect(), "rear": _perfect(start=rear_start)},
        groups={"rig": ["front", "rear"]},
        **kwargs,  # type: ignore[arg-type]
    )


def _as_gps(result: SessionResult, name: str) -> SessionResult:
    """Relabel one sensor as GPS, with no video facts."""
    assert result.measurements is not None
    sensors = dict(result.measurements.sensors)
    sensors[name] = attrs.evolve(sensors[name], sensor_type=SENSOR_TYPE_GPS, codec_name=None, has_bframes=None)
    return attrs.evolve(result, measurements=attrs.evolve(result.measurements, sensors=sensors))


def _sensors(result: SessionResult) -> list[dict[str, object]]:
    return cast("list[dict[str, object]]", report_to_dict(result)["sensors"])


def _lines(result: SessionResult) -> list[str]:
    return [line for line in render_text(result).splitlines() if line]


def test_a_passing_session_ends_with_its_summary() -> None:
    """The roll-up trails the per-sensor output so it survives a long session's scrollback."""
    lines = _lines(make_result({"front": _perfect()}, sources={"front": "s3://bucket/clips/uuid/front.mp4"}))

    assert lines[0] == "Sensor: front   source: s3://bucket/clips/uuid/front.mp4"
    assert lines[-4:] == [
        "Data-integrity report for session: /data/session",
        "  sensor inputs: 1 of 1 measured",
        "  timestamps: sensor",
        "Session overall: PASS",
    ]


def test_a_failing_group_fails_a_session_of_passing_sensors() -> None:
    """No one sensor is at fault, the set is; the group's verdicts sit under the session heading."""
    result = _rig(rear_start=2 * _P)
    lines = _lines(result)

    assert result.status is OverallStatus.FAIL
    assert all(line == "  -> PASS" for line in lines if line.startswith("  -> "))
    assert "  group rig (front, rear) on clock vehicle" in lines
    assert any("multi_sensor_overlap" in line and "FAIL" in line for line in lines)
    assert lines[-1] == "Session overall: FAIL"


def test_an_incomplete_session_names_its_unresolved_sensors_and_why() -> None:
    """Nothing was measured, so only the coverage and the reason are shown."""
    result = incomplete_result(
        expected=3,
        files={"front": "/data/session/front.mp4"},
        unresolved={"rear": "missing", "side": "ambiguous"},
        error="sensor 'rear': missing; sensor 'side': ambiguous",
    )
    text = render_text(result)

    assert "Sensor:" not in text
    assert "  sensor inputs: 0 of 3 measured" in text
    assert "  rear: missing" in text
    assert "  side: ambiguous" in text
    assert "  not measured: sensor 'rear': missing; sensor 'side': ambiguous" in text
    assert "timestamps:" not in text
    assert text.endswith("Session overall: INCOMPLETE")


def test_a_read_error_is_shown() -> None:
    """A session whose read failed says why."""
    text = render_text(incomplete_result(files={"camera": "/x.mp4"}, error="EndOfFile"))
    assert "not measured: EndOfFile" in text


def test_compared_bounds_are_shown_beside_the_sensors_own() -> None:
    """Which clock each number is on: the sensor's own, then the one it was compared on."""
    result = make_result(
        {"front": _perfect(), "gps": _perfect(start=5_000_000_000)},
        axes={"gps": TimeAxis("sensor_timestamp_ns", "vehicle")},
        groups={"rig": ["front", "gps"]},
    )
    text = render_text(result)
    assert "  compared on vehicle: start_ns: 0   end_ns: 90000000" in text


def test_a_sensor_outside_every_group_has_no_compared_line() -> None:
    """Nothing was compared, so nothing to show."""
    assert "compared on" not in render_text(make_result({"front": _perfect()}))


def test_gps_shows_its_kind_where_a_camera_shows_its_codec() -> None:
    """A GPS sensor has no codec or reordering flag."""
    text = render_text(_as_gps(make_result({"front": _perfect(), "gps": _perfect()}), "gps"))
    assert "  codec: h264   has_bframes: false   num_samples: 10" in text
    assert "  sensor: gps   num_samples: 10" in text


def test_render_text_reports_expected_hz_and_its_source() -> None:
    """Each sensor shows its effective rate and origin, or says there is none."""
    assert "expected_hz: 100.000 (source: user)" in render_text(make_result({"a": _perfect()}))
    assert "expected_hz: 30.000 (source: header)" in render_text(
        make_result({"a": _perfect()}, expected_hz=None, avg_frame_rate=Fraction(30))
    )
    unavailable = make_result({"a": _perfect()}, expected_hz=None, avg_frame_rate=Fraction(0))
    assert "expected_hz: N/A (source: unavailable)" in render_text(unavailable)


@pytest.mark.parametrize(
    ("axis", "line"),
    [
        (TimeAxis("eof_ns", "vehicle"), "  timestamps: sensor (eof_ns on clock vehicle)"),
        (TimeAxis("edited_pts_ns", "media:a.mp4"), "  timestamps: container_pts (edited_pts_ns)"),
    ],
)
def test_render_text_names_the_clock_each_sensor_was_measured_on(axis: TimeAxis, line: str) -> None:
    """The reader's only way to tell a steady rig from a re-timestamped mux."""
    assert line in _lines(make_result({"a": _perfect()}, axes={"a": axis}))


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        (["eof_ns", "eof_ns"], "sensor"),
        (["pts_ns", "edited_pts_ns"], "container_pts"),
        (["eof_ns", "pts_ns"], "mixed"),
    ],
)
def test_the_session_clock_rolls_up_the_compared_sensors(fields: list[str], expected: str) -> None:
    """Under the session heading, because it decides whether the group metrics ran at all."""
    axes = {f"cam{i}": TimeAxis(field, "vehicle") for i, field in enumerate(fields)}
    result = make_result({name: _perfect() for name in axes}, axes=axes, groups={"rig": list(axes)})

    assert f"  timestamps: {expected}" in _lines(result)
    assert report_to_dict(result)["timestamp_source"] == expected


def test_report_to_dict_keeps_group_metrics_out_of_the_sensors() -> None:
    """A consumer walking "sensors" must not find a group's verdict among them."""
    as_dict = report_to_dict(_rig(rear_start=2 * _P))

    (group,) = cast("list[dict[str, object]]", as_dict["groups"])
    assert (group["name"], group["sensors"], group["clock"], group["timestamp_source"]) == (
        "rig",
        ["front", "rear"],
        "vehicle",
        "sensor",
    )
    assert [m["name"] for m in cast("list[dict[str, object]]", group["metrics"])] == [
        "multi_sensor_spread",
        "multi_sensor_overlap",
    ]
    sensor_metrics = {m["name"] for s in _sensors(_rig()) for m in cast("list[dict[str, object]]", s["metrics"])}
    assert not sensor_metrics & {"multi_sensor_spread", "multi_sensor_overlap"}


def test_report_to_dict_carries_coverage_and_roundtrips_json() -> None:
    """Counts, status and per-sensor facts, faithfully JSON-encoded."""
    result = _rig()
    as_dict = report_to_dict(result)

    assert (as_dict["status"], as_dict["num_expected_sensor_inputs"], as_dict["num_measured_sensor_inputs"]) == (
        "PASS",
        2,
        2,
    )
    assert (as_dict["unresolved"], as_dict["error"]) == ({}, None)
    front = _sensors(result)[0]
    assert (front["sensor_name"], front["source"], front["status"]) == ("front", "/data/session/front.mp4", "PASS")
    assert (front["timestamp_field"], front["clock"], front["compared_clock"]) == ("eof_ns", "vehicle", "vehicle")
    assert (front["expected_hz"], front["expected_hz_source"]) == (100.0, "user")
    assert json.loads(to_json(result)) == as_dict


def test_an_incomplete_session_reports_no_sensors_and_no_clock() -> None:
    """Null rather than a name: nothing was measured, so it was measured on no clock."""
    as_dict = report_to_dict(incomplete_result(unresolved={"camera": "missing"}))

    assert (as_dict["status"], as_dict["sensors"], as_dict["groups"], as_dict["timestamp_source"]) == (
        "INCOMPLETE",
        [],
        [],
        None,
    )
    assert as_dict["unresolved"] == {"camera": "missing"}


def test_undefined_measurements_become_null_in_json() -> None:
    """NaN has no JSON form, so an undefined value is null rather than a crash or a fake zero."""
    result = make_result({"a": [0]})
    rate = next(m for m in cast("list[dict[str, object]]", _sensors(result)[0]["metrics"]) if m["name"] == "rate")
    measurement = cast("dict[str, object]", rate["measurement"])

    assert (rate["status"], rate["margin"], rate["threshold"]) == ("SKIPPED", None, None)
    assert measurement["period_deviation_percent"] is None
    assert json.loads(to_json(result))["sensors"][0]["metrics"][1]["measurement"]["actual_mean_hz"] is None


def test_a_metric_that_did_not_run_has_no_measurement() -> None:
    """A not-measured metric is a null measurement, not an empty one."""
    rate = next(
        m
        for m in cast(
            "list[dict[str, object]]",
            _sensors(make_result({"a": _perfect()}, expected_hz=None, avg_frame_rate=Fraction(0)))[0]["metrics"],
        )
        if m["name"] == "rate"
    )
    assert (rate["status"], rate["measurement"]) == ("SKIPPED", None)


def test_numpy_scalars_in_a_measurement_are_plain_json() -> None:
    """Measurements may carry numpy scalars; the payload must still be standard JSON."""
    result = make_result({"a": list(np.arange(10, dtype=np.int64) * _P)})
    assert json.loads(to_json(result))["status"] == "PASS"
