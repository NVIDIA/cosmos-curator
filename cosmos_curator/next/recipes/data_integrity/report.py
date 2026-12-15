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

"""Session-level rendering for the data-integrity tool.

What a session run found -- :class:`~.session_runner.SessionResult`, holding the
kernel's measurements and verdicts -- rendered as a human-readable block via
:func:`render_text` and a machine-readable one via :func:`report_to_dict` /
:func:`to_json`. Dicts exist only here, at render time.
"""

import json
import math
from collections.abc import Mapping
from typing import Any

import attrs
import numpy as np

from cosmos_curator.next.recipes.data_integrity.session_runner import SessionResult
from cosmos_curator.sensors.contracts import TimestampSource
from cosmos_curator.sensors.data_integrity.evaluation import EvaluationResult
from cosmos_curator.sensors.data_integrity.results import (
    SENSOR_TYPE_CAMERA,
    NotMeasured,
    Outcome,
    SensorMeasurements,
    sensor_status,
)


def _json_safe(value: object) -> object:
    """Convert numpy scalars, NaN and infinities into JSON-serialisable equivalents.

    NaN and infinity have no JSON representation, so both map to ``None``: the report
    survives an undefined field while staying visibly empty rather than reading ``0.0``.
    """
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _metrics_to_dicts(
    outcomes: Mapping[str, Outcome], verdicts: Mapping[str, EvaluationResult[Any]]
) -> list[dict[str, object]]:
    return [
        {
            "name": name,
            "status": verdicts[name].status.value,
            "reason": verdicts[name].reason,
            "measurement": None if isinstance(outcome, NotMeasured) else _json_safe(attrs.asdict(outcome)),  # type: ignore[arg-type]
            "margin": _json_safe(verdicts[name].margin),
            "threshold": verdicts[name].threshold,
        }
        for name, outcome in outcomes.items()
    ]


def _sensor_to_dict(
    sensor: SensorMeasurements, source: str, verdicts: Mapping[str, EvaluationResult[Any]]
) -> dict[str, object]:
    return {
        "sensor_name": sensor.sensor_name,
        "source": source,
        "sensor_type": sensor.sensor_type,
        "status": sensor_status(verdicts.values()).value,
        "codec_name": sensor.codec_name,
        "has_bframes": sensor.has_bframes,
        "num_samples": sensor.num_samples,
        "start_ns": sensor.start_ns,
        "end_ns": sensor.end_ns,
        "expected_hz": sensor.expected_hz,
        "expected_hz_source": sensor.expected_hz_source.value,
        "timestamp_source": sensor.timestamp_source.value,
        "timestamp_field": sensor.time_axis.field,
        "clock": sensor.clock,
        "compared_clock": sensor.compared_clock,
        "compared_start_ns": sensor.compared_start_ns,
        "compared_end_ns": sensor.compared_end_ns,
        "metrics": _metrics_to_dicts(sensor.outcomes, verdicts),
    }


def report_to_dict(result: SessionResult) -> dict[str, object]:
    """Convert a :class:`SessionResult` to a plain JSON-serializable dict."""
    measurements, judgment = result.measurements, result.judgment
    sensors: list[dict[str, object]] = []
    groups: list[dict[str, object]] = []
    if measurements is not None and judgment is not None:
        sensors = [
            _sensor_to_dict(sensor, result.inputs.files[name], judgment.sensors[name])
            for name, sensor in measurements.sensors.items()
        ]
        # Beside the sensors rather than inside them: these judge a group, and a consumer
        # that walks "sensors" must not see them as one sensor's verdict.
        groups = [
            {
                "name": group.name,
                "sensors": list(group.sensors),
                "clock": group.clock,
                "timestamp_source": None if group.timestamp_source is None else group.timestamp_source.value,
                "metrics": _metrics_to_dicts(group.outcomes, judgment.groups[group.name]),
            }
            for group in measurements.groups.values()
        ]
    clock = None if measurements is None else measurements.timestamp_source
    return {
        "session_path": result.session_path,
        "status": result.status.value,
        "num_expected_sensor_inputs": result.num_expected_sensor_inputs,
        "num_measured_sensor_inputs": result.num_measured_sensor_inputs,
        "unresolved": dict(result.inputs.unresolved),
        "error": result.error,
        "timestamp_source": None if clock is None else clock.value,
        "sensors": sensors,
        "groups": groups,
    }


def to_json(result: SessionResult, *, indent: int = 2) -> str:
    """Render a :class:`SessionResult` as a machine-readable JSON string."""
    return json.dumps(report_to_dict(result), indent=indent, allow_nan=False)


_METRIC_NAME_WIDTH = 26
_METRIC_STATUS_WIDTH = 10


def _metric_lines(verdicts: Mapping[str, EvaluationResult[Any]]) -> list[str]:
    return [
        f"  {name:<{_METRIC_NAME_WIDTH}}{verdict.status.value:<{_METRIC_STATUS_WIDTH}}{verdict.reason}"
        for name, verdict in verdicts.items()
    ]


def _render_sensor(sensor: SensorMeasurements, source: str, verdicts: Mapping[str, EvaluationResult[Any]]) -> list[str]:
    lines = [f"Sensor: {sensor.sensor_name}   source: {source}"]
    # A GPS sensor has no codec or reordering flag to show.
    kind = (
        f"codec: {sensor.codec_name}   has_bframes: {str(sensor.has_bframes).lower()}"
        if sensor.sensor_type == SENSOR_TYPE_CAMERA
        else f"sensor: {sensor.sensor_type}"
    )
    lines.append(
        f"  {kind}   num_samples: {sensor.num_samples}   start_ns: {sensor.start_ns}   end_ns: {sensor.end_ns}"
    )
    value = f"{sensor.expected_hz:.3f}" if sensor.expected_hz is not None else "N/A"
    lines.append(f"  expected_hz: {value} (source: {sensor.expected_hz_source.value})")
    # Qualifies every number above: on container PTS each timing metric describes the
    # mux rather than the recording. A container clock is the file's own timeline.
    axis = sensor.time_axis
    on = (
        f" ({axis.field})"
        if sensor.timestamp_source is TimestampSource.CONTAINER_PTS
        else f" ({axis.field} on clock {axis.clock})"
    )
    lines.append(f"  timestamps: {sensor.timestamp_source.value}{on}")
    if sensor.compared_clock is not None:
        lines.append(
            f"  compared on {sensor.compared_clock}: start_ns: {sensor.compared_start_ns}   "
            f"end_ns: {sensor.compared_end_ns}"
        )
    lines.append("")
    lines.extend(_metric_lines(verdicts))
    lines.append(f"  -> {sensor_status(verdicts.values()).value}")
    return lines


def render_text(result: SessionResult) -> str:
    """Render a :class:`SessionResult` as a human-readable multi-line string."""
    measurements, judgment = result.measurements, result.judgment
    lines: list[str] = []
    if measurements is not None and judgment is not None:
        for name, sensor in measurements.sensors.items():
            lines.extend(_render_sensor(sensor, result.inputs.files[name], judgment.sensors[name]))
            lines.append("")
    lines.append(f"Data-integrity report for session: {result.session_path}")
    lines.append(
        f"  sensor inputs: {result.num_measured_sensor_inputs} of {result.num_expected_sensor_inputs} measured"
    )
    for name, reason in result.inputs.unresolved.items():
        lines.append(f"  {name}: {reason}")
    if result.error is not None:
        lines.append(f"  not measured: {result.error}")
    if measurements is not None and judgment is not None:
        if measurements.timestamp_source is not None:
            # Above the group metrics because it decides whether they ran at all.
            lines.append(f"  timestamps: {measurements.timestamp_source.value}")
        for group in measurements.groups.values():
            clock = "" if group.clock is None else f" on clock {group.clock}"
            lines.append(f"  group {group.name} ({', '.join(group.sensors)}){clock}")
            lines.extend(f"  {line}" for line in _metric_lines(judgment.groups[group.name]))
    lines.append(f"Session overall: {result.status.value}")
    return "\n".join(lines)
