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

"""Build synthetic sessions through the real engine, and open real files the way the recipe does."""

from collections.abc import Mapping, Sequence
from fractions import Fraction
from types import SimpleNamespace
from typing import Any

import attrs
import numpy as np

from cosmos_curator.next.recipes.data_integrity.config import ResolvedDataIntegrityConfig, SensorConfig
from cosmos_curator.next.recipes.data_integrity.session_runner import SessionInputs, SessionResult
from cosmos_curator.next.recipes.data_integrity.sources import open_sensor
from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.data_integrity.engine import CrossSensorGroup, MetricPlan, SensorMetrics, run_metrics
from cosmos_curator.sensors.data_integrity.evaluation import EvaluationResult
from cosmos_curator.sensors.data_integrity.instruments import (
    DEFAULT_THRESHOLDS,
    INSTRUMENTS,
    SESSION_INSTRUMENTS,
    InstrumentSpec,
    Thresholds,
)
from cosmos_curator.sensors.data_integrity.judge import judge
from cosmos_curator.sensors.data_integrity.results import (
    SENSOR_TYPE_CAMERA,
    SensorMeasurements,
    SessionMeasurements,
)

#: The declared sensor name synthetic streams and session verdicts share.
SENSOR_NAME = "camera"

#: Every per-stream metric a camera can run, in registry order.
CAMERA_METRICS = ["timestamp_ordering", "rate", "timestamp_gap", "jitter", "frame_reordering_present"]
GPS_METRICS = ["timestamp_ordering", "rate", "timestamp_gap", "jitter"]
GPS_POSITION_METRICS = ["gps_invalid_position", "gps_max_speed"]
SESSION_METRICS = ["multi_sensor_spread", "multi_sensor_overlap"]

#: The per-stream specs a camera can run; the registry also holds GPS-only ones.
CAMERA_INSTRUMENTS = tuple(spec for spec in INSTRUMENTS if spec.accepts(CameraData))


def declared_checks(
    *,
    timestamp_fields: tuple[str, ...] = ("eof_ns", "edited_pts_ns"),
    index_uri: str | None = None,
    camera_glob: str = "**/*.mp4",
    expected_hz: float | None = None,
    gps_glob: str | None = None,
    gps_topic: str = "/gps",
    gps_expected_hz: float = 1.0,
    gps_metrics: Sequence[str] = GPS_METRICS,
    cameras: bool = True,
) -> dict[str, object]:
    """Return ``sources`` / ``sensors`` / ``metrics`` blocks: every camera metric, plus GPS when ``gps_glob`` is set.

    The cameras' session metrics are declared too, which is what the v1 config ran implicitly.
    ``cameras=False`` declares GPS alone.
    """
    container: dict[str, object] = {"kind": "mp4", "timestamp_fields": list(timestamp_fields)}
    if index_uri is not None:
        container["index_uri"] = index_uri
    sources: dict[str, object] = {"cameras": {"glob": [camera_glob]}}
    sensors: dict[str, object] = {
        SENSOR_NAME: {
            "type": "camera",
            "source": "cameras",
            "expected_hz": expected_hz,
            "clock": "vehicle",
            "container": container,
        }
    }
    metrics: dict[str, object] = {
        "camera_timing": {"sensor": SENSOR_NAME, "metrics": CAMERA_METRICS},
        "rig": {"sensors": [SENSOR_NAME], "metrics": SESSION_METRICS},
    }
    if gps_glob is not None:
        sources["gps_files"] = {"glob": [gps_glob]}
        sensors["gps"] = {
            "type": "gps",
            "source": "gps_files",
            "expected_hz": gps_expected_hz,
            "container": {"kind": "mcap", "topic": gps_topic},
        }
        metrics["gps_timing"] = {"sensor": "gps", "metrics": list(gps_metrics)}
    if not cameras:
        del sources["cameras"], sensors[SENSOR_NAME], metrics["camera_timing"], metrics["rig"]
    return {"sources": sources, "sensors": sensors, "metrics": metrics}


def resolved_config(session: str, **checks: object) -> ResolvedDataIntegrityConfig:
    """Resolve a ``di`` config over one session, with :func:`declared_checks` built from ``checks``."""
    return ResolvedDataIntegrityConfig.resolve_data(
        {
            "schema_version": 2,
            "kind": "data-integrity",
            "input": {"sessions": [session]},
            **declared_checks(**checks),  # type: ignore[arg-type]
        }
    )


def _no_frames() -> Any:  # noqa: ANN401 -- a generator the tests never consume
    yield from ()


@attrs.define
class FakeSensor:
    """A composed sensor stand-in: fixed timestamps on one axis, and optionally an MP4 index's video facts."""

    timestamps_ns: Sequence[int]
    source_time_axis: TimeAxis = attrs.field(factory=lambda: TimeAxis("sensor_timestamp_ns", "vehicle"))
    index: object | None = None

    @property
    def time_axis(self) -> TimeAxis:
        return self.source_time_axis

    def iter_batches(self, batch_size: int = 1) -> list[CameraData]:
        timeline = np.asarray(self.timestamps_ns, dtype=np.int64)
        return [
            CameraData(
                align_timestamps_ns=timeline[start : start + batch_size],
                sensor_timestamps_ns=timeline[start : start + batch_size],
                walk=_no_frames(),
                clock=self.source_time_axis.clock,
            )
            for start in range(0, len(timeline), batch_size)
        ]


def video_index(
    *, avg_frame_rate: Fraction = Fraction(100, 1), has_bframes: bool = False, codec: str = "h264"
) -> object:
    """Stand in for an MP4 index carrying just the video facts the engine reads."""
    return SimpleNamespace(
        video=SimpleNamespace(
            metadata=SimpleNamespace(
                codec_name=codec,
                avg_frame_rate_num=avg_frame_rate.numerator,
                avg_frame_rate_den=avg_frame_rate.denominator,
            ),
            frame_index=SimpleNamespace(composition_offset_ticks=np.array([0, 1 if has_bframes else 0])),
        )
    )


def make_result(
    timelines: Mapping[str, Sequence[int]],
    *,
    session_path: str = "/data/session",
    sources: Mapping[str, str] | None = None,
    expected_hz: float | None = 100.0,
    avg_frame_rate: Fraction = Fraction(100, 1),
    has_bframes: bool = False,
    axes: Mapping[str, TimeAxis] | None = None,
    groups: Mapping[str, Sequence[str]] | None = None,
    clock_mappings: Mapping[str, ClockMapping] | None = None,
    specs: Sequence[InstrumentSpec] = CAMERA_INSTRUMENTS,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> SessionResult:
    """Measure and judge a synthetic session of cameras through the real engine.

    Args:
        timelines: by sensor name, its timestamps.
        session_path: the session the result describes.
        sources: by sensor name, the file it read; defaults to ``<session_path>/<name>.mp4``.
        expected_hz: every sensor's declared rate.
        avg_frame_rate: every sensor's header rate; ``0`` declares none.
        has_bframes: every sensor's reordering flag.
        axes: by sensor name, the axis it was read on; defaults to ``eof_ns`` on ``vehicle``.
        groups: by group name, the sensors a cross-sensor group compares.
        clock_mappings: by sensor name, its mapping onto the compared clock.
        specs: the per-sensor metrics every sensor runs.
        thresholds: the policy the result is judged under.

    """
    axes = axes or {}
    sensors = {
        name: FakeSensor(
            timestamps,
            source_time_axis=axes.get(name, TimeAxis("eof_ns", "vehicle")),
            index=video_index(avg_frame_rate=avg_frame_rate, has_bframes=has_bframes),
        )
        for name, timestamps in timelines.items()
    }
    plan = MetricPlan(
        sensors={name: SensorMetrics(SENSOR_TYPE_CAMERA, tuple(specs), expected_hz=expected_hz) for name in timelines},
        groups=tuple(
            CrossSensorGroup(name=name, sensors=tuple(members), specs=SESSION_INSTRUMENTS)
            for name, members in (groups or {}).items()
        ),
        thresholds=thresholds,
        clock_mappings=dict(clock_mappings or {}),
    )
    measured = run_metrics(sensors, plan)
    files = dict(sources or {name: f"{session_path}/{name}.mp4" for name in timelines})
    return SessionResult(
        session_path=session_path,
        inputs=SessionInputs(files=files),
        num_expected_sensor_inputs=len(timelines),
        measurements=measured,
        judgment=judge(measured, thresholds),
    )


def incomplete_result(
    session_path: str = "/data/session",
    *,
    expected: int = 1,
    files: Mapping[str, str] | None = None,
    unresolved: Mapping[str, str] | None = None,
    error: str = "sensor 'camera': missing",
    empty: bool = False,
) -> SessionResult:
    """Build a session that was not measured through."""
    return SessionResult(
        session_path=session_path,
        inputs=SessionInputs(files=dict(files or {}), unresolved=dict(unresolved or {}), empty=empty),
        num_expected_sensor_inputs=expected,
        error=error,
    )


def measure(
    source: str,
    sensor: SensorConfig,
    specs: Sequence[InstrumentSpec],
    *,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
    clock: str = "vehicle",
    batch_size: int = 0,
    **read_kwargs: object,
) -> tuple[SensorMeasurements, dict[str, EvaluationResult]]:
    """Open *source* as *sensor* on *clock*, measure *specs* over it alone in *batch_size* batches, and judge them."""
    plan = MetricPlan(sensors={SENSOR_NAME: SensorMetrics(sensor.type, tuple(specs), expected_hz=sensor.expected_hz)})
    with open_sensor(source, sensor, clock=clock, **read_kwargs) as opened:  # type: ignore[arg-type]
        measured = run_metrics({SENSOR_NAME: opened}, plan, batch_size=batch_size)
    return measured.sensors[SENSOR_NAME], dict(judge(measured, thresholds).sensors[SENSOR_NAME])


def statuses(verdicts: Mapping[str, EvaluationResult]) -> dict[str, str]:
    """Map each metric to its verdict's status value."""
    return {name: verdict.status.value for name, verdict in verdicts.items()}


__all__ = [
    "CAMERA_INSTRUMENTS",
    "CAMERA_METRICS",
    "GPS_METRICS",
    "GPS_POSITION_METRICS",
    "SENSOR_NAME",
    "SESSION_METRICS",
    "FakeSensor",
    "SessionMeasurements",
    "declared_checks",
    "incomplete_result",
    "make_result",
    "measure",
    "resolved_config",
    "statuses",
    "video_index",
]
