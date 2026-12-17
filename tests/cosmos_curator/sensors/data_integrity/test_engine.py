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

"""Unit tests for the engine: one session's sensors measured, then compared across groups."""

import pickle
import threading
from collections.abc import Mapping
from types import SimpleNamespace

import attrs
import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.contracts import TimeAxis, TimestampSource
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.data_integrity.engine import (
    REASON_MISSING_HZ,
    REASON_NO_COMMON_CLOCK,
    CrossSensorGroup,
    MetricPlan,
    MissingSensorsError,
    SensorMetrics,
    missing_sensors,
    run_metrics,
)
from cosmos_curator.sensors.data_integrity.evaluation import EvaluationStatus
from cosmos_curator.sensors.data_integrity.instruments import (
    INSTRUMENTS,
    NAME_GAP,
    NAME_GPS_MAX_SPEED,
    NAME_ORDERING,
    NAME_RATE,
    NAME_REORDERING,
    NAME_SENSOR_OVERLAP,
    NAME_SENSOR_SPREAD,
    SESSION_INSTRUMENTS,
    Thresholds,
    instrument,
    judge_metric,
)
from cosmos_curator.sensors.data_integrity.judge import judge
from cosmos_curator.sensors.data_integrity.metrics import MultiSensorSpreadMeasurement
from cosmos_curator.sensors.data_integrity.results import (
    SENSOR_TYPE_CAMERA,
    SENSOR_TYPE_GPS,
    ExpectedHzSource,
    NotMeasured,
    Outcome,
    SessionMeasurements,
    SessionTimestampSource,
    session_timestamp_source,
)

_SECOND = 1_000_000_000
_VEHICLE = TimeAxis("sensor_timestamp_ns", "vehicle")


@attrs.define(frozen=True)
class _Timeline:
    align_timestamps_ns: npt.NDArray[np.int64]
    sensor_timestamps_ns: npt.NDArray[np.int64]


def _batch(*timestamps_s: float) -> _Timeline:
    timeline = (np.array(timestamps_s) * _SECOND).astype(np.int64)
    return _Timeline(align_timestamps_ns=timeline, sensor_timestamps_ns=timeline)


@attrs.define
class _Sensor:
    """Stands in for a composed :class:`~cosmos_curator.sensors.sensor.Sensor`."""

    batches: list[_Timeline | CameraData]
    source_time_axis: TimeAxis = _VEHICLE
    mapped_to: TimeAxis | None = None
    index: object | None = None
    reads: int = 0

    @property
    def time_axis(self) -> TimeAxis:
        return self.mapped_to or self.source_time_axis

    def iter_batches(self, batch_size: int = 1) -> list[_Timeline | CameraData]:
        assert batch_size > 0
        self.reads += 1
        return self.batches


def _span(start_s: float, end_s: float, axis: TimeAxis = _VEHICLE) -> _Sensor:
    # Only an indexed sensor may be timed on a field other than sensor_timestamp_ns.
    index = None if axis.field == _VEHICLE.field else _video_index()
    return _Sensor([_batch(start_s, end_s)], source_time_axis=axis, index=index)


def _video_index(*, codec: str = "h264", offsets: list[int] | None = None, fps: tuple[int, int] = (1, 1)) -> object:
    return SimpleNamespace(
        video=SimpleNamespace(
            metadata=SimpleNamespace(codec_name=codec, avg_frame_rate_num=fps[0], avg_frame_rate_den=fps[1]),
            frame_index=SimpleNamespace(composition_offset_ticks=None if offsets is None else np.array(offsets)),
        )
    )


def _plan(
    *names: str,
    specs: tuple = INSTRUMENTS[:4],
    expected_hz: float | None = 1.0,
    groups: tuple[CrossSensorGroup, ...] = (),
    clock_mappings: dict | None = None,
) -> MetricPlan:
    return MetricPlan(
        sensors={name: SensorMetrics(SENSOR_TYPE_CAMERA, specs, expected_hz=expected_hz) for name in names},
        groups=groups,
        clock_mappings=clock_mappings or {},
    )


def _rig(*names: str, name: str = "rig") -> CrossSensorGroup:
    return CrossSensorGroup(name=name, sensors=names, specs=SESSION_INSTRUMENTS)


def _statuses(outcomes: Mapping[str, Outcome], thresholds: Thresholds | None = None) -> dict[str, EvaluationStatus]:
    return {name: judge_metric(name, outcome, thresholds or Thresholds()).status for name, outcome in outcomes.items()}


# -- one sensor -----------------------------------------------------------------------


def test_batches_are_one_sensor_so_a_step_back_across_them_still_counts() -> None:
    """Each metric keeps its seam between batches, and the sensor is read once."""
    sensor = _Sensor([_batch(1, 2, 3), _batch(2, 4)])
    front = run_metrics({"front": sensor}, _plan("front")).sensors["front"]

    assert _statuses(front.outcomes)[NAME_ORDERING] is EvaluationStatus.FAIL
    assert (front.num_samples, front.start_ns, front.end_ns) == (5, _SECOND, 4 * _SECOND)
    assert (front.expected_hz_source, front.clock, front.timestamp_source) == (
        ExpectedHzSource.USER,
        "vehicle",
        TimestampSource.SENSOR,
    )
    assert sensor.reads == 1


def test_rate_dependent_metrics_are_not_measured_without_any_rate() -> None:
    """No user rate and no header rate leaves nothing to judge cadence against."""
    front = run_metrics({"front": _span(1, 3)}, _plan("front", expected_hz=None)).sensors["front"]

    assert front.outcomes[NAME_RATE] == NotMeasured(REASON_MISSING_HZ)
    assert isinstance(front.outcomes[NAME_GAP], NotMeasured)
    assert _statuses(front.outcomes)[NAME_ORDERING] is EvaluationStatus.PASS
    assert front.expected_hz_source is ExpectedHzSource.UNAVAILABLE


def test_video_facts_come_from_the_sensors_index() -> None:
    """Codec, B-frames and the header rate are read from the MP4 index, not supplied separately."""
    timeline = _batch(1, 2, 3).sensor_timestamps_ns
    # Frame reordering reads camera batches only, so this one is a real CameraData.
    frames = CameraData(clock="vehicle", align_timestamps_ns=timeline, sensor_timestamps_ns=timeline, walk=iter(()))
    sensor = _Sensor([frames], index=_video_index(offsets=[0, 2, 0], fps=(30, 1)))
    plan = _plan("front", specs=(*INSTRUMENTS[:4], instrument(NAME_REORDERING)), expected_hz=None)

    front = run_metrics({"front": sensor}, plan).sensors["front"]

    assert (front.codec_name, front.has_bframes) == ("h264", True)
    assert (front.expected_hz, front.expected_hz_source) == (30.0, ExpectedHzSource.HEADER)
    assert _statuses(front.outcomes)[NAME_REORDERING] is EvaluationStatus.FAIL


def test_a_sensor_without_an_index_has_no_video_facts() -> None:
    """GPS and other scan-only sensors carry no codec."""
    gps = run_metrics({"gps": _span(1, 2)}, _plan("gps")).sensors["gps"]
    assert (gps.codec_name, gps.has_bframes) == (None, None)


def test_container_timestamps_are_reported_as_such() -> None:
    """A video read on its own PTS says so, which decides whether it can be compared."""
    sensor = _span(1, 2, TimeAxis("edited_pts_ns", "media:front.mp4"))
    front = run_metrics({"front": sensor}, _plan("front")).sensors["front"]
    assert front.timestamp_source is TimestampSource.CONTAINER_PTS


def test_the_sensor_kind_comes_from_the_plan() -> None:
    """A GPS sensor is reported as GPS, never as a defaulted camera."""
    plan = MetricPlan(sensors={"gps": SensorMetrics(SENSOR_TYPE_GPS, INSTRUMENTS[:1])})
    assert run_metrics({"gps": _span(1, 2)}, plan).sensors["gps"].sensor_type == SENSOR_TYPE_GPS


def test_a_sensor_without_samples_is_refused() -> None:
    """Otherwise every check would skip and the sensor would pass."""
    with pytest.raises(ValueError, match="holds no samples"):
        run_metrics({"front": _Sensor([_batch()])}, _plan("front"))


def test_a_metric_that_cannot_read_the_sensors_batches_is_refused_on_the_first_batch() -> None:
    """A position metric on a sensor without positions is named, rather than failing inside the metric."""
    plan = _plan("front", specs=(instrument(NAME_GPS_MAX_SPEED),))
    with pytest.raises(TypeError, match="sensor 'front': 'gps_max_speed' reads GpsData batches, but the sensor yields"):
        run_metrics({"front": _span(1, 2)}, plan)


def test_an_invalid_expected_rate_is_refused() -> None:
    """The fail-fast contract an operator gets from the CLI."""
    with pytest.raises(ValueError, match="expected_hz"):
        run_metrics({"front": _span(1, 2)}, _plan("front", expected_hz=0.0))


def test_a_read_error_propagates() -> None:
    """One call is one attempt; the caller decides whether to retry."""

    class _Broken(_Sensor):
        def iter_batches(self, batch_size: int = 1) -> list[_Timeline | CameraData]:  # noqa: ARG002
            msg = "reset"
            raise ConnectionError(msg)

    with pytest.raises(ConnectionError):
        run_metrics({"front": _Broken([])}, _plan("front"))


# -- inputs -----------------------------------------------------------------------------


def test_every_missing_sensor_is_reported_before_anything_is_read() -> None:
    """One pass, every blocked group, and no sensor touched."""
    plan = _plan("front", "rear", "gps", groups=(_rig("front", "rear"), _rig("front", "gps", name="gps_sync")))
    front = _span(0, 1)

    with pytest.raises(MissingSensorsError) as caught:
        run_metrics({"front": front}, plan)

    assert caught.value.missing_by_group == {
        "rear": ("rear",),
        "gps": ("gps",),
        "rig": ("rear",),
        "gps_sync": ("gps",),
    }
    assert caught.value.missing == ("rear", "gps")
    assert "'rear'" in str(caught.value)
    assert front.reads == 0
    assert missing_sensors(plan, ["front"]) == caught.value.missing_by_group
    assert missing_sensors(plan, ["front", "rear", "gps"]) == {}


def test_missing_sensors_error_survives_a_pickle_round_trip() -> None:
    """Ray carries it between workers."""
    error = MissingSensorsError({"rig": ("rear",)})
    restored = pickle.loads(pickle.dumps(error))  # noqa: S301 -- our own bytes
    assert (type(restored), restored.missing_by_group, str(restored)) == (
        MissingSensorsError,
        error.missing_by_group,
        str(error),
    )


def test_missing_sensors_is_not_a_value_error() -> None:
    """It must not read as the ``ValueError`` an MP4 reader raises for a corrupt file."""
    assert not issubclass(MissingSensorsError, ValueError)


def test_sensors_the_plan_does_not_use_are_ignored() -> None:
    """An extra input is neither read nor reported."""
    extra = _span(0, 1)
    measured = run_metrics({"front": _span(0, 1), "extra": extra}, _plan("front"))
    assert list(measured.sensors) == ["front"]
    assert extra.reads == 0


def test_a_clock_mapped_sensor_is_refused() -> None:
    """Checks run on the sensor's own clock; the plan applies its mapping once, to the bounds."""
    mapped = _Sensor(
        [_batch(0, 1)], source_time_axis=TimeAxis("sensor_timestamp_ns", "gps"), mapped_to=TimeAxis("x", "vehicle")
    )
    with pytest.raises(ValueError, match="clock-mapped"):
        run_metrics({"gps": mapped}, _plan("gps"))
    assert mapped.reads == 0


def test_a_cross_sensor_metric_on_a_sensor_is_refused() -> None:
    """A cross-sensor metric has nothing to compare on one sensor."""
    with pytest.raises(ValueError, match="is a cross-sensor metric"):
        MetricPlan(sensors={"front": SensorMetrics(SENSOR_TYPE_CAMERA, SESSION_INSTRUMENTS[:1])})


def test_a_per_sensor_metric_in_a_group_is_refused() -> None:
    """A per-sensor metric in a group has no single sensor to read."""
    with pytest.raises(ValueError, match="is a per-sensor metric"):
        _plan("front", "rear", groups=(CrossSensorGroup(name="rig", sensors=("front", "rear"), specs=INSTRUMENTS[:1]),))


def test_a_sensor_without_an_index_must_be_timed_on_its_sensor_timestamps() -> None:
    """Checks read the decoded sensor timestamps, so another axis field would be mislabelled."""
    logged = _Sensor([_batch(0, 1)], source_time_axis=TimeAxis("log_time_ns", "vehicle"))
    with pytest.raises(ValueError, match="has no index"):
        run_metrics({"gps": logged}, _plan("gps"))
    assert logged.reads == 0


@pytest.mark.parametrize(
    ("members", "match"),
    [(("front", "rear", "rooff"), "unknown sensor 'rooff'"), ((), "names no sensors")],
)
def test_a_plan_refuses_a_group_it_cannot_fill(members: tuple[str, ...], match: str) -> None:
    """A typo'd or empty group is refused before any sensor is opened."""
    with pytest.raises(ValueError, match=match):
        _plan("front", "rear", groups=(CrossSensorGroup(name="rig", sensors=members, specs=SESSION_INSTRUMENTS),))


# -- cross-sensor groups --------------------------------------------------------------


@pytest.mark.parametrize(
    ("sources", "expected"),
    [
        ([], None),
        ([TimestampSource.SENSOR], SessionTimestampSource.SENSOR),
        ([TimestampSource.SENSOR, TimestampSource.SENSOR], SessionTimestampSource.SENSOR),
        ([TimestampSource.CONTAINER_PTS], SessionTimestampSource.CONTAINER_PTS),
        ([TimestampSource.SENSOR, TimestampSource.CONTAINER_PTS], SessionTimestampSource.MIXED),
    ],
)
def test_a_groups_clock_is_its_sensors_clock_only_when_they_all_agree(
    sources: list[TimestampSource], expected: SessionTimestampSource | None
) -> None:
    """The all-or-nothing rule, in the one place the engine and the store read it from."""
    assert session_timestamp_source(sources) is expected


def _group(sensors: dict[str, _Sensor], **kwargs: object) -> SessionMeasurements:
    return run_metrics(sensors, _plan(*sensors, specs=(), groups=(_rig(*sensors),), **kwargs))  # type: ignore[arg-type]


def test_an_aligned_rig_passes_both_metrics_on_the_shared_clock() -> None:
    """The rig every check is measured against: same window, same start, same stop."""
    rig = _group({"front": _span(0, 10), "rear": _span(0, 10)}).groups["rig"]

    assert (rig.sensors, rig.clock, rig.timestamp_source) == (
        ("front", "rear"),
        "vehicle",
        SessionTimestampSource.SENSOR,
    )
    assert _statuses(rig.outcomes) == {
        NAME_SENSOR_SPREAD: EvaluationStatus.PASS,
        NAME_SENSOR_OVERLAP: EvaluationStatus.PASS,
    }


def test_a_sensor_that_started_late_fails_the_spread_it_exceeds() -> None:
    """One camera two seconds behind the rest is what the spread threshold is for."""
    rig = _group({"front": _span(0, 10), "rear": _span(2, 10)}).groups["rig"]
    assert (
        _statuses(rig.outcomes, Thresholds(max_sensor_spread_ns=_SECOND))[NAME_SENSOR_SPREAD] is EvaluationStatus.FAIL
    )
    assert (
        _statuses(rig.outcomes, Thresholds(max_sensor_spread_ns=3 * _SECOND))[NAME_SENSOR_SPREAD]
        is EvaluationStatus.PASS
    )


def test_overlap_is_judged_as_the_share_of_the_session_that_is_not_shared() -> None:
    """10% of the span has one sensor missing: 1s of a 10s session."""
    rig = _group({"front": _span(0, 10), "rear": _span(1, 10)}).groups["rig"]
    assert (
        _statuses(rig.outcomes, Thresholds(max_non_overlap_percent=5.0))[NAME_SENSOR_OVERLAP] is EvaluationStatus.FAIL
    )
    assert (
        _statuses(rig.outcomes, Thresholds(max_non_overlap_percent=20.0))[NAME_SENSOR_OVERLAP] is EvaluationStatus.PASS
    )


def test_a_one_sensor_group_is_measured_but_undefined() -> None:
    """A single-sensor group must not read as a rig whose sensors agree."""
    rig = _group({"front": _span(0, 1)}).groups["rig"]
    verdict = judge_metric(NAME_SENSOR_SPREAD, rig.outcomes[NAME_SENSOR_SPREAD], Thresholds())
    assert (verdict.status, verdict.reason) == (EvaluationStatus.SKIPPED, "measurement undefined (num_sensors=1)")


def test_a_rig_on_container_pts_is_not_measured_at_all() -> None:
    """A constant-frame-rate mux puts every camera on one grid; its zero spread is the encoder's."""
    pts = TimeAxis("pts_ns", "media:x")
    rig = _group({"front": _span(0, 1, pts), "rear": _span(0, 1, pts)}).groups["rig"]

    assert all(isinstance(outcome, NotMeasured) for outcome in rig.outcomes.values())
    assert all("container PTS" in outcome.reason for outcome in rig.outcomes.values())  # type: ignore[union-attr]
    assert rig.clock is None


def test_a_rig_whose_sensors_disagree_on_their_clock_kind_is_not_measured() -> None:
    """Real sensor times against a synthesized grid is not a comparison."""
    rig = _group({"front": _span(0, 1), "rear": _span(0, 1, TimeAxis("pts_ns", "media:x"))}).groups["rig"]
    assert all("disagree" in outcome.reason for outcome in rig.outcomes.values())  # type: ignore[union-attr]


def test_sensors_on_different_clocks_are_not_compared() -> None:
    """Both on sensor timestamps is not enough: identical numbers on two clocks say nothing."""
    rig = _group({"front": _span(0, 1), "gps": _span(0, 1, TimeAxis("sensor_timestamp_ns", "gps"))}).groups["rig"]
    assert set(rig.outcomes.values()) == {NotMeasured(REASON_NO_COMMON_CLOCK)}


_GPS_TO_VEHICLE = ClockMap(
    "gps", "vehicle", np.array([0, 100 * _SECOND], dtype=np.int64), np.array([5 * _SECOND, 105 * _SECOND])
)


def test_gps_is_checked_on_its_own_clock_and_compared_after_mapping() -> None:
    """GPS reads 5 s behind the vehicle clock; only its bounds are mapped, and both pairs are kept."""
    gps_axis = TimeAxis("sensor_timestamp_ns", "gps")
    measured = _group({"front": _span(6, 16), "gps": _span(1, 11, gps_axis)}, clock_mappings={"gps": _GPS_TO_VEHICLE})
    gps, rig = measured.sensors["gps"], measured.groups["rig"]

    assert (gps.clock, gps.start_ns, gps.end_ns) == ("gps", _SECOND, 11 * _SECOND)
    assert (gps.compared_clock, gps.compared_start_ns, gps.compared_end_ns) == ("vehicle", 6 * _SECOND, 16 * _SECOND)
    assert rig.clock == "vehicle"
    spread = rig.outcomes[NAME_SENSOR_SPREAD]
    assert isinstance(spread, MultiSensorSpreadMeasurement)
    assert spread.start_spread_ns == 0


def test_bounds_a_mapping_cannot_place_are_not_compared() -> None:
    """Extrapolating a measured mapping would invent the alignment being checked."""
    measured = _group(
        {"front": _span(6, 16), "gps": _span(1, 200, TimeAxis("sensor_timestamp_ns", "gps"))},
        clock_mappings={"gps": _GPS_TO_VEHICLE},
    )
    assert set(measured.groups["rig"].outcomes.values()) == {NotMeasured(REASON_NO_COMMON_CLOCK)}
    assert measured.sensors["gps"].compared_clock is None


def test_one_metric_can_run_in_several_groups() -> None:
    """A cameras-only check beside a cameras-plus-GPS one."""
    plan = _plan(
        "front",
        "rear",
        "gps",
        specs=(),
        groups=(_rig("front", "rear", name="camera_sync"), _rig("front", "rear", "gps", name="rig_sync")),
    )
    measured = run_metrics({"front": _span(0, 10), "rear": _span(0, 10), "gps": _span(0, 10)}, plan)

    assert {name: group.sensors for name, group in measured.groups.items()} == {
        "camera_sync": ("front", "rear"),
        "rig_sync": ("front", "rear", "gps"),
    }
    assert {name: len(group.outcomes) for name, group in measured.groups.items()} == {"camera_sync": 2, "rig_sync": 2}


def test_a_sensor_outside_every_group_does_not_count() -> None:
    """Bounds come only from the sensors a group names."""
    plan = _plan("front", "rear", "gps", specs=INSTRUMENTS[:1], groups=(_rig("front", "rear"),))
    measured = run_metrics({"front": _span(0, 1), "rear": _span(0, 1), "gps": _span(5, 9)}, plan)
    assert _statuses(measured.groups["rig"].outcomes) == {
        NAME_SENSOR_SPREAD: EvaluationStatus.PASS,
        NAME_SENSOR_OVERLAP: EvaluationStatus.PASS,
    }
    assert measured.sensors["gps"].compared_clock is None


# -- scheduling -----------------------------------------------------------------------


def test_sensors_read_in_parallel_keep_plan_order_and_report_progress() -> None:
    """Results come back in plan order whatever order the workers finish in."""
    names = [f"cam{i}" for i in range(4)]
    started: list[str] = []
    done: list[str] = []
    lock = threading.Lock()

    def _start(_index: int, _total: int, name: str) -> None:
        with lock:
            started.append(name)

    def _done(_index: int, total: int, measured: object) -> None:
        assert total == 4
        with lock:
            done.append(measured.sensor_name)  # type: ignore[attr-defined]

    stats: dict[str, dict[str, float]] = {}
    measured = run_metrics(
        {name: _span(0, 1) for name in names},
        _plan(*names, specs=INSTRUMENTS[:1]),
        max_workers=4,
        on_sensor_start=_start,
        on_sensor_done=_done,
        stats=stats,
    )

    assert list(measured.sensors) == names
    assert sorted(started) == sorted(done) == names
    assert set(stats) == set(names)
    assert all("read_ms" in timing for timing in stats.values())


def test_judge_rolls_a_session_up() -> None:
    """Measure once, judge many: a stricter policy fails the same measurements."""
    measured = _group({"front": _span(0, 10), "rear": _span(2, 10)})
    lenient = Thresholds(max_sensor_spread_ns=3 * _SECOND, max_non_overlap_percent=50.0)
    assert judge(measured, lenient).status.value == "PASS"
    failed = judge(measured, attrs.evolve(lenient, max_sensor_spread_ns=_SECOND))
    assert failed.status.value == "FAIL"
    assert failed.groups["rig"][NAME_SENSOR_SPREAD].status is EvaluationStatus.FAIL
