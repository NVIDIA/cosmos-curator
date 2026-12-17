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

"""Unit tests for re-judging stored measurements under a new policy: new verdicts, no source opened."""

import datetime
from fractions import Fraction

import pytest

from cosmos_curator.next.recipes.data_integrity import reevaluate, store
from cosmos_curator.next.recipes.data_integrity.session_runner import SessionResult
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data_integrity import identity
from cosmos_curator.sensors.data_integrity.engine import REASON_NO_COMMON_CLOCK
from cosmos_curator.sensors.data_integrity.instruments import (
    DEFAULT_THRESHOLDS,
    SESSION_INSTRUMENTS,
    Thresholds,
)
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import (
    CAMERA_INSTRUMENTS,
    incomplete_result,
    make_result,
)

SESSION = "/data/session"
SPREAD = SESSION_INSTRUMENTS[0].name

#: Tight enough to fail a 1% drift that the default 5% policy passes.
STRICT = Thresholds(max_rate_deviation_percent=0.1)
#: Tight enough to fail any skew, which the one-second default passes.
NO_SKEW = Thresholds(max_sensor_spread_ns=0)

_PERIOD_NS = 10_000_000
_SKEW_NS = 1_000_000
#: Before any re-judge, which stamps its rows with the current time.
_EARLIER = datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)
_LATER = datetime.datetime(2021, 1, 1, tzinfo=datetime.UTC)


def _ticks(n: int = 10, *, start: int = 0, period: int = _PERIOD_NS) -> list[int]:
    return [start + i * period for i in range(n)]


def _write(root: str, result: SessionResult, *, created_at: datetime.datetime = _EARLIER) -> str:
    """Write one session run judged under the defaults."""
    run_id = store.new_run_id()
    rows = store.session_rows(
        result.session_path,
        files=result.inputs.files,
        selectors=dict.fromkeys(result.inputs.files, (identity.SELECTOR_VIDEO_STREAM, "0")),
        num_expected_sensor_inputs=result.num_expected_sensor_inputs,
        unresolved=result.inputs.unresolved,
        measurements=result.measurements,
        judgment=result.judgment,
        error=result.error,
        thresholds=DEFAULT_THRESHOLDS,
        run_id=run_id,
        created_at=created_at,
    )
    return store.write_run(
        root,
        rows,
        session_path=result.session_path,
        thresholds=DEFAULT_THRESHOLDS,
        tool="di",
        run_id=run_id,
        created_at=created_at,
    )


def _drifting() -> SessionResult:
    return make_result({"front": _ticks(period=int(_PERIOD_NS * 1.01))})


def _skewed(**kwargs: object) -> SessionResult:
    return make_result(
        {"front": _ticks(), "rear": _ticks(start=_SKEW_NS)},
        groups={"rig": ["front", "rear"]},
        **kwargs,  # type: ignore[arg-type]
    )


def _rate_verdicts(root: str) -> dict[str, dict[str, object]]:
    """Every stored rate verdict, by the policy that produced it."""
    return {str(row["policy_id"]): row for row in store.read_evaluations(root) if row["metric_name"] == "rate"}


def _group_verdicts(root: str, thresholds: Thresholds) -> dict[tuple[str, str], dict[str, object]]:
    """Every stored group verdict under ``thresholds``, by group and metric."""
    return {
        (str(row["group_name"]), str(row["metric_name"])): row
        for row in store.read_session_evaluations(root)
        if row["policy_id"] == store.policy_id(thresholds)
    }


@pytest.fixture
def measured(store_root: str) -> tuple[str, str]:
    """Build a store holding one 1%-drifting sensor, judged under the defaults."""
    return store_root, _write(store_root, _drifting())


@pytest.fixture
def session_measured(store_root: str) -> tuple[str, str]:
    """Build a store holding two slightly-skewed sensors compared in one group."""
    return store_root, _write(store_root, _skewed())


def test_tightening_a_threshold_flips_the_verdict(measured: tuple[str, str]) -> None:
    """Same facts, stricter policy, different answer."""
    root, _ = measured
    assert _rate_verdicts(root)[store.policy_id(DEFAULT_THRESHOLDS)]["check_status"] == "PASS"
    reevaluate.reevaluate(root, thresholds=STRICT)
    assert _rate_verdicts(root)[store.policy_id(STRICT)]["check_status"] == "FAIL"


def test_re_evaluation_opens_no_source(measured: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the metric datasets are read."""

    def _explode(*_args: object, **_kwargs: object) -> None:
        pytest.fail("re-evaluation tried to look at a source")

    monkeypatch.setattr(store, "content_identity", _explode)
    root, _ = measured
    reevaluate.reevaluate(root, thresholds=STRICT)
    assert store.policy_id(STRICT) in _rate_verdicts(root)


def test_a_re_judge_commits_like_any_other_run(measured: tuple[str, str]) -> None:
    """Its verdicts become visible only through its own commit row."""
    root, measurement_run = measured
    rejudge_run = reevaluate.reevaluate(root, thresholds=STRICT)
    assert store.completed_runs(root) == frozenset({measurement_run, rejudge_run})
    row = next(run for run in store.read_runs(root) if run["run_id"] == rejudge_run)
    assert (row["tool"], row["policy_id"], row["num_streams"]) == ("di-reevaluate", store.policy_id(STRICT), None)


def test_a_re_judge_ignores_measurements_that_never_committed(
    measured: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Facts from a torn write must not acquire a fresh verdict."""
    root, measurement_run = measured

    def _boom(*_args: object, **_kwargs: object) -> None:
        msg = "killed before the commit"
        raise RuntimeError(msg)

    monkeypatch.setattr(store, "commit_run", _boom)
    with pytest.raises(RuntimeError, match="killed before the commit"):
        _write(root, make_result({"torn": _ticks()}), created_at=_LATER)
    monkeypatch.undo()

    reevaluate.reevaluate(root, thresholds=STRICT)
    rejudged = [row for row in store.read_evaluations(root) if row["policy_id"] == store.policy_id(STRICT)]
    assert {row["measurement_run_id"] for row in rejudged} == {measurement_run}


def test_both_generations_of_verdict_survive(measured: tuple[str, str]) -> None:
    """A re-judge adds rows beside the originals."""
    root, _ = measured
    reevaluate.reevaluate(root, thresholds=STRICT)
    assert set(_rate_verdicts(root)) == {store.policy_id(DEFAULT_THRESHOLDS), store.policy_id(STRICT)}


def test_re_judged_rows_point_back_at_the_measuring_run(measured: tuple[str, str]) -> None:
    """``run_id <> measurement_run_id`` isolates re-evaluated rows."""
    root, measurement_run = measured
    rejudge_run = reevaluate.reevaluate(root, thresholds=STRICT)
    verdicts = _rate_verdicts(root)
    original, rejudged = verdicts[store.policy_id(DEFAULT_THRESHOLDS)], verdicts[store.policy_id(STRICT)]
    assert original["run_id"] == original["measurement_run_id"] == measurement_run
    assert (rejudged["run_id"], rejudged["measurement_run_id"]) == (rejudge_run, measurement_run)


def test_re_judged_row_keeps_the_measuring_instrument_version(measured: tuple[str, str]) -> None:
    """A re-judge does not re-measure, so it must not claim the current code measured."""
    root, _ = measured
    (stored,) = store.read_measurements(root, "rate")
    reevaluate.reevaluate(root, thresholds=STRICT)
    assert _rate_verdicts(root)[store.policy_id(STRICT)]["instrument_version"] == stored["instrument_version"]


def test_re_judging_under_the_same_policy_supersedes_itself(measured: tuple[str, str]) -> None:
    """An unchanged policy lands on the same ``policy_id``, so the newest verdict wins."""
    root, _ = measured
    rerun = reevaluate.reevaluate(root, thresholds=DEFAULT_THRESHOLDS)
    verdicts = _rate_verdicts(root)
    assert set(verdicts) == {store.policy_id(DEFAULT_THRESHOLDS)}
    assert verdicts[store.policy_id(DEFAULT_THRESHOLDS)]["run_id"] == rerun


def test_every_metric_is_re_judged(measured: tuple[str, str]) -> None:
    """A policy is judged as a whole, not just the metric whose threshold moved."""
    root, _ = measured
    reevaluate.reevaluate(root, thresholds=STRICT)
    rejudged = {
        row["metric_name"] for row in store.read_evaluations(root) if row["policy_id"] == store.policy_id(STRICT)
    }
    assert rejudged == {spec.name for spec in CAMERA_INSTRUMENTS}


def test_a_metric_that_never_ran_stays_skipped(store_root: str) -> None:
    """A null row has no measurement to rebuild, and no threshold can change that."""
    _write(store_root, make_result({"front": _ticks()}, expected_hz=None, avg_frame_rate=Fraction(0, 1)))
    reevaluate.reevaluate(store_root, thresholds=STRICT)
    rejudged = _rate_verdicts(store_root)[store.policy_id(STRICT)]
    assert (rejudged["check_status"], rejudged["margin"], rejudged["threshold"]) == ("SKIPPED", None, None)
    assert rejudged["reason"] == reevaluate.REASON_NEVER_RAN


def test_an_undefined_measurement_stays_skipped(store_root: str) -> None:
    """A rebuilt-but-undefined measurement is skipped for the same reason as the first time."""
    _write(store_root, make_result({"front": _ticks(1)}))
    reevaluate.reevaluate(store_root, thresholds=STRICT)
    assert _rate_verdicts(store_root)[store.policy_id(STRICT)]["check_status"] == "SKIPPED"


def test_an_incomplete_session_has_nothing_to_re_judge(store_root: str) -> None:
    """A session not measured through stored no measurements, so a re-judge adds no verdicts."""
    _write(store_root, incomplete_result(SESSION))
    reevaluate.reevaluate(store_root, thresholds=STRICT)
    assert store.read_evaluations(store_root) == []
    assert store.read_session_evaluations(store_root) == []
    assert store.session_rollup(store_root)["status"] == "INCOMPLETE"


# -- group verdicts -------------------------------------------------------------------


def test_a_group_verdict_is_re_judged_too(session_measured: tuple[str, str]) -> None:
    """Tightening the spread policy flips the stored group verdict."""
    root, _ = session_measured
    assert _group_verdicts(root, DEFAULT_THRESHOLDS)[("rig", SPREAD)]["check_status"] == "PASS"
    reevaluate.reevaluate(root, thresholds=NO_SKEW)
    assert _group_verdicts(root, NO_SKEW)[("rig", SPREAD)]["check_status"] == "FAIL"


def test_a_re_judged_group_verdict_points_back_at_the_measuring_run(session_measured: tuple[str, str]) -> None:
    """Same provenance rule as a sensor verdict."""
    root, measurement_run = session_measured
    rejudge_run = reevaluate.reevaluate(root, thresholds=NO_SKEW)
    rejudged = _group_verdicts(root, NO_SKEW)[("rig", SPREAD)]
    assert (rejudged["run_id"], rejudged["measurement_run_id"]) == (rejudge_run, measurement_run)


def test_a_re_judged_group_verdict_moves_the_rollup(session_measured: tuple[str, str]) -> None:
    """The rollup under the new policy fails on the re-judged group verdict."""
    root, _ = session_measured
    reevaluate.reevaluate(root, thresholds=NO_SKEW)
    assert store.session_rollup(root, policy=store.policy_id(DEFAULT_THRESHOLDS))["status"] == "PASS"
    assert store.session_rollup(root, policy=store.policy_id(NO_SKEW))["status"] == "FAIL"


def test_every_group_metric_is_re_judged(session_measured: tuple[str, str]) -> None:
    """Both cross-sensor metrics, for every group."""
    root, _ = session_measured
    reevaluate.reevaluate(root, thresholds=NO_SKEW)
    assert set(_group_verdicts(root, NO_SKEW)) == {("rig", spec.name) for spec in SESSION_INSTRUMENTS}


def test_one_metric_in_two_groups_is_re_judged_per_group(store_root: str) -> None:
    """The group is part of the verdict key, so neither group's re-judge replaces the other's."""
    result = make_result(
        {"front": _ticks(), "rear": _ticks(), "gps": _ticks(start=_SKEW_NS)},
        groups={"camera_sync": ["front", "rear"], "rig_sync": ["front", "rear", "gps"]},
    )
    _write(store_root, result)
    reevaluate.reevaluate(store_root, thresholds=NO_SKEW)
    verdicts = _group_verdicts(store_root, NO_SKEW)
    assert verdicts[("camera_sync", SPREAD)]["check_status"] == "PASS"
    assert verdicts[("rig_sync", SPREAD)]["check_status"] == "FAIL"


def test_re_judging_cannot_complete_a_session_a_run_did_not_measure_through(store_root: str) -> None:
    """The newest session row is incomplete, so no policy turns the older verdicts into a pass."""
    _write(store_root, _skewed(), created_at=_EARLIER)
    _write(store_root, incomplete_result(SESSION, expected=2), created_at=_LATER)
    reevaluate.reevaluate(store_root, thresholds=Thresholds(max_sensor_spread_ns=10 * _SKEW_NS))
    (session,) = store.session_rollup(store_root)["sessions"]  # type: ignore[misc]
    assert session["status"] == "INCOMPLETE"


def test_an_undefined_group_measurement_stays_skipped(store_root: str) -> None:
    """A one-sensor group is measured and undefined, and stays skipped under any policy."""
    _write(store_root, make_result({"front": _ticks()}, groups={"rig": ["front"]}))
    reevaluate.reevaluate(store_root, thresholds=NO_SKEW)
    rejudged = _group_verdicts(store_root, NO_SKEW)[("rig", SPREAD)]
    assert rejudged["check_status"] == "SKIPPED"
    assert "num_sensors=1" in str(rejudged["reason"])


def test_a_group_metric_that_never_ran_names_the_clock_instead(store_root: str) -> None:
    """A never-ran row on container PTS re-judges to the clock, not the rate-shaped wording."""
    pts = {"front": TimeAxis("pts_ns", "media:a"), "rear": TimeAxis("pts_ns", "media:b")}
    _write(store_root, _skewed(axes=pts))
    reevaluate.reevaluate(store_root, thresholds=NO_SKEW)
    rejudged = _group_verdicts(store_root, NO_SKEW)[("rig", SPREAD)]
    assert (rejudged["check_status"], rejudged["margin"], rejudged["threshold"]) == ("SKIPPED", None, None)
    assert "container PTS" in str(rejudged["reason"])
    assert reevaluate.REASON_NEVER_RAN not in str(rejudged["reason"])


def test_a_never_ran_row_is_explained_by_the_run_that_measured_it(store_root: str) -> None:
    """A later incomplete row for the session names no clock; the measurement's own row still does."""
    pts = {"front": TimeAxis("pts_ns", "media:a"), "rear": TimeAxis("pts_ns", "media:b")}
    _write(store_root, _skewed(axes=pts), created_at=_EARLIER)
    _write(store_root, incomplete_result(SESSION, expected=2), created_at=_LATER)
    assert [row["timestamp_source"] for row in store.read_sessions(store_root)] == [None]
    reevaluate.reevaluate(store_root, thresholds=NO_SKEW)
    assert "container PTS" in str(_group_verdicts(store_root, NO_SKEW)[("rig", SPREAD)]["reason"])


def test_a_rejudged_skip_names_its_own_groups_clock(store_root: str) -> None:
    """Each group row keeps the clock of its own sensors, not the whole session's mix."""
    pts = TimeAxis("pts_ns", "media:a")
    result = make_result(
        {"front": _ticks(), "rear": _ticks(), "gps": _ticks(start=_SKEW_NS)},
        axes={"front": pts, "rear": TimeAxis("pts_ns", "media:b")},
        groups={"cameras": ["front", "rear"], "rig": ["gps"]},
    )
    _write(store_root, result)
    reevaluate.reevaluate(store_root, thresholds=NO_SKEW)
    verdicts = _group_verdicts(store_root, NO_SKEW)
    assert "container PTS" in str(verdicts[("cameras", SPREAD)]["reason"])
    assert "num_sensors=1" in str(verdicts[("rig", SPREAD)]["reason"])


def test_a_rejudged_skip_without_a_common_clock_says_so(store_root: str) -> None:
    """Sensor timestamps on two clocks re-judge to the same reason the run gave."""
    _write(store_root, _skewed(axes={"rear": TimeAxis("eof_ns", "gps")}))
    reevaluate.reevaluate(store_root, thresholds=NO_SKEW)
    assert {str(row["reason"]) for row in _group_verdicts(store_root, NO_SKEW).values()} == {REASON_NO_COMMON_CLOCK}


def test_a_store_holding_no_group_measurements_re_judges_none(measured: tuple[str, str]) -> None:
    """The per-sensor loop must not invent group verdicts."""
    root, _ = measured
    reevaluate.reevaluate(root, thresholds=NO_SKEW)
    assert store.read_session_evaluations(root) == []


def test_rollup_reflects_the_policy_it_is_asked_about(measured: tuple[str, str]) -> None:
    """Two verdict generations coexist, so a rollup has to say which one it means."""
    root, _ = measured
    reevaluate.reevaluate(root, thresholds=STRICT)
    assert store.session_rollup(root, policy=store.policy_id(DEFAULT_THRESHOLDS))["status"] == "PASS"
    assert store.session_rollup(root, policy=store.policy_id(STRICT))["status"] == "FAIL"
