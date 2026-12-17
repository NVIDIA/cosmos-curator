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

"""Unit tests for the Lance-backed data-integrity store."""

import ast
import datetime
import json
import math
import pathlib
from fractions import Fraction

import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.core.utils.storage.storage_client import StorageStat
from cosmos_curator.core.utils.storage_cli import StorageCliError
from cosmos_curator.next.recipes.data_integrity import storage_io, store, store_schema
from cosmos_curator.next.recipes.data_integrity.session_runner import SessionResult
from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data_integrity import identity
from cosmos_curator.sensors.data_integrity.instruments import (
    DEFAULT_THRESHOLDS,
    INSTRUMENTS,
    SESSION_INSTRUMENTS,
    Thresholds,
)
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import (
    CAMERA_INSTRUMENTS,
    incomplete_result,
    make_result,
)

SESSION = "/data/session"
FRONT = f"{SESSION}/front.mp4"
REAR = f"{SESSION}/rear.mp4"
SPREAD = SESSION_INSTRUMENTS[0].name
OVERLAP = SESSION_INSTRUMENTS[1].name

_PERIOD_NS = 10_000_000  # 100 Hz
_SECOND = 1_000_000_000

#: Write stamps for tests where one run supersedes another, distinct so no two tie.
_EARLIER = datetime.datetime(2029, 1, 1, tzinfo=datetime.UTC)
_LATER = datetime.datetime(2030, 1, 1, tzinfo=datetime.UTC)
_LATEST = datetime.datetime(2031, 1, 1, tzinfo=datetime.UTC)


def _ticks(n: int = 10, *, start: int = 0, period: int = _PERIOD_NS) -> list[int]:
    return [start + i * period for i in range(n)]


def _rows(
    result: SessionResult,
    *,
    run_id: str,
    created_at: datetime.datetime,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
    storage_stats: dict[str, StorageStat] | None = None,
) -> dict[str, list[dict[str, object]]]:
    return store.session_rows(
        result.session_path,
        files=result.inputs.files,
        selectors=dict.fromkeys(result.inputs.files, (identity.SELECTOR_VIDEO_STREAM, "0")),
        num_expected_sensor_inputs=result.num_expected_sensor_inputs,
        unresolved=result.inputs.unresolved,
        measurements=result.measurements,
        judgment=result.judgment,
        error=result.error,
        thresholds=thresholds,
        run_id=run_id,
        created_at=created_at,
        storage_stats=storage_stats,
    )


def _write(
    root: str,
    result: SessionResult,
    *,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
    created_at: datetime.datetime = _EARLIER,
    storage_stats: dict[str, StorageStat] | None = None,
) -> str:
    """Write one session run, judged under ``thresholds``."""
    run_id = store.new_run_id()
    rows = _rows(result, run_id=run_id, created_at=created_at, thresholds=thresholds, storage_stats=storage_stats)
    return store.write_run(
        root,
        rows,
        session_path=result.session_path,
        thresholds=thresholds,
        tool="di",
        run_id=run_id,
        created_at=created_at,
    )


def _one(session_path: str = SESSION, **kwargs: object) -> SessionResult:
    """Build a session of one camera, no groups."""
    return make_result({"front": _ticks()}, session_path=session_path, **kwargs)  # type: ignore[arg-type]


def _rig(session_path: str = SESSION, *, offset_ns: int = 0, **kwargs: object) -> SessionResult:
    """Build two cameras compared in one group, ``offset_ns`` out of step."""
    return make_result(
        {"front": _ticks(), "rear": _ticks(start=offset_ns)},
        session_path=session_path,
        groups={"rig": ["front", "rear"]},
        **kwargs,  # type: ignore[arg-type]
    )


def _append_session(
    root: str,
    session_path: str,
    *,
    expected: int,
    measured: int,
    error: str | None = None,
    created_at: datetime.datetime = _LATEST,
) -> str:
    """Commit one hand-built ``session.lance`` row with no sensor rows of its own."""
    run_id = store.new_run_id()
    store.append_rows(
        [
            store.session_row(
                session_id=store.session_key(session_path),
                run_id=run_id,
                created_at=created_at,
                session_path=session_path,
                num_expected_sensor_inputs=expected,
                num_measured_sensor_inputs=measured,
                error=error,
            )
        ],
        store.join(root, store_schema.SESSION_DATASET),
        store_schema.SESSION_SCHEMA,
        None,
    )
    store.commit_run(
        root,
        run_id=run_id,
        created_at=created_at,
        tool="data-integrity",
        session_path=None,
        thresholds=DEFAULT_THRESHOLDS,
        num_streams=measured,
        storage_options=None,
    )
    return run_id


#: Modules the storage layer sits *below*.
_CLI_MODULES = frozenset(
    {
        "cosmos_curator.next.recipes.data_integrity.cli_support",
        "cosmos_curator.next.recipes.data_integrity.session_cli",
        "cosmos_curator.next.recipes.data_integrity.session_runner",
        "cosmos_curator.next.recipes.data_integrity.report",
        "cosmos_curator.next.recipes.data_integrity.sources",
    }
)
_MODULE_DIRS = (pathlib.Path(store.__file__).parent, pathlib.Path(identity.__file__).parent)


def _module_source(module: str) -> str:
    for directory in _MODULE_DIRS:
        path = directory / f"{module}.py"
        if path.exists():
            return path.read_text()
    msg = f"no such data-integrity module: {module}"
    raise AssertionError(msg)


@pytest.mark.parametrize("module", ["store", "store_schema", "reevaluate", "results", "instruments", "identity"])
def test_the_storage_layer_does_not_import_the_cli(module: str) -> None:
    """Results flow up to the CLIs, never down."""
    imported = {
        node.module
        for node in ast.walk(ast.parse(_module_source(module)))
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert imported & _CLI_MODULES == set()


def test_the_two_verdict_schemas_agree_on_every_shared_column() -> None:
    """A sensor verdict and a group verdict differ only in what they are a verdict *about*."""
    subject = {"stream_id", "source", "session_id", "group_name", "session_path"}

    def shared(schema: pa.Schema) -> list[tuple[str, pa.DataType, bool]]:
        return [(f.name, f.type, f.nullable) for f in schema if f.name not in subject]

    assert shared(store_schema.EVALUATION_SCHEMA)
    assert shared(store_schema.EVALUATION_SCHEMA) == shared(store_schema.SESSION_EVALUATION_SCHEMA)


def test_first_write_creates_the_store(store_root: str) -> None:
    """The root does not have to exist; a first run creates every dataset it needs."""
    _write(store_root, _rig())
    root = pathlib.Path(store_root)
    for name in (
        store_schema.STREAM_DATASET,
        store_schema.EVALUATION_DATASET,
        store_schema.RUN_DATASET,
        store_schema.SESSION_DATASET,
        store_schema.SESSION_EVALUATION_DATASET,
        store_schema.MANIFEST_NAME,
        *(store_schema.metric_dataset_path(spec.name) for spec in CAMERA_INSTRUMENTS),
        *(store_schema.session_metric_dataset_path(spec.name) for spec in SESSION_INSTRUMENTS),
    ):
        assert (root / name).exists(), name


def test_stream_row_carries_identity_and_session_context(store_root: str) -> None:
    """A sensor row: its key, file, selector, sensor name and session."""
    _write(store_root, _one())
    (row,) = store.read_streams(store_root)
    assert row["stream_id"] == store.stream_key(
        FRONT, selector_type=identity.SELECTOR_VIDEO_STREAM, selector_value="0", sensor_name="front"
    )
    assert (row["source"], row["sensor_name"], row["session_path"]) == (FRONT, "front", SESSION)
    assert row["session_id"] == identity.session_id(SESSION)
    assert row["relative_key"] == "front.mp4"
    assert (row["selector_type"], row["selector_value"]) == (identity.SELECTOR_VIDEO_STREAM, "0")
    assert (row["codec_name"], row["has_bframes"], row["num_samples"]) == ("h264", False, 10)
    assert "error" not in row


@pytest.mark.parametrize(
    ("axis", "source"),
    [(TimeAxis("eof_ns", "vehicle"), "sensor"), (TimeAxis("pts_ns", f"media:{FRONT}"), "container_pts")],
)
def test_a_stream_row_records_the_field_and_clock_it_was_read_on(store_root: str, axis: TimeAxis, source: str) -> None:
    """The clock every timing column was measured on cannot be recovered later, so it is stored."""
    _write(store_root, _one(axes={"front": axis}))
    (row,) = store.read_streams(store_root)
    assert (row["timestamp_source"], row["timestamp_field"], row["clock"]) == (source, axis.field, axis.clock)


def test_two_sensors_reading_one_file_are_two_streams(store_root: str) -> None:
    """The key includes the sensor name, so neither sensor's rows replace the other's."""
    result = make_result({"front": _ticks(), "front_pts": _ticks()}, sources={"front": FRONT, "front_pts": FRONT})
    _write(store_root, result)
    rows = store.read_streams(store_root)
    assert sorted(str(row["sensor_name"]) for row in rows) == ["front", "front_pts"]
    assert len({row["stream_id"] for row in rows}) == 2


_GPS_TO_VEHICLE = ClockMap("gps", "vehicle", np.array([0, 100 * _SECOND]), np.array([5 * _SECOND, 105 * _SECOND]))


def test_a_stream_row_keeps_both_the_own_clock_and_compared_bounds(store_root: str) -> None:
    """GPS is stored on its receiver clock, and beside it the bounds spread and overlap compared."""
    result = make_result(
        {"front": _ticks(start=6 * _SECOND), "gps": _ticks(start=_SECOND)},
        axes={"gps": TimeAxis("timestamp", "gps")},
        groups={"rig": ["front", "gps"]},
        clock_mappings={"gps": _GPS_TO_VEHICLE},
    )
    _write(store_root, result)
    rows = {row["sensor_name"]: row for row in store.read_streams(store_root)}
    gps = rows["gps"]
    assert (gps["clock"], gps["start_ns"]) == ("gps", _SECOND)
    assert (gps["compared_clock"], gps["compared_start_ns"]) == ("vehicle", 6 * _SECOND)
    assert gps["compared_end_ns"] == 6 * _SECOND + 9 * _PERIOD_NS
    assert rows["front"]["compared_clock"] == "vehicle"


def test_a_sensor_outside_every_group_has_no_compared_bounds(store_root: str) -> None:
    """Compared bounds belong to a group; a lone sensor has none."""
    _write(store_root, _one())
    (row,) = store.read_streams(store_root)
    assert (row["compared_clock"], row["compared_start_ns"], row["compared_end_ns"]) == (None, None, None)


def test_measured_but_undefined_keeps_its_numbers(store_root: str) -> None:
    """``is_defined`` False still has real values to save, NaN included."""
    _write(store_root, make_result({"front": _ticks(1)}))
    (rate,) = store.read_measurements(store_root, "rate")
    assert rate["is_defined"] is False
    assert rate["period_deviation_percent"] is not None
    assert math.isnan(rate["period_deviation_percent"])  # type: ignore[arg-type]
    (ordering,) = store.read_measurements(store_root, "timestamp_ordering")
    assert ordering["is_defined"] is False
    assert ordering["num_samples"] == 1


def test_metric_that_never_ran_is_an_explicit_null_row(store_root: str) -> None:
    """A metric considered but unable to run stays distinguishable from one not in the run."""
    _write(store_root, _one(expected_hz=None, avg_frame_rate=Fraction(0, 1)))

    (rate,) = store.read_measurements(store_root, "rate")
    assert rate["is_defined"] is None
    assert all(rate[name] is None for name in ("period_deviation_percent", "expected_hz", "num_samples"))

    verdicts = {row["metric_name"]: row for row in store.read_evaluations(store_root)}
    assert (verdicts["rate"]["check_status"], verdicts["rate"]["margin"], verdicts["rate"]["threshold"]) == (
        "SKIPPED",
        None,
        None,
    )
    assert verdicts["timestamp_ordering"]["check_status"] == "PASS"


def test_verdict_carries_margin_threshold_and_both_run_ids(store_root: str) -> None:
    """A stored verdict explains itself: what was applied, how far off, and whose facts."""
    run_id = _write(store_root, _one())
    rate = next(row for row in store.read_evaluations(store_root) if row["metric_name"] == "rate")
    assert rate["run_id"] == rate["measurement_run_id"] == run_id
    assert rate["threshold"] == DEFAULT_THRESHOLDS.max_rate_deviation_percent
    assert rate["margin"] is not None
    assert json.loads(str(rate["thresholds_json"]))["max_gaps"] == DEFAULT_THRESHOLDS.max_gaps
    assert rate["policy_id"] == store.policy_id(DEFAULT_THRESHOLDS)


def test_failing_check_is_stored_as_fail(store_root: str) -> None:
    """A verdict outside the policy is FAIL with a negative margin."""
    thresholds = Thresholds(max_rate_deviation_percent=0.5)
    drifting = make_result({"front": _ticks(period=int(_PERIOD_NS * 1.03))}, thresholds=thresholds)
    _write(store_root, drifting, thresholds=thresholds)
    rate = next(row for row in store.read_evaluations(store_root) if row["metric_name"] == "rate")
    assert rate["check_status"] == "FAIL"
    assert float(rate["margin"]) < 0  # type: ignore[arg-type]


def test_re_running_supersedes_rather_than_duplicating(store_root: str) -> None:
    """Append-only keeps history, but "current state" is one row per key."""
    first = _write(store_root, _one(), created_at=_EARLIER)
    second = _write(store_root, _one(), created_at=_LATER)
    assert first != second
    assert len(store.read_streams(store_root, latest=False)) == 2
    (latest,) = store.read_streams(store_root)
    assert latest["run_id"] == second
    assert len(store.read_measurements(store_root, "rate", latest=False)) == 2
    assert len(store.read_measurements(store_root, "rate")) == 1


def test_run_id_breaks_a_timestamp_tie_deterministically(store_root: str) -> None:
    """Every row one run writes shares a timestamp, so timestamps alone give no total order."""
    written = sorted(_write(store_root, _one(), created_at=_EARLIER) for _ in range(2))
    (winner,) = store.read_streams(store_root)
    assert winner["run_id"] == written[-1]


def _fail_the_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: object, **_kwargs: object) -> None:
        msg = "killed before the commit"
        raise RuntimeError(msg)

    monkeypatch.setattr(store, "commit_run", _boom)


def test_a_run_that_never_committed_is_not_readable(store_root: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows without a commit describe a torn write."""
    _fail_the_commit(monkeypatch)
    with pytest.raises(RuntimeError, match="killed before the commit"):
        _write(store_root, _rig())
    assert store.read_streams(store_root) == []
    assert store.read_measurements(store_root, "rate") == []
    assert store.read_evaluations(store_root) == []
    assert store.read_sessions(store_root) == []
    assert store.read_session_measurements(store_root, SPREAD) == []
    assert len(store.read_streams(store_root, include_incomplete=True)) == 2


def test_an_uncommitted_run_does_not_hide_the_committed_row_beneath_it(
    store_root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The newest row wins only among committed ones."""
    good = _write(store_root, _one(), created_at=_EARLIER)
    _fail_the_commit(monkeypatch)
    with pytest.raises(RuntimeError, match="killed before the commit"):
        _write(store_root, _one(), created_at=_LATER)
    (row,) = store.read_streams(store_root)
    assert row["run_id"] == good


def test_the_run_ledger_records_every_finished_run(store_root: str) -> None:
    """The commit row is the run's provenance."""
    run_id = _write(store_root, _rig(), created_at=store.utc_now())
    assert store.completed_runs(store_root) == frozenset({run_id})
    (row,) = store.read_runs(store_root)
    assert (row["run_id"], row["tool"], row["session_path"]) == (run_id, "di", SESSION)
    assert row["policy_id"] == store.policy_id(DEFAULT_THRESHOLDS)
    assert row["num_streams"] == 2
    assert row["store_schema_version"] == store_schema.STORE_SCHEMA_VERSION == 7
    assert row["committed_at"] >= row["created_at"]


# -- session rows ---------------------------------------------------------------------


def test_a_measured_session_records_its_coverage(store_root: str) -> None:
    """The session's own row: its key, and every sensor it needed measured."""
    run_id = _write(store_root, _rig())
    (row,) = store.read_sessions(store_root)
    assert row["session_id"] == identity.session_id(SESSION)
    assert row["locator_namespace"] == identity.NAMESPACE_LOCAL
    assert row["run_id"] == run_id
    assert (row["num_expected_sensor_inputs"], row["num_measured_sensor_inputs"]) == (2, 2)
    assert (row["unresolved_sensor_names"], row["unresolved_reasons"]) == ([], [])
    assert row["error"] is None
    assert row["timestamp_source"] == "sensor"


def test_an_incomplete_session_records_why_and_nothing_else(store_root: str) -> None:
    """Unresolved sensors are named with their reasons, and no sensor or metric rows are written."""
    result = incomplete_result(
        SESSION,
        expected=3,
        files={"front": FRONT},
        unresolved={"rear": "missing", "side": "ambiguous"},
        error="sensor 'rear': missing; sensor 'side': ambiguous",
    )
    _write(store_root, result)
    (row,) = store.read_sessions(store_root)
    assert (row["num_expected_sensor_inputs"], row["num_measured_sensor_inputs"]) == (3, 0)
    assert row["unresolved_sensor_names"] == ["rear", "side"]
    assert row["unresolved_reasons"] == ["missing", "ambiguous"]
    assert row["error"] == "sensor 'rear': missing; sensor 'side': ambiguous"
    assert row["timestamp_source"] is None
    assert store.read_streams(store_root) == []
    assert store.read_evaluations(store_root) == []
    assert store.read_session_evaluations(store_root) == []
    assert store.session_rollup(store_root)["status"] == "INCOMPLETE"


@pytest.mark.parametrize(
    ("axes", "expected"),
    [
        ({}, "sensor"),
        ({"front": TimeAxis("pts_ns", "media:a"), "rear": TimeAxis("pts_ns", "media:b")}, "container_pts"),
        ({"rear": TimeAxis("pts_ns", "media:b")}, "mixed"),
    ],
)
def test_a_session_records_which_clock_its_compared_sensors_shared(
    store_root: str, axes: dict[str, TimeAxis], expected: str
) -> None:
    """The roll-up of the compared sensors' clocks, which is what explains a never-ran group metric."""
    _write(store_root, _rig(axes=axes))
    (row,) = store.read_sessions(store_root)
    assert row["timestamp_source"] == expected


def test_a_group_metric_that_never_ran_stores_null_columns(store_root: str) -> None:
    """On container PTS the group metrics never run; a stored zero spread would be re-judged into a pass."""
    pts = {"front": TimeAxis("pts_ns", "media:a"), "rear": TimeAxis("pts_ns", "media:b")}
    _write(store_root, _rig(axes=pts))
    for spec in SESSION_INSTRUMENTS:
        (measurement,) = store.read_session_measurements(store_root, spec.name)
        assert measurement["is_defined"] is None
        assert all(measurement[name] is None for name in spec.field_names)
        assert measurement["timestamp_source"] == "container_pts"
        assert measurement["clock"] is None
    verdicts = {row["metric_name"]: row for row in store.read_session_evaluations(store_root)}
    assert {row["check_status"] for row in verdicts.values()} == {"SKIPPED"}
    assert "container PTS" in str(verdicts[SPREAD]["reason"])


def test_group_measurements_round_trip_as_typed_columns(store_root: str) -> None:
    """A group row names its group, its sensors and the clock it compared on, with typed numbers."""
    _write(store_root, _rig(offset_ns=_SECOND))
    (spread,) = store.read_session_measurements(store_root, SPREAD)
    assert (spread["group_name"], spread["sensor_names"], spread["clock"]) == ("rig", ["front", "rear"], "vehicle")
    assert spread["is_defined"] is True
    assert (spread["start_spread_ns"], spread["stop_spread_ns"], spread["num_sensors"]) == (_SECOND, _SECOND, 2)
    assert "unmeasured_sensor_names" not in spread


def test_one_metric_in_two_groups_is_stored_and_judged_per_group(store_root: str) -> None:
    """The group is part of the key, so camera_sync and rig_sync do not replace each other."""
    result = make_result(
        {"front": _ticks(), "rear": _ticks(), "gps": _ticks(start=_SECOND)},
        groups={"camera_sync": ["front", "rear"], "rig_sync": ["front", "rear", "gps"]},
    )
    _write(store_root, result)
    spreads = {row["group_name"]: row for row in store.read_session_measurements(store_root, SPREAD)}
    assert set(spreads) == {"camera_sync", "rig_sync"}
    assert (spreads["camera_sync"]["start_spread_ns"], spreads["rig_sync"]["start_spread_ns"]) == (0, _SECOND)
    verdicts = {
        (row["group_name"], row["metric_name"]): row["check_status"]
        for row in store.read_session_evaluations(store_root)
    }
    assert verdicts[("camera_sync", SPREAD)] == "PASS"
    assert len(verdicts) == 4


def test_a_one_sensor_group_is_measured_and_undefined(store_root: str) -> None:
    """Nothing to compare is measured-and-undefined, not never-measured."""
    _write(store_root, make_result({"front": _ticks()}, groups={"rig": ["front"]}))
    (spread,) = store.read_session_measurements(store_root, SPREAD)
    assert (spread["is_defined"], spread["num_sensors"]) == (False, 1)
    verdict = next(row for row in store.read_session_evaluations(store_root) if row["metric_name"] == SPREAD)
    assert verdict["check_status"] == "SKIPPED"
    assert "num_sensors=1" in str(verdict["reason"])


def test_a_group_verdict_carries_its_policy_and_both_run_ids(store_root: str) -> None:
    """The same provenance a sensor verdict carries."""
    run_id = _write(store_root, _rig())
    verdict = next(row for row in store.read_session_evaluations(store_root) if row["metric_name"] == SPREAD)
    assert verdict["run_id"] == verdict["measurement_run_id"] == run_id
    assert verdict["policy_id"] == store.policy_id(DEFAULT_THRESHOLDS)
    assert verdict["threshold"] == DEFAULT_THRESHOLDS.max_sensor_spread_ns
    assert verdict["group_name"] == "rig"


def test_re_running_a_session_supersedes_its_own_rows(store_root: str) -> None:
    """Newest per session, per (session, group) and per (session, group, metric, policy)."""
    _write(store_root, _rig(), created_at=_EARLIER)
    second = _write(store_root, _rig(), created_at=_LATER)
    (session,) = store.read_sessions(store_root)
    (spread,) = store.read_session_measurements(store_root, SPREAD)
    assert session["run_id"] == spread["run_id"] == second
    assert len(store.read_session_evaluations(store_root)) == len(SESSION_INSTRUMENTS)
    assert len(store.read_session_evaluations(store_root, latest=False)) == 2 * len(SESSION_INSTRUMENTS)


def test_a_row_from_a_newer_schema_is_refused_rather_than_half_written(store_root: str) -> None:
    """A store laid down under an older layout cannot take new rows; it needs a fresh root."""

    def _row() -> dict[str, object]:
        return store.session_row(
            session_id=store.session_key(SESSION),
            run_id=store.new_run_id(),
            created_at=_LATEST,
            session_path=SESSION,
            num_expected_sensor_inputs=1,
            num_measured_sensor_inputs=1,
        )

    uri = store.join(store_root, store_schema.SESSION_DATASET)
    legacy = store_schema.SESSION_SCHEMA.remove(store_schema.SESSION_SCHEMA.get_field_index("unresolved_reasons"))
    settled = _row()
    store.append_rows([settled], uri, legacy, None)
    with pytest.raises(OSError, match="Append with different schema"):
        store.append_rows([_row()], uri, store_schema.SESSION_SCHEMA, None)
    history = store.read_sessions(store_root, latest=False, include_incomplete=True)
    assert [row["run_id"] for row in history] == [settled["run_id"]]


# -- rollup ---------------------------------------------------------------------------


def test_session_rollup_ranks_incomplete_over_fail_over_pass(store_root: str) -> None:
    """INCOMPLETE outranks FAIL, because an unmeasured sensor can only be read again."""
    _write(store_root, _rig("/data/a"))
    assert store.session_rollup(store_root)["status"] == "PASS"

    _write(store_root, _rig("/data/b", offset_ns=2 * _SECOND))
    rollup = store.session_rollup(store_root)
    assert rollup["status"] == "FAIL"
    assert rollup["session_status_counts"] == {"PASS": 1, "FAIL": 1, "INCOMPLETE": 0}

    _write(store_root, incomplete_result("/data/c"))
    rollup = store.session_rollup(store_root)
    assert rollup["status"] == "INCOMPLETE"
    assert rollup["session_status_counts"] == {"PASS": 1, "FAIL": 1, "INCOMPLETE": 1}


def test_session_rollup_fails_on_a_failing_sensor(store_root: str) -> None:
    """A per-sensor FAIL fails the rollup."""
    thresholds = Thresholds(max_rate_deviation_percent=0.5)
    drifting = make_result({"front": _ticks(period=int(_PERIOD_NS * 1.03))}, thresholds=thresholds)
    _write(store_root, drifting, thresholds=thresholds)
    rollup = store.session_rollup(store_root)
    assert rollup["status"] == "FAIL"
    assert rollup["stream_status_counts"] == {"PASS": 0, "FAIL": 1, "INCOMPLETE": 0}


def test_session_rollup_forgets_a_failing_metric_the_newest_run_dropped(store_root: str) -> None:
    """A verdict counts only against the measurement it judged, not a later run's."""
    thresholds = Thresholds(max_rate_deviation_percent=0.5)
    timeline = {"front": _ticks(period=int(_PERIOD_NS * 1.03))}
    _write(store_root, make_result(timeline, thresholds=thresholds), thresholds=thresholds)
    assert store.session_rollup(store_root)["status"] == "FAIL"

    without_rate = tuple(spec for spec in CAMERA_INSTRUMENTS if spec.name != "rate")
    rerun = make_result(timeline, specs=without_rate, thresholds=thresholds)
    _write(store_root, rerun, thresholds=thresholds, created_at=_LATEST)
    assert store.session_rollup(store_root)["status"] == "PASS"


def test_session_rollup_drops_a_sensor_the_newest_run_renamed(store_root: str) -> None:
    """A renamed sensor is a new stream; the old name's row is no longer the session's."""
    thresholds = Thresholds(max_rate_deviation_percent=0.5)
    drifting = make_result({"front": _ticks(period=int(_PERIOD_NS * 1.03))}, thresholds=thresholds)
    _write(store_root, drifting, thresholds=thresholds)
    _write(store_root, make_result({"front_camera": _ticks()}, thresholds=thresholds), created_at=_LATEST)

    rollup = store.session_rollup(store_root)
    assert rollup["status"] == "PASS"
    assert rollup["stream_status_counts"] == {"PASS": 1, "FAIL": 0, "INCOMPLETE": 0}


def test_session_rollup_of_an_empty_store_is_incomplete(store_root: str) -> None:
    """Nothing measured is not the same as nothing wrong."""
    assert store.session_rollup(store_root)["status"] == "INCOMPLETE"


def test_session_rollup_under_a_policy_nothing_was_judged_by_is_incomplete(store_root: str) -> None:
    """A store with no verdicts for the requested policy has nothing to call a pass."""
    _write(store_root, _one())
    assert store.session_rollup(store_root, policy=store.policy_id(DEFAULT_THRESHOLDS))["status"] == "PASS"
    other = store.session_rollup(store_root, policy=store.policy_id(Thresholds(max_gaps=99)))
    assert other["status"] == "INCOMPLETE"
    assert other["stream_status_counts"] == {"PASS": 0, "FAIL": 0, "INCOMPLETE": 1}


@pytest.mark.parametrize(
    ("expected", "measured", "error"),
    [(2, 1, None), (1, 0, None), (1, 1, "could not be listed: denied")],
)
def test_session_rollup_is_incomplete_unless_measured_through(
    store_root: str, expected: int, measured: int, error: str | None
) -> None:
    """Fewer sensors measured than expected, none, or an error: not a pass."""
    _write(store_root, _one("/data/good"))
    _append_session(store_root, SESSION, expected=expected, measured=measured, error=error)
    statuses = {row["session_path"]: row["status"] for row in store.session_rollup(store_root)["sessions"]}  # type: ignore[union-attr]
    assert statuses == {"/data/good": "PASS", SESSION: "INCOMPLETE"}


def test_a_partial_rerun_cannot_turn_a_failed_session_into_a_pass(store_root: str) -> None:
    """The newest session row decides coverage; an incomplete one cannot pass."""
    _write(store_root, _rig(offset_ns=2 * _SECOND), created_at=_EARLIER)
    _write(store_root, incomplete_result(SESSION, expected=2), created_at=_LATER)
    (session,) = store.session_rollup(store_root)["sessions"]  # type: ignore[misc]
    assert session["status"] == "INCOMPLETE"


def test_a_complete_run_after_a_partial_one_decides_the_session(store_root: str) -> None:
    """A later run that measures the session through supersedes the incomplete row."""
    _write(store_root, incomplete_result(SESSION, expected=2), created_at=_EARLIER)
    _write(store_root, _rig(), created_at=_LATER)
    assert store.session_rollup(store_root)["status"] == "PASS"


def test_a_session_does_not_borrow_verdicts_from_an_older_run(store_root: str) -> None:
    """Group verdicts count only from the run that wrote the newest session row."""
    strict = Thresholds(max_gaps=7)
    _write(store_root, _rig(thresholds=strict), thresholds=strict, created_at=_EARLIER)
    _write(store_root, _rig(), created_at=_LATER)
    rollup = store.session_rollup(store_root, policy=store.policy_id(strict))
    (session,) = rollup["sessions"]  # type: ignore[misc]
    assert session["status"] == "INCOMPLETE"


def test_a_session_with_no_group_verdicts_is_not_incomplete(store_root: str) -> None:
    """A plan with no cross-sensor groups writes none; that absence says nothing."""
    _write(store_root, _one())
    assert store.session_rollup(store_root)["status"] == "PASS"


def test_session_rollup_refuses_a_store_from_before_schema_6(store_root: str) -> None:
    """A session row counting streams rather than sensor inputs is refused, not guessed at."""
    legacy = pa.schema(
        [
            pa.field("session_id", pa.string(), nullable=False),
            pa.field("run_id", pa.string(), nullable=False),
            pa.field("created_at", pa.timestamp("us", tz="UTC"), nullable=False),
            pa.field("session_path", pa.string(), nullable=False),
            pa.field("num_streams", pa.int64(), nullable=False),
            pa.field("num_unreachable", pa.int64(), nullable=False),
            pa.field("error", pa.string()),
        ]
    )
    run_id = store.new_run_id()
    row = {
        "session_id": store.session_key(SESSION),
        "run_id": run_id,
        "created_at": _LATEST,
        "session_path": SESSION,
        "num_streams": 1,
        "num_unreachable": 0,
        "error": None,
    }
    store.append_rows([row], store.join(store_root, store_schema.SESSION_DATASET), legacy, None)
    store.commit_run(
        store_root,
        run_id=run_id,
        created_at=_LATEST,
        tool="di",
        session_path=SESSION,
        thresholds=DEFAULT_THRESHOLDS,
        num_streams=1,
        storage_options=None,
    )
    with pytest.raises(ValueError, match="schema 5 or earlier; session rollups need schema 6 or later"):
        store.session_rollup(store_root)


# -- manifest, builders, provenance ---------------------------------------------------


def test_manifest_records_the_run(store_root: str) -> None:
    """Provenance for the most recent run."""
    run_id = _write(store_root, _rig())
    manifest = store.read_manifest(store_root)
    assert manifest["run_id"] == run_id
    assert manifest["tool"] == "di"
    assert manifest["store_schema_version"] == store_schema.STORE_SCHEMA_VERSION
    assert manifest["policy_id"] == store.policy_id(DEFAULT_THRESHOLDS)
    assert manifest["instruments"] == {spec.name: spec.version for spec in (*INSTRUMENTS, *SESSION_INSTRUMENTS)}
    datasets = manifest["datasets"]
    assert isinstance(datasets, dict)
    assert set(datasets["measurements"]) == {spec.name for spec in INSTRUMENTS}
    assert set(datasets["session_measurements"]) == {spec.name for spec in SESSION_INSTRUMENTS}


def test_session_rows_name_only_known_datasets() -> None:
    """Every dataset the row builder emits has a schema to be appended under."""
    rows = _rows(_rig(), run_id="r", created_at=_EARLIER)
    assert set(rows) <= set(store_schema.DATASET_SCHEMAS)
    for dataset, dataset_rows in rows.items():
        pa.Table.from_pylist(dataset_rows, schema=store_schema.DATASET_SCHEMAS[dataset])


def test_a_caller_can_assemble_a_run_from_the_rows_and_commit_it_itself(store_root: str) -> None:
    """What a Ray driver does: append rows from many sessions, then commit once."""
    run_id = store.new_run_id()
    for session in ("/data/a", "/data/b"):
        for dataset, rows in _rows(_rig(session), run_id=run_id, created_at=_EARLIER).items():
            store.append_rows(rows, store.join(store_root, dataset), store_schema.DATASET_SCHEMAS[dataset], None)
    assert store.read_streams(store_root) == []
    store.commit_run(
        store_root,
        run_id=run_id,
        created_at=_EARLIER,
        tool="data-integrity",
        session_path=None,
        thresholds=DEFAULT_THRESHOLDS,
        num_streams=4,
        storage_options=None,
    )
    assert len(store.read_streams(store_root)) == 4
    assert len(store.read_sessions(store_root)) == 2
    assert [run["tool"] for run in store.read_runs(store_root)] == ["data-integrity"]


def test_policy_id_is_a_function_of_the_thresholds() -> None:
    """Identical policies collide on purpose; a changed one opens a new verdict generation."""
    assert store.policy_id(Thresholds()) == store.policy_id(Thresholds())
    assert store.policy_id(Thresholds()) != store.policy_id(Thresholds(max_gaps=1))


def test_local_content_identity_comes_from_a_stat(tmp_path: pathlib.Path) -> None:
    """Local files have a size and mtime but no ETag."""
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"x" * 1234)
    content = store.content_identity(str(path))
    assert (content.size_bytes, content.etag) == (1234, None)
    assert content.last_modified is not None


def test_content_identity_of_a_missing_file_is_empty(tmp_path: pathlib.Path) -> None:
    """Provenance is best-effort; an unreadable source must not fail a store write."""
    assert store.content_identity(str(tmp_path / "gone.mp4")) == store.ContentIdentity()


def test_storage_stats_are_reused_rather_than_refetched(store_root: str) -> None:
    """The session CLI already issued the HEAD, so the store must not issue a second one."""
    source = "s3://bucket/session/front.mp4"
    stat = StorageStat(
        size_bytes=4096,
        etag="d41d8cd98f00b204e9800998ecf8427e",
        last_modified=datetime.datetime(2026, 3, 1, tzinfo=datetime.UTC),
    )
    result = make_result({"front": _ticks()}, session_path="s3://bucket/session", sources={"front": source})
    _write(store_root, result, storage_stats={source: stat})
    (row,) = store.read_streams(store_root)
    assert (row["content_etag"], row["content_size_bytes"], row["content_last_modified"]) == (
        stat.etag,
        stat.size_bytes,
        stat.last_modified,
    )


def test_a_lookup_that_learned_nothing_is_not_mistaken_for_a_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """``None`` means "look again", not "there is nothing to know"."""
    fetched: list[str] = []

    def _stat(source: str, **_kwargs: object) -> StorageStat:
        fetched.append(source)
        return StorageStat(size_bytes=7, etag="abc")

    monkeypatch.setattr(storage_io, "object_stat", _stat)
    source = "s3://bucket/session/front.mp4"
    assert store.content_identity(source, stat=None).etag == "abc"
    assert fetched == [source]


def test_staleness_is_flagged_when_the_bytes_change(store_root: str, tmp_path: pathlib.Path) -> None:
    """The one staleness signal neither the instrument version nor the schema can see."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"x" * 100)
    _write(store_root, make_result({"front": _ticks()}, session_path=str(tmp_path), sources={"front": str(source)}))
    (stream_row,) = store.read_streams(store_root)
    (rate_row,) = store.read_measurements(store_root, "rate")
    unchanged = store.content_identity(str(source))
    assert store.stale_reasons("rate", rate_row, stream_row=stream_row, content=unchanged) == []
    source.write_bytes(b"y" * 200)
    changed = store.content_identity(str(source))
    assert store.stale_reasons("rate", rate_row, stream_row=stream_row, content=changed) == [
        "content_size_bytes changed"
    ]


def test_staleness_is_flagged_when_the_instrument_moves_on(store_root: str) -> None:
    """A hand-bumped version is the signal only a human can give."""
    _write(store_root, _one())
    (row,) = store.read_measurements(store_root, "rate")
    assert store.stale_reasons("rate", row) == []
    assert store.stale_reasons("rate", {**row, "instrument_version": 0}) == ["instrument_version 0 != 1"]


def test_reading_a_store_that_was_never_written_yields_no_rows(tmp_path: pathlib.Path) -> None:
    """A dataset that does not exist is not an error for a reader."""
    empty = str(tmp_path / "never-written")
    assert store.read_measurements(empty, "rate") == []
    assert store.read_streams(empty) == []


def test_unknown_metric_is_rejected_before_any_io(store_root: str) -> None:
    """A typo should name the alternatives, not read an empty dataset and look fine."""
    with pytest.raises(KeyError, match="known per-stream metrics"):
        store.read_measurements(store_root, "no_such_metric")
    with pytest.raises(KeyError, match="known session-grain metrics"):
        store.read_session_measurements(store_root, "no_such_metric")


def test_a_metric_of_the_wrong_grain_is_rejected_by_the_reader(store_root: str) -> None:
    """A name from the other grain would otherwise read back as no rows."""
    _write(store_root, _rig())
    assert store.read_measurements(store_root, "rate")
    assert store.read_session_measurements(store_root, SPREAD)
    with pytest.raises(KeyError, match=f"unknown per-stream metric '{SPREAD}'"):
        store.read_measurements(store_root, SPREAD)
    with pytest.raises(KeyError, match=f"session-grain metrics: {OVERLAP}, {SPREAD}"):
        store.read_session_measurements(store_root, "rate")


def test_azure_store_is_rejected_explicitly() -> None:
    """Lance's Azure options are a different set of keys; guessing would fail opaquely later."""
    with pytest.raises(StorageCliError, match="az://"):
        store.read_streams("az://container/store")
