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

"""Unit tests for the ``output.store_root`` wiring on the ``di`` tool.

The tool is stubbed at its I/O seam only -- ``run_session`` -- so the rows under test
are produced by the real engine and the real store, with nothing faked but the source
data.
"""

import pathlib
from collections.abc import Callable

import pytest
import yaml

from cosmos_curator.next.recipes.data_integrity import session_cli, store
from cosmos_curator.next.recipes.data_integrity.cli_support import (
    ERROR_EXIT_CODE,
    FAIL_EXIT_CODE,
    PASS_EXIT_CODE,
)
from cosmos_curator.next.recipes.data_integrity.session_runner import SessionResult
from cosmos_curator.sensors.data_integrity.instruments import DEFAULT_THRESHOLDS, Thresholds
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import (
    CAMERA_INSTRUMENTS,
    CAMERA_METRICS,
    SENSOR_NAME,
    SESSION_METRICS,
    declared_checks,
    incomplete_result,
    make_result,
)

SESSION = "/data/session"
FRONT = f"{SESSION}/front.mp4"
_PERIOD_NS = 10_000_000
_SKEW_NS = 1_000_000

#: Two cameras compared in one group, for the tests about group verdicts.
_RIG = {
    "sources": {"front": {"glob": ["front.mp4"]}, "rear": {"glob": ["rear.mp4"]}},
    "sensors": {
        name: {
            "type": "camera",
            "source": name,
            "clock": "vehicle",
            "container": {"kind": "mp4", "timestamp_fields": ["eof_ns", "edited_pts_ns"]},
        }
        for name in ("front", "rear")
    },
    "metrics": {
        "front_timing": {"sensor": "front", "metrics": CAMERA_METRICS},
        "rear_timing": {"sensor": "rear", "metrics": CAMERA_METRICS},
        "rig": {"sensors": ["front", "rear"], "metrics": SESSION_METRICS},
    },
}


def _ticks(n: int = 10, *, start: int = 0, period: int = _PERIOD_NS) -> list[int]:
    return [start + i * period for i in range(n)]


def _camera(**kwargs: object) -> SessionResult:
    """Build a session of the config's one camera."""
    return make_result({SENSOR_NAME: _ticks()}, session_path=SESSION, sources={SENSOR_NAME: FRONT}, **kwargs)  # type: ignore[arg-type]


@pytest.fixture
def argv(tmp_path: pathlib.Path) -> Callable[..., list[str]]:
    """Write a config naming ``store_root`` and return the argv pointing the tool at it."""

    def _write(store_root: str | None = None, **blocks: object) -> list[str]:
        data: dict[str, object] = {
            "schema_version": 2,
            "kind": "data-integrity",
            "input": {"sessions": [SESSION]},
            "output": {"store_root": store_root},
            **declared_checks(),
            **blocks,
        }
        path = tmp_path / "di.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return [str(path), "--no-progress"]

    return _write


@pytest.fixture
def stub_session(monkeypatch: pytest.MonkeyPatch) -> Callable[..., SessionResult]:
    """Make the tool return a prepared result instead of discovering real files."""

    def _install(result: SessionResult | None = None) -> SessionResult:
        prepared = _camera() if result is None else result
        monkeypatch.setattr(session_cli, "run_session", lambda *_args, **_kwargs: prepared)
        return prepared

    return _install


def test_a_null_store_root_writes_nothing(
    stub_session: Callable[..., SessionResult], monkeypatch: pytest.MonkeyPatch, argv: Callable[..., list[str]]
) -> None:
    """Persisting is opt-in, and the store pulls in lance, so a plain check must not reach it."""
    stub_session()

    def _explode(*_args: object, **_kwargs: object) -> str:
        pytest.fail("the store was written by a run that never asked for one")

    monkeypatch.setattr(session_cli, "persist_run", _explode)
    assert session_cli.main(argv()) == PASS_EXIT_CODE


def test_a_run_persists_the_session_and_its_sensors(
    stub_session: Callable[..., SessionResult], store_root: str, argv: Callable[..., list[str]]
) -> None:
    """One run writes a full set of rows, keyed to the session it measured."""
    stub_session()
    assert session_cli.main(argv(store_root)) == PASS_EXIT_CODE

    (row,) = store.read_streams(store_root)
    assert (row["source"], row["session_path"], row["relative_key"]) == (FRONT, SESSION, "front.mp4")
    assert row["sensor_name"] == SENSOR_NAME
    assert len(store.read_evaluations(store_root)) == len(CAMERA_INSTRUMENTS)
    assert store.read_manifest(store_root)["tool"] == "di"


def test_a_run_persists_the_session_itself(
    stub_session: Callable[..., SessionResult], store_root: str, argv: Callable[..., list[str]]
) -> None:
    """The session's own row, which is what a reader rolls a verdict up from."""
    stub_session()
    assert session_cli.main(argv(store_root)) == PASS_EXIT_CODE

    (row,) = store.read_sessions(store_root)
    assert row["session_path"] == SESSION
    assert (row["num_expected_sensor_inputs"], row["num_measured_sensor_inputs"]) == (1, 1)
    assert row["error"] is None


def test_a_run_stores_the_policy_it_applied(
    stub_session: Callable[..., SessionResult], store_root: str, argv: Callable[..., list[str]]
) -> None:
    """The stored policy has to be the run's, not the registry default."""
    stub_session()
    session_cli.main(argv(store_root, checks={"thresholds": {"max_gaps": 7}}))
    assert store.read_manifest(store_root)["policy_id"] == store.policy_id(Thresholds(max_gaps=7))


def test_a_run_stores_the_defaults_when_the_config_states_no_policy(
    stub_session: Callable[..., SessionResult], store_root: str, argv: Callable[..., list[str]]
) -> None:
    """An omitted thresholds block stores the documented defaults, not an empty policy."""
    stub_session()
    session_cli.main(argv(store_root))
    assert store.read_manifest(store_root)["policy_id"] == store.policy_id(DEFAULT_THRESHOLDS)


def test_an_incomplete_session_is_persisted_with_its_reason(
    stub_session: Callable[..., SessionResult], store_root: str, argv: Callable[..., list[str]]
) -> None:
    """A session not measured through is the case worth keeping: its row records why."""
    stub_session(incomplete_result(SESSION, unresolved={SENSOR_NAME: "missing"}, error="sensor 'camera': missing"))
    assert session_cli.main(argv(store_root)) == ERROR_EXIT_CODE

    (row,) = store.read_sessions(store_root)
    assert row["error"] == "sensor 'camera': missing"
    assert (row["unresolved_sensor_names"], row["unresolved_reasons"]) == ([SENSOR_NAME], ["missing"])
    assert row["num_measured_sensor_inputs"] == 0
    assert store.read_streams(store_root) == []
    assert store.session_rollup(store_root)["status"] == "INCOMPLETE"


def test_two_runs_share_one_store(
    stub_session: Callable[..., SessionResult], store_root: str, argv: Callable[..., list[str]]
) -> None:
    """The second run appends to the first rather than replacing it."""
    stub_session(_camera())
    session_cli.main(argv(store_root))
    rear = f"{SESSION}/rear.mp4"
    stub_session(make_result({SENSOR_NAME: _ticks()}, session_path=SESSION, sources={SENSOR_NAME: rear}))
    session_cli.main(argv(store_root))

    assert sorted(str(row["source"]) for row in store.read_streams(store_root)) == [FRONT, rear]
    assert len(store.read_runs(store_root)) == 2


def test_exit_code_still_reflects_the_verdict_when_persisting(
    stub_session: Callable[..., SessionResult], store_root: str, argv: Callable[..., list[str]]
) -> None:
    """Persisting changes what is kept, not what is reported."""
    strict = Thresholds(max_rate_deviation_percent=0.5)
    drifting = make_result(
        {SENSOR_NAME: _ticks(period=int(_PERIOD_NS * 1.03))},
        session_path=SESSION,
        sources={SENSOR_NAME: FRONT},
        thresholds=strict,
    )
    stub_session(drifting)
    assert session_cli.main(argv(store_root, checks={"thresholds": {"max_rate_deviation_percent": 0.5}})) == (
        FAIL_EXIT_CODE
    )
    rate = next(row for row in store.read_evaluations(store_root) if row["metric_name"] == "rate")
    assert rate["check_status"] == "FAIL"


def test_what_the_tool_exited_on_is_what_reads_back(
    stub_session: Callable[..., SessionResult],
    capsys: pytest.CaptureFixture[str],
    store_root: str,
    argv: Callable[..., list[str]],
) -> None:
    """Every sensor passes and the group does not, so the stored rollup has to fail too."""
    no_skew = Thresholds(max_sensor_spread_ns=0)
    result = make_result(
        {"front": _ticks(), "rear": _ticks(start=_SKEW_NS)},
        session_path=SESSION,
        groups={"rig": ["front", "rear"]},
        thresholds=no_skew,
    )
    stub_session(result)
    config = argv(store_root, checks={"thresholds": {"max_sensor_spread_ns": 0}}, **_RIG)
    assert session_cli.main(config) == FAIL_EXIT_CODE
    assert "Session overall: FAIL" in capsys.readouterr().out

    assert {row["check_status"] for row in store.read_evaluations(store_root)} == {"PASS"}
    verdict = next(
        row for row in store.read_session_evaluations(store_root) if row["metric_name"] == "multi_sensor_spread"
    )
    assert (verdict["group_name"], verdict["check_status"]) == ("rig", "FAIL")
    assert store.session_rollup(store_root)["status"] == "FAIL"


def test_the_report_survives_a_store_that_could_not_be_written(
    stub_session: Callable[..., SessionResult],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    store_root: str,
    argv: Callable[..., list[str]],
) -> None:
    """The verdict survives a store failure; the exit code does not."""

    def _boom(*_args: object, **_kwargs: object) -> str:
        msg = "bucket denied"
        raise OSError(msg)

    monkeypatch.setattr(session_cli, "persist_run", _boom)
    stub_session()

    assert session_cli.main(argv(store_root)) == ERROR_EXIT_CODE
    captured = capsys.readouterr()
    assert "Session overall: PASS" in captured.out
    assert "could not write the store" in captured.err


def test_a_store_root_the_config_rejects_costs_no_reads(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: Callable[..., list[str]]
) -> None:
    """A store root rejected while the config resolves costs no session read."""
    monkeypatch.setattr(session_cli, "run_session", lambda *_a, **_k: pytest.fail("read a source anyway"))

    assert session_cli.main(argv("az://container/store")) == ERROR_EXIT_CODE
    assert "does not support az:// yet" in capsys.readouterr().err
