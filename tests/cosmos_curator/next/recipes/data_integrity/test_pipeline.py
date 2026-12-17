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

"""End-to-end tests for the data-integrity Ray Data recipe.

These run a real local Ray cluster over real (tiny) H.264 files and publish a real
Lance store: the per-session fan-out, nested sessions and the one-commit rule are the
code under test, so nothing about them is stubbed.
"""

import json
import pathlib
from collections.abc import Callable, Sequence
from typing import Any

import pytest
import yaml

from cosmos_curator.next.recipes.data_integrity import pipeline, store
from cosmos_curator.next.recipes.data_integrity.config import TOOL_NAME, DataIntegrityPipelineConfig
from cosmos_curator.next.recipes.data_integrity.pipeline_kind import PIPELINE_KIND
from cosmos_curator.sensors.data_integrity.instruments import NAME_ORDERING, SESSION_INSTRUMENTS
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import (
    CAMERA_INSTRUMENTS,
    CAMERA_METRICS,
    SESSION_METRICS,
)

#: Three sessions, ``b/nested`` inside ``b``, each holding a front and a rear camera.
NUM_SESSIONS = 3
NUM_SENSOR_INPUTS = 6
NUM_METRICS = len(CAMERA_INSTRUMENTS)
_CAMERAS = ("front", "rear")


def _checks(
    *,
    index_uri: str | None = None,
    timestamp_fields: Sequence[str] = ("eof_ns", "edited_pts_ns"),
) -> dict[str, Any]:
    """One camera per name, each matching ``**/<name>.mp4``, and a group over both.

    The recursive glob is what makes ``b`` reach into ``b/nested``, unless the run leaves
    the nested session's files to it.
    """
    container: dict[str, Any] = {"kind": "mp4", "timestamp_fields": list(timestamp_fields)}
    if index_uri is not None:
        container["index_uri"] = index_uri
    return {
        "sources": {f"{name}_files": {"glob": [f"**/{name}.mp4"]} for name in _CAMERAS},
        "sensors": {
            name: {"type": "camera", "source": f"{name}_files", "clock": "vehicle", "container": container}
            for name in _CAMERAS
        },
        "metrics": {
            **{f"{name}_timing": {"sensor": name, "metrics": CAMERA_METRICS} for name in _CAMERAS},
            "rig": {"sensors": list(_CAMERAS), "metrics": SESSION_METRICS},
        },
    }


def _nothing_readable(store_root: pathlib.Path) -> bool:
    """Report whether a store holds nothing a reader will believe, uncommitted rows aside."""
    return not (
        store.read_streams(str(store_root)) or store.read_sessions(str(store_root)) or store.read_runs(str(store_root))
    )


@pytest.fixture
def dataset(tmp_path: pathlib.Path, h264_video: Callable[..., bytes]) -> pathlib.Path:
    """Three sessions, ``b/nested`` inside ``b``, each with a front and a rear camera."""
    clips = tmp_path / "clips"
    for session in ("a", "b", "b/nested"):
        (clips / session).mkdir(parents=True)
        for name in _CAMERAS:
            (clips / session / f"{name}.mp4").write_bytes(h264_video())
    return clips


def _config_data(dataset: pathlib.Path, store_root: pathlib.Path, **execution: Any) -> dict[str, Any]:  # noqa: ANN401
    """Use the shipped example with local session and store paths."""
    return {
        **PIPELINE_KIND.template_config(),
        **_checks(),
        "input": {"sessions": [str(dataset / "a"), str(dataset / "b"), str(dataset / "b" / "nested")]},
        "output": {"store_root": str(store_root)},
        "execution": {"append_batch_size": 2, **execution},
    }


def _one_session(session: pathlib.Path, store_root: pathlib.Path, **extra: Any) -> dict[str, Any]:  # noqa: ANN401
    return {
        "schema_version": 2,
        "kind": "data-integrity",
        **_checks(),
        "input": {"sessions": [str(session)]},
        "output": {"store_root": str(store_root)},
        **extra,
    }


@pytest.fixture
def summary(dataset: pathlib.Path, tmp_path: pathlib.Path) -> dict[str, object]:
    """Run the pipeline once, since every store assertion reads the same run."""
    return pipeline.run_config(DataIntegrityPipelineConfig.resolve_data(_config_data(dataset, tmp_path / "di-store")))


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_the_run_summarizes_what_it_covered(summary: dict[str, object]) -> None:
    """Three sessions, six sensor inputs, nothing unlisted or incomplete."""
    assert summary["sessions"] == NUM_SESSIONS
    assert summary["sensor_inputs"] == NUM_SENSOR_INPUTS
    assert (summary["unlisted_sessions"], summary["incomplete_sessions"]) == (0, 0)
    assert summary["failed_session_metrics"] == 0
    assert isinstance(summary["failed_metrics"], int)


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_the_whole_invocation_commits_exactly_once(summary: dict[str, object], tmp_path: pathlib.Path) -> None:
    """Many sessions, one run id, one commit -- the rule this recipe inherits."""
    runs = store.read_runs(str(tmp_path / "di-store"))

    assert [row["run_id"] for row in runs] == [summary["run_id"]]
    assert runs[0]["tool"] == TOOL_NAME
    assert runs[0]["session_path"] is None
    assert runs[0]["num_streams"] == NUM_SENSOR_INPUTS


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_every_sensor_input_is_stored_once_under_this_run(summary: dict[str, object], tmp_path: pathlib.Path) -> None:
    """Reading without ``include_incomplete`` proves the rows are believed, not just present."""
    streams = store.read_streams(str(tmp_path / "di-store"))

    assert len(streams) == NUM_SENSOR_INPUTS
    assert {row["run_id"] for row in streams} == {summary["run_id"]}


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_nested_session_is_measured_on_its_own_files_and_its_parent_on_the_rest(
    summary: dict[str, object],
    dataset: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """``b``'s recursive globs would reach ``b/nested``; the run leaves those files to the nested session."""
    del summary
    by_source = {row["source"]: row["session_path"] for row in store.read_streams(str(tmp_path / "di-store"))}

    for session in ("a", "b", "b/nested"):
        for name in _CAMERAS:
            assert by_source[str(dataset / session / f"{name}.mp4")] == str(dataset / session)


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_every_measured_sensor_contributes_a_row_per_metric(summary: dict[str, object], tmp_path: pathlib.Path) -> None:
    """Five metrics, six sensor inputs, and one verdict for each pair."""
    del summary
    root = str(tmp_path / "di-store")

    for spec in CAMERA_INSTRUMENTS:
        assert len(store.read_measurements(root, spec.name)) == NUM_SENSOR_INPUTS, spec.name
    assert len(store.read_evaluations(root)) == NUM_SENSOR_INPUTS * NUM_METRICS


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_every_measured_session_is_stored_once(
    summary: dict[str, object], dataset: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A session's own row is what makes it countable without joining to its sensors."""
    sessions = {row["session_path"]: row for row in store.read_sessions(str(tmp_path / "di-store"))}

    assert set(sessions) == {str(dataset / "a"), str(dataset / "b"), str(dataset / "b" / "nested")}
    assert {row["run_id"] for row in sessions.values()} == {summary["run_id"]}
    assert {(row["num_expected_sensor_inputs"], row["num_measured_sensor_inputs"]) for row in sessions.values()} == {
        (2, 2)
    }
    assert all(row["error"] is None for row in sessions.values())


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_every_session_contributes_a_row_per_group_metric(summary: dict[str, object], tmp_path: pathlib.Path) -> None:
    """The pipeline measures each group as well as its sensors, and stores both."""
    del summary
    root = str(tmp_path / "di-store")

    for spec in SESSION_INSTRUMENTS:
        rows = store.read_session_measurements(root, spec.name)
        assert len(rows) == NUM_SESSIONS, spec.name
        assert {row["group_name"] for row in rows} == {"rig"}
    assert len(store.read_session_evaluations(root)) == NUM_SESSIONS * len(SESSION_INSTRUMENTS)


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_failing_session_metric_reaches_the_store(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
    sensor_timeline: Callable[..., pathlib.Path],
) -> None:
    """A group verdict that fails while every sensor passes is stored, rolled up and counted."""
    ragged = tmp_path / "clips" / "ragged"
    ragged.mkdir(parents=True)
    for name, frames in (("front.mp4", 30), ("rear.mp4", 60)):
        (ragged / name).write_bytes(h264_video(frames=frames))
        manifest = sensor_timeline(ragged / name, frames=frames)
    store_root = tmp_path / "di-store"
    data = _one_session(ragged, store_root, checks={"thresholds": {"max_non_overlap_percent": 0.0}})
    data.update(_checks(index_uri=str(manifest), timestamp_fields=("eof_ns",)))

    summary = pipeline.run_config(DataIntegrityPipelineConfig.resolve_data(data))

    assert {row["check_status"] for row in store.read_evaluations(str(store_root))} <= {"PASS", "SKIPPED"}
    verdicts = {row["metric_name"]: row for row in store.read_session_evaluations(str(store_root))}
    assert verdicts["multi_sensor_overlap"]["check_status"] == "FAIL"
    assert store.session_rollup(str(store_root))["status"] == "FAIL"
    assert summary["failed_session_metrics"] == 1
    assert summary["failed_metrics"] == 0


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_the_manifest_describes_the_run_rather_than_a_session(
    summary: dict[str, object], tmp_path: pathlib.Path
) -> None:
    """``session_path`` is null because this run covers many sessions."""
    manifest = store.read_manifest(str(tmp_path / "di-store"))

    assert manifest["run_id"] == summary["run_id"]
    assert manifest["tool"] == TOOL_NAME
    assert manifest["session_path"] is None
    assert manifest["num_streams"] == NUM_SENSOR_INPUTS


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_complete_run_exits_zero(dataset: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """The runtime's contract: findings are results, not failures."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(_config_data(dataset, tmp_path / "di-store")))

    assert pipeline.main([str(config_path)]) == 0


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_config_override_reaches_the_run(dataset: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """``--set`` is resolved like any other input before the cluster starts."""
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(_config_data(dataset, tmp_path / "di-store")))

    overrides = [f"metrics.{name}_timing.metrics=[timestamp_ordering]" for name in _CAMERAS]
    assert pipeline.main([str(config_path), *(arg for o in overrides for arg in ("--set", o))]) == 0
    assert {row["metric_name"] for row in store.read_evaluations(str(tmp_path / "di-store"))} == {NAME_ORDERING}


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_the_run_widens_rays_no_progress_window_to_the_configured_one(
    dataset: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Left at Ray's own 30 minutes, a slow session fails the run after everything else was measured."""
    captured: dict[str, object] = {}
    monkeypatch.setattr(pipeline, "configure_ray_data_stability", lambda **kwargs: captured.update(kwargs))

    pipeline.run_config(DataIntegrityPipelineConfig.resolve_data(_config_data(dataset, tmp_path / "di-store")))

    assert captured["no_progress_timeout_s"] == 2 * 60 * 60


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_an_operator_can_widen_the_no_progress_window_further(
    dataset: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default fits the sessions seen so far, not every session anyone will point this at."""
    captured: dict[str, object] = {}
    monkeypatch.setattr(pipeline, "configure_ray_data_stability", lambda **kwargs: captured.update(kwargs))

    pipeline.run_config(
        DataIntegrityPipelineConfig.resolve_data(_config_data(dataset, tmp_path / "di-store", no_progress_timeout_s=-1))
    )

    assert captured["no_progress_timeout_s"] == -1


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_stale_session_path_costs_the_run_its_exit_status_but_not_its_rows(
    dataset: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The measurements survive the failure, which is the whole point of failing after the commit."""
    store_root = tmp_path / "di-store"
    config = _config_data(dataset, store_root)
    stale = str(dataset / "gone")
    config["input"]["sessions"].append(stale)

    with pytest.raises(pipeline.IncompleteRunError, match="could not be listed") as raised:
        pipeline.run_config(DataIntegrityPipelineConfig.resolve_data(config))

    assert stale in str(raised.value)
    assert len(store.read_runs(str(store_root))) == 1, "the run committed, so its rows are readable"
    assert len(store.read_streams(str(store_root))) == NUM_SENSOR_INPUTS
    sessions = {row["session_path"]: row for row in store.read_sessions(str(store_root))}
    assert sessions[stale]["error"]
    assert sessions[stale]["num_measured_sensor_inputs"] == 0
    assert stale not in {row["session_path"] for row in store.read_session_evaluations(str(store_root))}
    assert store.session_rollup(str(store_root))["status"] == "INCOMPLETE"


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
@pytest.mark.parametrize("broken", ["corrupt", "unreadable"])
def test_a_session_with_a_file_it_cannot_read_costs_the_exit_status_and_records_why(
    dataset: pathlib.Path,
    tmp_path: pathlib.Path,
    unreachable_video: Callable[[pathlib.Path], pathlib.Path],
    broken: str,
) -> None:
    """Any read error leaves its session INCOMPLETE with no sensor rows; the other sessions still commit."""
    rear = dataset / "a" / "rear.mp4"
    if broken == "corrupt":
        rear.write_bytes(b"not a video")
    else:
        rear.unlink()
        unreachable_video(rear)
    store_root = tmp_path / "di-store"

    with pytest.raises(pipeline.IncompleteRunError, match="not measured through") as raised:
        pipeline.run_config(DataIntegrityPipelineConfig.resolve_data(_config_data(dataset, store_root)))

    assert str(dataset / "a") in str(raised.value)
    runs = store.read_runs(str(store_root))
    assert len(runs) == 1, "the run committed, so what it did measure is readable"
    assert runs[0]["num_streams"] == NUM_SENSOR_INPUTS - 2
    assert str(dataset / "a") not in {row["session_path"] for row in store.read_streams(str(store_root))}
    session_a = next(row for row in store.read_sessions(str(store_root)) if row["session_path"] == str(dataset / "a"))
    assert session_a["error"]
    assert session_a["num_measured_sensor_inputs"] == 0
    statuses = {row["session_path"]: row["status"] for row in store.session_rollup(str(store_root))["sessions"]}
    assert statuses[str(dataset / "a")] == "INCOMPLETE"
    assert statuses[str(dataset / "b")] == "PASS"


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_run_that_could_list_nothing_at_all_commits_nothing(tmp_path: pathlib.Path) -> None:
    """With no measurement to preserve there is nothing to commit, so this fails before the commit."""
    store_root = tmp_path / "di-store"
    data = _one_session(tmp_path / "absent-one", store_root)
    data["input"]["sessions"].append(str(tmp_path / "absent-two"))

    with pytest.raises(ValueError, match="could not be listed"):
        pipeline.run_config(DataIntegrityPipelineConfig.resolve_data(data))

    # Each session appended a row saying so, but the run never committed, so none is readable.
    assert _nothing_readable(store_root)
    assert len(store.read_sessions(str(store_root), include_incomplete=True)) == 2


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_run_that_measured_nothing_names_every_reason_it_did_not(tmp_path: pathlib.Path) -> None:
    """One unlistable session and one empty one call for different fixes, so both are named."""
    empty = tmp_path / "clips" / "empty"
    empty.mkdir(parents=True)
    store_root = tmp_path / "di-store"
    data = _one_session(empty, store_root)
    data["input"]["sessions"].append(str(tmp_path / "clips" / "absent"))

    with pytest.raises(ValueError, match="nothing measured across 2 session") as raised:
        pipeline.run_config(DataIntegrityPipelineConfig.resolve_data(data))

    message = str(raised.value)
    assert "1 session(s) could not be listed" in message
    assert "1 session(s) were incomplete" in message
    assert _nothing_readable(store_root)


def test_a_configured_mp4_index_that_holds_nothing_fails_before_anything_is_listed(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver opens the manifest before it lists any session and before Ray starts."""
    store_root = tmp_path / "di-store"
    manifest = tmp_path / "mp4-index" / "manifest.lance"
    config_data = _config_data(tmp_path / "clips", store_root)
    config_data.update(_checks(index_uri=str(manifest)))
    monkeypatch.setattr(
        pipeline, "expand_sessions", lambda *_args, **_kwargs: pytest.fail("listed sessions before checking the index")
    )
    monkeypatch.setattr(
        pipeline, "ensure_ray_initialized", lambda: pytest.fail("started Ray for a run that cannot be honoured")
    )

    with pytest.raises(ValueError, match="holds no mp4-index manifest") as raised:
        pipeline.run_config(DataIntegrityPipelineConfig.resolve_data(config_data))

    assert str(manifest) in str(raised.value)
    assert _nothing_readable(store_root)


_UNLISTED_CLAUSE = "session(s) could not be listed"
_INCOMPLETE_CLAUSE = "session(s) were incomplete"


@pytest.mark.parametrize(
    ("unlisted", "incomplete", "expected"),
    [
        (3, 0, {_UNLISTED_CLAUSE}),
        (0, 3, {_INCOMPLETE_CLAUSE}),
        (1, 2, {_UNLISTED_CLAUSE, _INCOMPLETE_CLAUSE}),
    ],
)
def test_every_way_to_measure_nothing_reads_as_itself(unlisted: int, incomplete: int, expected: set[str]) -> None:
    """Every combination of causes, at the message rather than through a run."""
    message = pipeline._nothing_measured(3, unlisted=unlisted, incomplete=incomplete)

    for clause in (_UNLISTED_CLAUSE, _INCOMPLETE_CLAUSE):
        assert (clause in message) is (clause in expected), message


def test_an_incomplete_run_names_its_sessions_and_caps_the_list() -> None:
    """Enough paths to act on, then a count, so the message stays readable for a long input."""
    incomplete = [f"/data/s{i}" for i in range(8)]

    message = pipeline._incomplete_run("r1", "/store", sensor_inputs=4, unlisted=["/data/gone"], incomplete=incomplete)

    assert "committed 4 sensor input(s) to /store" in message
    assert "1 session(s) could not be listed: /data/gone" in message
    assert "8 session(s) were not measured through: /data/s0" in message
    assert "(+3 more)" in message


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_an_empty_session_costs_the_exit_status_but_not_the_other_rows(
    dataset: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """A prefix that no longer holds videos lists clean and empty, which is a session not measured."""
    (dataset / "c").mkdir()
    store_root = tmp_path / "di-store"
    config = _config_data(dataset, store_root)
    config["input"]["sessions"].append(str(dataset / "c"))

    with pytest.raises(pipeline.IncompleteRunError, match="not measured through"):
        pipeline.run_config(DataIntegrityPipelineConfig.resolve_data(config))

    assert len(store.read_streams(str(store_root))) == NUM_SENSOR_INPUTS
    session_c = next(row for row in store.read_sessions(str(store_root)) if row["session_path"] == str(dataset / "c"))
    assert session_c["error"] == "the session holds no files"


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_sessions_holding_nothing_fail_without_committing(tmp_path: pathlib.Path) -> None:
    """A run that measured nothing is a config mistake, not a passing run."""
    empty = tmp_path / "clips" / "empty"
    empty.mkdir(parents=True)
    store_root = tmp_path / "di-store"

    with pytest.raises(ValueError, match="were incomplete"):
        pipeline.run_config(DataIntegrityPipelineConfig.resolve_data(_one_session(empty, store_root)))

    assert _nothing_readable(store_root)


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_an_unwritable_store_root_fails_the_run(dataset: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """An operational failure propagates, so the runtime can exit nonzero on it."""
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("in the way")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(_config_data(dataset, blocker / "di-store")))

    with pytest.raises(OSError, match="not-a-directory"):
        pipeline.main([str(config_path)])
