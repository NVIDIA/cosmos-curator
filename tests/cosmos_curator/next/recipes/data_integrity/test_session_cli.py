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

"""Unit tests for the ``di`` tool: config resolution, main, exit codes and progress.

The tool takes a config and four output flags, so the surface under test is a resolution
matrix rather than a flag matrix: the cases below pin that each config block reaches the
runner it governs, and that a setting the config cannot express is rejected rather than
ignored.
Policy *values* are the config model's own tests (``test_config.py``); what is tested
here is that this entry point reads them.
"""

import io
import json
import pathlib
import signal
import sys
import threading
from collections.abc import Callable

import attrs
import pytest
import yaml

from cosmos_curator.core.utils.storage.storage_client import StorageStat
from cosmos_curator.core.utils.storage_cli import StorageCliError
from cosmos_curator.next.recipes.data_integrity import cli_support, session_cli
from cosmos_curator.next.recipes.data_integrity.cli_support import (
    ERROR_EXIT_CODE,
    FAIL_EXIT_CODE,
    INTERRUPTED_EXIT_CODE,
    PASS_EXIT_CODE,
    interrupt_guard,
)
from cosmos_curator.next.recipes.data_integrity.config import DataIntegrityExecutionConfig, ResolvedDataIntegrityConfig
from cosmos_curator.next.recipes.data_integrity.session_runner import SessionResult
from cosmos_curator.sensors.data_integrity.instruments import DEFAULT_THRESHOLDS, Thresholds
from cosmos_curator.sensors.data_integrity.results import OverallStatus
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import (
    CAMERA_METRICS,
    declared_checks,
    incomplete_result,
    make_result,
)

SESSION = "/data/session"
_PERIOD_NS = 10_000_000  # 100 Hz, the synthetic sensors' declared rate


@pytest.fixture
def config(tmp_path: pathlib.Path) -> Callable[..., list[str]]:
    """Write a config and return the argv that points the tool at it.

    Returns argv rather than a path because every test here goes through ``main``: the
    config file *is* this tool's input, so building one is part of building a call.
    """

    def _write(session: str = SESSION, **blocks: object) -> list[str]:
        data: dict[str, object] = {
            "schema_version": 2,
            "kind": "data-integrity",
            "input": {"sessions": [session]},
            **declared_checks(),
            **blocks,
        }
        path = tmp_path / "di.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return [str(path)]

    return _write


def _boom_stat(_source: str) -> StorageStat:
    msg = "HEAD denied"
    raise StorageCliError(msg)


def _timeline(n: int = 10, *, start: int = 0, period: int = _PERIOD_NS) -> list[int]:
    return [start + i * period for i in range(n)]


def _passing(*names: str) -> SessionResult:
    """Build a session whose every sensor passes; one ``a`` sensor by default."""
    return make_result({name: _timeline() for name in names or ("a",)})


def _failing() -> SessionResult:
    """One sensor running at half its declared rate, so its rate check fails."""
    return make_result({"a": _timeline(period=2 * _PERIOD_NS)})


def _stub_session(
    monkeypatch: pytest.MonkeyPatch,
    report: SessionResult | None = None,
    *,
    capture: dict[str, object] | None = None,
) -> None:
    """Replace the runner, optionally recording the arguments it was handed."""
    result = _passing() if report is None else report

    def _run(session_path: str, config: object, **kwargs: object) -> SessionResult:
        if capture is not None:
            capture["session_path"] = session_path
            capture["config"] = config
            capture.update(kwargs)
        return result

    monkeypatch.setattr(session_cli, "run_session", _run)


def test_exit_code_pass(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """An all-PASS session exits 0 and prints the human report."""
    _stub_session(monkeypatch)
    assert session_cli.main(config()) == PASS_EXIT_CODE
    assert "Session overall: PASS" in capsys.readouterr().out


def test_exit_code_fail(monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]) -> None:
    """A session with a failing sensor exits 1."""
    _stub_session(monkeypatch, _failing())
    assert session_cli.main(config()) == FAIL_EXIT_CODE


def test_a_failing_session_metric_exits_one_on_its_own(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Callable[..., list[str]],
) -> None:
    """No sensor is at fault, so nothing but the group verdict can carry this to the exit code."""
    late = make_result(
        {"a": _timeline(1_000), "b": _timeline(600, start=400 * _PERIOD_NS)},
        groups={"rig": ["a", "b"]},
    )
    assert late.judgment is not None
    assert all(v.status.value != "FAIL" for by_metric in late.judgment.sensors.values() for v in by_metric.values())
    _stub_session(monkeypatch, late)

    assert session_cli.main(config()) == FAIL_EXIT_CODE
    out = capsys.readouterr().out
    assert "multi_sensor_overlap" in out, "an operator handed exit 1 has to be able to see what failed"


def test_an_incomplete_session_exits_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """A session not measured through exits 2, so a caller can re-queue it rather than read it as a FAIL."""
    _stub_session(monkeypatch, incomplete_result("s", unresolved={"camera": "missing"}))
    assert session_cli.main(config()) == ERROR_EXIT_CODE
    out = capsys.readouterr().out
    assert "camera: missing" in out
    assert "Session overall: INCOMPLETE" in out


def test_exit_code_error_on_empty_session(monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]) -> None:
    """A session holding no files exits 2 (INCOMPLETE)."""
    _stub_session(monkeypatch, incomplete_result("s", empty=True, error="the session holds no files"))
    assert session_cli.main(config()) == ERROR_EXIT_CODE


def test_the_config_blocks_reach_the_runner(monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]) -> None:
    """Every setting the runner takes comes from the config, and lands where it belongs.

    One config feeds both executors, so a block that stopped being forwarded here would
    make the same file mean two different runs. That is the drift this test rules out.
    """
    seen: dict[str, object] = {}
    _stub_session(monkeypatch, capture=seen)

    argv = config(
        session="s3://bucket/clips/uuid/",
        input={"sessions": ["s3://bucket/clips/uuid/"]},
        checks={"batch_size": 128},
        execution={
            "s3_profile_name": "prof",
            "endpoint_url": "https://endpoint.io",
            "stream_concurrency": 4,
            "session_attempts": 5,
        },
    )
    assert session_cli.main(argv) == PASS_EXIT_CODE

    # Normalized, because one session measured here and by a pipeline run has to carry
    # one session_id in the store; the trailing slash is what normalization drops.
    assert seen["session_path"] == "s3://bucket/clips/uuid"
    resolved = seen["config"]
    assert isinstance(resolved, ResolvedDataIntegrityConfig)
    assert resolved.checks.batch_size == 128
    assert resolved.execution.s3_profile_name == "prof"
    assert resolved.execution.stream_concurrency == 4
    assert resolved.execution.session_attempts == 5
    assert seen["endpoint_url"] == "https://endpoint.io"


def test_configured_retries_are_honoured_without_being_asked_for(
    monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]
) -> None:
    """A default config retries here exactly as it does under the pipeline.

    Worth its own test rather than only the explicit value above: the runner's own
    default is 1, so forgetting to forward the field leaves a config that reads as
    three attempts behaving as one, and nothing in the output says so.
    """
    seen: dict[str, object] = {}
    _stub_session(monkeypatch, capture=seen)

    assert session_cli.main(config()) == PASS_EXIT_CODE
    assert seen["config"].execution.session_attempts == DataIntegrityExecutionConfig().session_attempts  # type: ignore[attr-defined]


def test_thresholds_come_from_the_config_including_the_session_limits(
    monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]
) -> None:
    """One policy object, built from one block, covering both grains.

    The session-grain limits are the half worth pinning: they are easy to leave out of
    one grain's policy object, and a ``getattr`` fallback would then answer with the
    default rather than report that nothing supplied them.
    """
    seen: dict[str, object] = {}
    _stub_session(monkeypatch, capture=seen)

    assert session_cli.main(config()) == PASS_EXIT_CODE
    assert seen["config"].checks.thresholds.to_thresholds() == DEFAULT_THRESHOLDS  # type: ignore[attr-defined]

    argv = config(
        checks={
            "thresholds": {
                "max_gaps": 4,
                "allow_frame_reordering": True,
                "max_sensor_spread_ns": 250_000_000,
                "max_non_overlap_percent": 2.5,
            }
        }
    )
    assert session_cli.main(argv) == PASS_EXIT_CODE
    assert seen["config"].checks.thresholds.to_thresholds() == Thresholds(  # type: ignore[attr-defined]
        max_gaps=4,
        allow_frame_reordering=True,
        max_sensor_spread_ns=250_000_000,
        max_non_overlap_percent=2.5,
    )


def test_a_set_override_reaches_the_runner(monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]) -> None:
    """``--set`` is the whole of the per-invocation surface, so it has to actually apply."""
    seen: dict[str, object] = {}
    _stub_session(monkeypatch, capture=seen)

    argv = [*config(), "--set", "sensors.camera.expected_hz=30", "--set", "execution.stream_concurrency=8"]
    assert session_cli.main(argv) == PASS_EXIT_CODE
    resolved = seen["config"]
    assert isinstance(resolved, ResolvedDataIntegrityConfig)
    assert resolved.sensors["camera"].expected_hz == 30.0
    assert resolved.execution.stream_concurrency == 8


def test_an_invalid_config_value_is_a_clean_error_before_anything_is_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """A rejected setting exits 2 with the model's own message, not a traceback.

    Validation happens before the interrupt guard and before any source is opened, so a
    typo costs nothing; that is what the flag-level ``type=`` validators used to buy and
    what the config model has to keep buying now they are gone.
    """
    monkeypatch.setattr(session_cli, "run_session", lambda *_a, **_k: pytest.fail("measured anyway"))

    argv = [*config(), "--set", "checks.thresholds.max_gaps=-1"]
    assert session_cli.main(argv) == ERROR_EXIT_CODE
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "max_gaps" in captured.err


def test_a_missing_config_is_a_clean_error(capsys: pytest.CaptureFixture[str]) -> None:
    """The config is the input, so a wrong path reads like one rather than like a crash."""
    assert session_cli.main(["/no/such/config.yaml"]) == ERROR_EXIT_CODE
    assert "not found" in capsys.readouterr().err


def test_an_unreadable_config_is_a_clean_error_too(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A directory passed as the config is a mistyped path, not a bug to report.

    "Missing" is only the most common way a config path is wrong; a directory, a broken
    symlink or a file without read permission all fail at ``open`` instead of at the
    existence check, which is the gap a bare ``FileNotFoundError`` left open.
    """
    assert session_cli.main([str(tmp_path)]) == ERROR_EXIT_CODE

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Traceback" not in captured.err
    assert str(tmp_path) in captured.err


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ({"sessions": [SESSION], "session_roots": ["/data"]}, "session_roots"),
        ({"sessions": [SESSION], "session_list_uri": "/data/list.txt"}, "session_list_uri"),
        (
            {"sessions": [SESSION], "session_roots": ["/data"], "session_list_uri": "/data/list.txt"},
            "session_list_uri and session_roots",
        ),
        ({"sessions": [SESSION, "/data/other"]}, "names 2"),
    ],
)
def test_an_input_naming_more_than_one_session_is_refused_without_expanding_it(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config: Callable[..., list[str]],
    block: dict[str, object],
    expected: str,
) -> None:
    """Refused on the config, not on what it expands to.

    Expanding first would cost a listing to say the same thing, and would *pass* for a
    root that happens to hold one session today -- then start failing the day a second
    one lands. The message names ``run-pipeline`` because that is the tool being asked for.
    """
    monkeypatch.setattr(session_cli, "run_session", lambda *_a, **_k: pytest.fail("measured anyway"))

    assert session_cli.main(config(input=block)) == ERROR_EXIT_CODE
    stderr = capsys.readouterr().err
    assert expected in stderr
    assert "run-pipeline" in stderr


def test_a_config_without_a_manifest_never_reaches_for_one(
    monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]
) -> None:
    """Reading from the index is opt-in, so an unset ``container.index_uri`` must not open a dataset."""
    seen: dict[str, object] = {}
    _stub_session(monkeypatch, capture=seen)
    monkeypatch.setattr(
        cli_support.Mp4IndexLookup, "open", staticmethod(lambda *_a, **_k: pytest.fail("opened a manifest unasked"))
    )

    assert session_cli.main(config()) == PASS_EXIT_CODE
    assert seen["index_lookups"] == {}


def test_the_manifest_is_opened_once_and_handed_down(
    monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]
) -> None:
    """Opened here and shared across the session; the runner decides per stream."""
    lookup = object()
    seen: dict[str, object] = {}
    _stub_session(monkeypatch, capture=seen)
    monkeypatch.setattr(cli_support.Mp4IndexLookup, "open", staticmethod(lambda *_a, **_k: lookup))

    argv = config(**declared_checks(index_uri="s3://bucket/mp4-index/manifest.lance"))
    assert session_cli.main(argv) == PASS_EXIT_CODE
    assert seen["index_lookups"] == {"s3://bucket/mp4-index/manifest.lance": lookup}


def test_a_configured_manifest_that_is_not_built_fails_rather_than_reading_the_videos(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """A named but absent manifest is a typo; falling back would time one run two ways."""
    monkeypatch.setattr(cli_support.Mp4IndexLookup, "open", staticmethod(lambda *_a, **_k: None))
    monkeypatch.setattr(session_cli, "run_session", lambda *_a, **_k: pytest.fail("measured anyway"))

    argv = config(**declared_checks(index_uri="s3://bucket/mp4-index/manifest.lance"))
    assert session_cli.main(argv) == ERROR_EXIT_CODE
    assert "holds no mp4-index manifest" in capsys.readouterr().err


def test_an_unreadable_manifest_is_reported_as_the_manifest_failing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """The session is not what failed, and "could not check session" reads as a data finding."""

    def _explode(*_args: object, **_kwargs: object) -> object:
        msg = "manifest.lance has 3 row(s) at a record_schema_version other than 5"
        raise ValueError(msg)

    monkeypatch.setattr(cli_support.Mp4IndexLookup, "open", staticmethod(_explode))
    monkeypatch.setattr(session_cli, "run_session", lambda *_a, **_k: pytest.fail("measured anyway"))

    argv = config(**declared_checks(index_uri="s3://bucket/mp4-index/manifest.lance"))
    assert session_cli.main(argv) == ERROR_EXIT_CODE

    stderr = capsys.readouterr().err
    assert "container.index_uri s3://bucket/mp4-index/manifest.lance could not be read" in stderr
    assert "record_schema_version" in stderr, "the underlying reason has to survive the rewrap"
    assert "could not check session" not in stderr


def test_interrupt_exits_without_a_report(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """Ctrl-C exits 130 and writes no report.

    A session cut short has an unknown verdict, so emitting a partial report would
    invite reading it as the whole session; the exit code carries the outcome instead.
    """

    def _interrupt(*_a: object, **_k: object) -> SessionResult:
        raise KeyboardInterrupt

    monkeypatch.setattr(session_cli, "run_session", _interrupt)

    assert session_cli.main(config()) == INTERRUPTED_EXIT_CODE
    captured = capsys.readouterr()
    assert "interrupted" in captured.err
    assert captured.out == ""


def test_interrupt_masked_as_a_decode_error_still_reports_an_interruption(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """A Ctrl-C that libav reports as a decode error is still reported as an abort.

    Abandoning a read mid-stream leaves libav with a truncated source, which it reports
    as "Invalid data found when processing input". Passing that on verbatim would blame
    the file for the operator's Ctrl-C and hand back exit 2, so a wrapper would retry a
    deliberate cancellation.
    """

    def _fail_as_libav_would(*_a: object, **_k: object) -> SessionResult:
        signal.raise_signal(signal.SIGINT)
        msg = "Invalid data found when processing input"
        raise ValueError(msg)

    monkeypatch.setattr(session_cli, "run_session", _fail_as_libav_would)

    assert session_cli.main(config()) == INTERRUPTED_EXIT_CODE
    captured = capsys.readouterr()
    assert "interrupted" in captured.err
    assert "Invalid data" not in captured.err
    assert captured.out == ""


def test_interrupt_swallowed_by_libav_still_reports_an_interruption(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """A session that returns a report despite the Ctrl-C reports the abort instead.

    libav can absorb the abort in its seek callback, retry, and finish the stream, and a
    discovery listing never reaches a read so cannot notice the event at all. In neither
    case is a returned report evidence that the operator still wants the answer.
    """

    def _finish_anyway(*_a: object, **_k: object) -> SessionResult:
        signal.raise_signal(signal.SIGINT)  # cooperative: sets the flag, does not raise
        return _passing()

    monkeypatch.setattr(session_cli, "run_session", _finish_anyway)

    assert session_cli.main(config()) == INTERRUPTED_EXIT_CODE
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "interrupted" in captured.err


def test_second_interrupt_forces_an_unwind() -> None:
    """A second Ctrl-C raises, so a phase that never reaches a read can still be escaped.

    The first signal is only a request, which nothing outside the read path is obliged
    to notice -- a stalled bucket listing, say. The escalation is what keeps the tool
    from becoming unkillable in exchange for its quieter first press.
    """
    with interrupt_guard() as interrupted:
        signal.raise_signal(signal.SIGINT)
        assert interrupted.is_set()
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)


def test_render_failure_exits_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """A failure while rendering or writing the report yields exit code 2, not a traceback."""
    _stub_session(monkeypatch)

    def _boom(_report: object) -> str:
        msg = "unserializable measurement"
        raise ValueError(msg)

    monkeypatch.setattr(session_cli, "render_text", _boom)
    assert session_cli.main(config()) == ERROR_EXIT_CODE
    assert "error:" in capsys.readouterr().err


def test_json_output_is_valid(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """--json emits a parseable document with the session status."""
    _stub_session(monkeypatch)
    session_cli.main([*config(), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "PASS"
    assert (payload["num_expected_sensor_inputs"], payload["num_measured_sensor_inputs"]) == (1, 1)


def test_missing_local_path_exits_error(config: Callable[..., list[str]], capsys: pytest.CaptureFixture[str]) -> None:
    """A nonexistent local session path is a clean ERROR exit, not a traceback."""
    assert session_cli.main(config(session="/no/such/session/dir")) == ERROR_EXIT_CODE
    assert "error:" in capsys.readouterr().err


def test_a_corrupt_video_leaves_the_session_incomplete(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """End-to-end (no mocks): the one file resolves, cannot be read, and the session exits 2 saying why."""
    session = tmp_path / "session"
    session.mkdir()
    (session / "a.mp4").write_bytes(b"not a real video")
    assert session_cli.main(config(session=str(session))) == ERROR_EXIT_CODE
    out = capsys.readouterr().out
    assert "not measured:" in out
    assert "Session overall: INCOMPLETE" in out


def test_a_glob_matching_two_files_is_ambiguous(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """One sensor name means one file: two matches are reported against the sensor, and nothing is read."""
    session = tmp_path / "session"
    session.mkdir()
    for name in ("front.mp4", "rear.mp4"):
        (session / name).write_bytes(b"never opened")
    assert session_cli.main(config(session=str(session))) == ERROR_EXIT_CODE
    out = capsys.readouterr().out
    assert "camera: ambiguous" in out
    assert "0 of 1 measured" in out


def test_a_sensor_with_no_file_is_missing(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """A session that holds files, none of them the camera's, names the camera as missing."""
    session = tmp_path / "session"
    session.mkdir()
    (session / "notes.txt").write_text("not a video")
    assert session_cli.main(config(session=str(session))) == ERROR_EXIT_CODE
    assert "camera: missing" in capsys.readouterr().out


def _cameras(tmp_path: pathlib.Path, video: bytes, count: int) -> dict[str, object]:
    """Write ``count`` real videos into one session and declare one camera sensor per file."""
    session = tmp_path / "session"
    session.mkdir(parents=True)
    container = {"kind": "mp4", "timestamp_fields": ["edited_pts_ns"]}
    sources: dict[str, object] = {}
    sensors: dict[str, object] = {}
    for index in range(count):
        (session / f"cam{index}.mp4").write_bytes(video)
        sources[f"cam{index}"] = {"glob": [f"cam{index}.mp4"]}
        sensors[f"cam{index}"] = {"type": "camera", "source": f"cam{index}", "container": container}
    metrics = {f"cam{index}_timing": {"sensor": f"cam{index}", "metrics": CAMERA_METRICS[:1]} for index in range(count)}
    return {
        "session": str(session),
        "input": {"sessions": [str(session)]},
        "sources": sources,
        "sensors": sensors,
        "metrics": metrics,
    }


def test_progress_is_off_for_a_single_sensor_and_on_for_several(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    config: Callable[..., list[str]],
    h264_video: Callable[..., bytes],
) -> None:
    """The default follows the sensor count: one sensor's line would arrive with the report itself."""
    session_cli.main(config(**_cameras(tmp_path / "one", h264_video(), 1)))
    assert "[1/1]" not in capsys.readouterr().err

    session_cli.main(config(**_cameras(tmp_path / "many", h264_video(), 3)))
    assert "[1/3]" in capsys.readouterr().err


@pytest.mark.parametrize(("flag", "shown"), [("--progress", True), ("--no-progress", False)])
def test_an_explicit_progress_flag_overrides_the_sensor_count(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    config: Callable[..., list[str]],
    h264_video: Callable[..., bytes],
    flag: str,
    shown: bool,  # noqa: FBT001 - a parametrized expectation, not a mode switch
) -> None:
    """Either direction, so the default is a default rather than a rule."""
    session_cli.main([*config(**_cameras(tmp_path, h264_video(), 1)), flag])
    assert ("[1/1]" in capsys.readouterr().err) is shown


def test_progress_lines_never_leak_onto_stdout(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    config: Callable[..., list[str]],
    h264_video: Callable[..., bytes],
) -> None:
    """Stdout stays a single report / JSON document, whatever progress is doing."""
    session_cli.main([*config(**_cameras(tmp_path, h264_video(), 1)), "--progress"])
    captured = capsys.readouterr()
    assert "[1/1] -> PASS" in captured.err
    assert "[1/1]" not in captured.out


def test_silencing_progress_does_not_cost_the_store_its_content_identity(
    monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]
) -> None:
    """--no-progress is a display choice, and the ``HEAD`` responses are not for display.

    They are what the store records as content identity, and it reuses the caller's
    rather than issuing a second round of its own -- so dropping them here would cost a
    silent run either its identity columns or a duplicate lookup per stream.
    """
    seen: dict[str, object] = {}
    _stub_session(monkeypatch, capture=seen)
    monkeypatch.setattr(session_cli, "persist_run", lambda *_a, **_k: "run-id")

    argv = [*config(session="s3://bucket/clips/uuid/", output={"store_root": "/data/di-store"}), "--no-progress"]
    assert session_cli.main(argv) == PASS_EXIT_CODE

    factory = seen["make_stream_wrapper"]
    assert factory is not None, "the factory is what carries the lookup, display or no display"


def test_a_config_without_a_store_never_reaches_for_one(
    monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]
) -> None:
    """A null ``store_root`` is the Ray-free case, and it must not touch lance at all."""
    _stub_session(monkeypatch)
    monkeypatch.setattr(session_cli, "persist_run", lambda *_a, **_k: pytest.fail("wrote a store nobody asked for"))
    assert session_cli.main(config(output={"store_root": None})) == PASS_EXIT_CODE
    assert session_cli.main(config()) == PASS_EXIT_CODE, "an absent output block means the same thing"


def test_the_store_records_this_tool_as_the_writer(
    monkeypatch: pytest.MonkeyPatch, config: Callable[..., list[str]]
) -> None:
    """One name now that there is one tool. Write-only, so older rows keep theirs."""
    seen: dict[str, object] = {}
    _stub_session(monkeypatch)

    def _persist(store_root: str, result: object, **kwargs: object) -> str:
        seen["store_root"] = store_root
        seen["result"] = result
        seen.update(kwargs)
        return "run-id"

    monkeypatch.setattr(session_cli, "persist_run", _persist)
    assert session_cli.main(config(output={"store_root": "/data/di-store"})) == PASS_EXIT_CODE
    assert seen["store_root"] == "/data/di-store"
    assert seen["tool"] == "di"
    assert isinstance(seen["result"], SessionResult), "the store gets the same result the report printed"
    assert isinstance(seen["config"], ResolvedDataIntegrityConfig)


def test_perf_profile_reports_each_sensor_and_the_session_around_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """Read timings are per sensor; ``render_ms`` and the total are the session's own."""
    result = _passing("a", "b")

    def _run(_session_path: str, _config: object, **kwargs: object) -> SessionResult:
        stats = kwargs["stats"]
        assert isinstance(stats, dict)
        stats["a"] = {"read_ms": 2.0}
        stats["b"] = {"read_ms": 5.0}
        return result

    monkeypatch.setattr(session_cli, "run_session", _run)
    assert session_cli.main([*config(), "--perf-profile"]) == PASS_EXIT_CODE

    err = capsys.readouterr().err
    assert "[1/2] a: /data/session/a.mp4" in err
    assert "[2/2] b: /data/session/b.mp4" in err
    assert "read_ms        = 5.000" in err
    assert "num_samples    = 10" in err
    assert "render_ms" in err
    assert "total_ms" in err
    assert "stream_concurrency = 1" in err


def test_perf_profile_shows_a_gps_sensor_by_kind_rather_than_codec(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """GPS has no codec or reordering flag to show."""
    camera = _passing("g")
    assert camera.measurements is not None
    gps = attrs.evolve(camera.measurements.sensors["g"], sensor_type="gps", codec_name=None, has_bframes=None)
    result = attrs.evolve(camera, measurements=attrs.evolve(camera.measurements, sensors={"g": gps}))

    def _run(_session_path: str, _config: object, **kwargs: object) -> SessionResult:
        stats = kwargs["stats"]
        assert isinstance(stats, dict)
        stats["g"] = {"read_ms": 2.0}
        return result

    monkeypatch.setattr(session_cli, "run_session", _run)
    assert session_cli.main([*config(), "--perf-profile"]) == PASS_EXIT_CODE

    err = capsys.readouterr().err
    assert "sensor         = gps" in err
    assert "codec" not in err


def test_perf_profile_says_when_the_phases_cannot_be_added_up(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """Above concurrency 1 the per-sensor reads overlap, so a profile has to say so."""
    _stub_session(monkeypatch)
    argv = [*config(execution={"stream_concurrency": 4}), "--perf-profile"]
    assert session_cli.main(argv) == PASS_EXIT_CODE
    assert "sensors overlap" in capsys.readouterr().err


def test_perf_profile_distinguishes_an_unmeasured_sensor_from_an_instant_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """A sensor that was never read was never timed, and zeros would read as one that flew."""
    _stub_session(monkeypatch, incomplete_result("s", files={"a": "a.mp4"}, error="moov atom not found"))
    assert session_cli.main([*config(), "--perf-profile"]) == ERROR_EXIT_CODE

    err = capsys.readouterr().err
    assert "not measured  = INCOMPLETE" in err
    assert "read_ms" not in err


def test_no_perf_profile_means_no_stats_are_collected(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], config: Callable[..., list[str]]
) -> None:
    """The runner skips the bookkeeping when nothing will print it."""
    seen: dict[str, object] = {}
    _stub_session(monkeypatch, capture=seen)
    assert session_cli.main(config()) == PASS_EXIT_CODE
    assert seen["stats"] is None
    assert "Per-phase" not in capsys.readouterr().err


def test_counting_reader_counts_and_delegates() -> None:
    """_CountingReader tallies bytes read and passes seek/tell through to the raw stream."""
    seen: list[int] = []
    raw = io.BytesIO(b"abcdefghij")
    reader = session_cli._CountingReader(raw, seen.append)
    assert reader.read(4) == b"abcd"
    assert reader.read() == b"efghij"
    assert seen == [4, 10]  # cumulative counts
    assert reader.seekable()
    assert reader.readable()
    reader.seek(0)
    assert reader.tell() == 0
    # readinto routes through read, so it is counted too.
    buf = bytearray(3)
    assert reader.readinto(buf) == 3
    assert bytes(buf) == b"abc"
    assert seen[-1] == 13


def test_progress_shows_total_and_percent_when_size_known(capsys: pytest.CaptureFixture[str]) -> None:
    """When a size lookup resolves, the counter renders read/total (pct%)."""
    progress = session_cli._Progress(stat_lookup=lambda _s: StorageStat(size_bytes=100))
    wrapper = progress.make_wrapper(1, 1, "s3://bucket/clip.mp4")
    stream = wrapper(io.BytesIO(b"x" * 50))
    stream.read()  # 50 of 100 bytes -> 50%
    assert "(50%)" in capsys.readouterr().err


def test_progress_survives_a_raising_size_lookup(capsys: pytest.CaptureFixture[str]) -> None:
    """A size lookup that raises degrades to the unknown-size counter, it does not propagate."""
    progress = session_cli._Progress(stat_lookup=_boom_stat)
    wrapper = progress.make_wrapper(1, 1, "s3://bucket/clip.mp4")
    stream = wrapper(io.BytesIO(b"x" * 50))
    stream.read()
    assert "MB read" in capsys.readouterr().err


def test_progress_drops_live_counter_when_streams_overlap(capsys: pytest.CaptureFixture[str]) -> None:
    """Concurrent streams cannot share one redrawn line, so the in-place counter is off.

    The byte total still has to reach the finish line, and nothing may emit a carriage
    return that would stomp another stream's output.
    """
    progress = session_cli._Progress(stat_lookup=lambda _s: StorageStat(size_bytes=100), live_byte_counter=False)
    wrapper = progress.make_wrapper(1, 2, "s3://bucket/clip.mp4")
    stream = wrapper(io.BytesIO(b"x" * 50))
    stream.read()
    assert capsys.readouterr().err == ""

    progress.finish(1, 2, "s3://bucket/clip.mp4", OverallStatus.PASS)
    err = capsys.readouterr().err
    assert "\r" not in err
    assert "MB read" in err


def test_progress_skips_the_size_lookup_without_the_live_counter() -> None:
    """No size lookup when nothing will display the total, which is the concurrent default.

    Only the live counter reads the total; the finish line reports bytes actually read.
    On a cloud source the lookup is a HEAD behind a freshly built client per stream, and
    that construction holds the interpreter lock, so a dozen concurrent streams queue up
    behind it -- measurably, for a value that would be thrown away.
    """
    looked_up: list[str] = []

    def _record(source: str) -> StorageStat:
        looked_up.append(source)
        return StorageStat(size_bytes=100)

    progress = session_cli._Progress(stat_lookup=_record, live_byte_counter=False)
    progress.make_wrapper(1, 2, "s3://bucket/clip.mp4")(io.BytesIO(b"x" * 50)).read()
    assert looked_up == []

    # Still consulted when the counter is there to show it.
    live = session_cli._Progress(stat_lookup=_record, live_byte_counter=True)
    live.make_wrapper(1, 1, "s3://bucket/clip.mp4")(io.BytesIO(b"x" * 50)).read()
    assert looked_up == ["s3://bucket/clip.mp4"]

    # ...and when the store needs the response as content identity, even though the
    # counter itself is off. One HEAD per stream, two consumers.
    storing = session_cli._Progress(stat_lookup=_record, live_byte_counter=False, collect_stats=True)
    storing.make_wrapper(1, 2, "s3://bucket/other.mp4")(io.BytesIO(b"x" * 50)).read()
    assert looked_up == ["s3://bucket/clip.mp4", "s3://bucket/other.mp4"]
    assert storing.stats["s3://bucket/other.mp4"].size_bytes == 100


def test_a_silenced_progress_still_looks_up_what_the_store_needs() -> None:
    """``display=False`` must not reach the lookup, only the drawing.

    The counting wrapper does go away -- nothing reads the count -- but the one ``HEAD``
    per stream has a second consumer that does not care what is on screen.
    """
    looked_up: list[str] = []

    def _record(source: str) -> StorageStat:
        looked_up.append(source)
        return StorageStat(size_bytes=100)

    progress = session_cli._Progress(stat_lookup=_record, display=False, collect_stats=True)
    wrapper = progress.make_wrapper(1, 4, "s3://bucket/clip.mp4")
    assert wrapper(io.BytesIO(b"x" * 50)).read() == b"x" * 50, "the stream itself is untouched"
    assert looked_up == ["s3://bucket/clip.mp4"]
    assert progress.stats["s3://bucket/clip.mp4"].size_bytes == 100


@pytest.mark.parametrize("lookup", [lambda _s: None, _boom_stat])
def test_a_lookup_that_learned_nothing_is_not_cached_for_the_store(
    lookup: Callable[[str], StorageStat | None],
) -> None:
    """``None`` is a HEAD that learned nothing, and the store must be free to retry it.

    Caching it would satisfy the store's "reuse the caller's stat" path and persist a
    null ETag and size for an object that is perfectly readable.
    """
    progress = session_cli._Progress(stat_lookup=lookup, live_byte_counter=False, collect_stats=True)
    progress.make_wrapper(1, 2, "s3://bucket/clip.mp4")(io.BytesIO(b"x" * 50)).read()
    assert progress.stats == {}


def test_progress_writes_whole_lines_under_concurrent_hooks() -> None:
    """Hooks run on worker threads, so a line must never be interleaved with another's."""
    progress = session_cli._Progress(live_byte_counter=False)
    written: list[str] = []
    barrier = threading.Barrier(4, timeout=30)

    def _start(index: int) -> None:
        barrier.wait()
        progress.start(index, 4, f"s3://bucket/clip{index}.mp4")

    with io.StringIO() as buffer:
        real_stderr, sys.stderr = sys.stderr, buffer
        try:
            threads = [threading.Thread(target=_start, args=(i,)) for i in range(1, 5)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            written = buffer.getvalue().splitlines()
        finally:
            sys.stderr = real_stderr

    assert sorted(written) == sorted(f"[{i}/4] s3://bucket/clip{i}.mp4" for i in range(1, 5))


def test_progress_falls_back_to_read_only_when_size_unknown(capsys: pytest.CaptureFixture[str]) -> None:
    """With no resolvable size, the counter shows a bare 'MB read' figure.

    A stat carrying an ETag but no size, rather than an empty one: ``object_stat``
    collapses a lookup that learned nothing at all to ``None``, so an all-fields-empty
    stat is not an input the progress display can actually receive.
    """
    progress = session_cli._Progress(stat_lookup=lambda _s: StorageStat(etag="abc"))
    wrapper = progress.make_wrapper(1, 1, "s3://bucket/clip.mp4")
    stream = wrapper(io.BytesIO(b"x" * 50))
    stream.read()
    err = capsys.readouterr().err
    assert "MB read" in err
    assert "%" not in err
