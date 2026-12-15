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

"""Unit tests for the session runner: resolving one file per sensor, measuring, and retrying sessions."""

import io
import pathlib
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from types import SimpleNamespace
from typing import Any, BinaryIO

import attrs
import pytest
from foxglove_schemas_protobuf.LocationFix_pb2 import LocationFix
from mcap.writer import CompressionType, Writer

from cosmos_curator.next.recipes.data_integrity import session_runner, sources
from cosmos_curator.next.recipes.data_integrity.config import ResolvedDataIntegrityConfig
from cosmos_curator.next.recipes.data_integrity.session_runner import (
    AMBIGUOUS,
    MISSING,
    SessionInputs,
    SessionResult,
    measure_session,
    plan_session,
    run_session,
    sensor_selector,
)
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.sensors.contracts import TimestampSource
from cosmos_curator.sensors.data_integrity.evaluation import EvaluationStatus
from cosmos_curator.sensors.data_integrity.identity import SELECTOR_MCAP_TOPIC, SELECTOR_VIDEO_STREAM
from cosmos_curator.sensors.data_integrity.results import (
    OverallStatus,
)
from tests.cosmos_curator.core.sensors.test_utils import location_fix_descriptor_set
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import (
    CAMERA_METRICS,
    SENSOR_NAME,
    SESSION_METRICS,
    FakeSensor,
    declared_checks,
)

#: One frame at 30 fps, the rate every camera here declares.
_PERIOD_NS = 33_333_333


def _checks(
    names: Sequence[str] = ("front", "rear"),
    *,
    expected_hz: float | None = 30.0,
    timestamp_fields: tuple[str, ...] = ("eof_ns", "edited_pts_ns"),
    index_uri: str | None = None,
    group: bool = True,
    metrics: Sequence[str] = CAMERA_METRICS,
) -> dict[str, Any]:
    """Declare one camera per name, each reading ``<name>.mp4``, and optionally a group over them all."""
    container: dict[str, Any] = {"kind": "mp4", "timestamp_fields": list(timestamp_fields)}
    if index_uri is not None:
        container["index_uri"] = index_uri
    checks: dict[str, Any] = {
        "sources": {f"{name}_files": {"glob": [f"{name}.mp4"]} for name in names},
        "sensors": {
            name: {
                "type": "camera",
                "source": f"{name}_files",
                "expected_hz": expected_hz,
                "clock": "vehicle",
                "container": container,
            }
            for name in names
        },
        "metrics": {f"{name}_timing": {"sensor": name, "metrics": list(metrics)} for name in names},
    }
    if group:
        checks["metrics"]["rig"] = {"sensors": list(names), "metrics": SESSION_METRICS}
    return checks


def _config(
    names: Sequence[str] = ("front", "rear"),
    *,
    session: str = "sess",
    workers: int = 1,
    attempts: int = 1,
    checks: dict[str, Any] | None = None,
    **declared: Any,  # noqa: ANN401 -- forwarded to _checks
) -> ResolvedDataIntegrityConfig:
    """Resolve a ``di`` config over *session*; ``checks`` replaces the declared cameras outright."""
    return ResolvedDataIntegrityConfig.resolve_data(
        {
            "schema_version": 2,
            "kind": "data-integrity",
            "input": {"sessions": [session]},
            "execution": {"stream_concurrency": workers, "session_attempts": attempts},
            **(checks or _checks(names, **declared)),
        }
    )


def _inputs(config: ResolvedDataIntegrityConfig) -> SessionInputs:
    """Resolve every declared sensor to ``s3://b/<name>.mp4`` without listing anything."""
    return SessionInputs(files={name: f"s3://b/{name}.mp4" for name in config.sensors})


def _frames(n: int = 10, start: int = 0) -> list[int]:
    return [start + i * _PERIOD_NS for i in range(n)]


@attrs.define
class _Sensor(FakeSensor):
    """A fake sensor that runs ``on_read`` when it is read."""

    on_read: Callable[[], None] | None = None

    def iter_batches(self, batch_size: int = 1) -> list[Any]:
        if self.on_read is not None:
            self.on_read()
        return super().iter_batches(batch_size)


def _open_with(monkeypatch: pytest.MonkeyPatch, opener: Callable[..., AbstractContextManager[Any]]) -> list[str]:
    """Open every sensor through ``opener(source, **kwargs)``; returns the sources opened, in order."""
    opened: list[str] = []

    def _open(source: str, _sensor: object, **kwargs: object) -> AbstractContextManager[Any]:
        opened.append(source)
        return opener(source, **kwargs)

    monkeypatch.setattr(session_runner, "open_sensor", _open)
    return opened


@contextmanager
def _ok(_source: str = "", **_kwargs: object) -> Iterator[FakeSensor]:
    yield FakeSensor(_frames())


def _measure(config: ResolvedDataIntegrityConfig, **kwargs: Any) -> SessionResult:  # noqa: ANN401
    return measure_session("sess", _inputs(config), config, **kwargs)


# -- planning ---------------------------------------------------------------------------


def _touch(root: pathlib.Path, *names: str) -> None:
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"")


def test_each_sensor_resolves_to_the_one_file_its_source_matches(tmp_path: pathlib.Path) -> None:
    """A sensor with one match has a file; one with none is missing, and the session is not empty."""
    _touch(tmp_path, "recorder-00/front.mp4", "notes.txt")
    config = _config(checks=declared_checks(camera_glob="recorder-*/front.mp4", gps_glob="recorder-*/gps.mcap"))

    inputs = plan_session(str(tmp_path), config)

    assert inputs.files == {SENSOR_NAME: str(tmp_path / "recorder-00" / "front.mp4")}
    assert inputs.unresolved == {"gps": MISSING}
    assert not inputs.empty


def test_a_source_matching_two_files_is_ambiguous(tmp_path: pathlib.Path) -> None:
    """Two matches are never two results under one name: the sensor has no file."""
    _touch(tmp_path, "recorder-00/front.mp4", "recorder-01/front.mp4")

    inputs = plan_session(str(tmp_path), _config(checks=declared_checks(camera_glob="recorder-*/front.mp4")))

    assert inputs.files == {}
    assert inputs.unresolved == {SENSOR_NAME: AMBIGUOUS}


def test_two_sensors_may_read_one_file(tmp_path: pathlib.Path) -> None:
    """Separate sensor names can select different topics of the same MCAP."""
    _touch(tmp_path, "rig.mcap")

    inputs = plan_session(str(tmp_path), _two_topic_config(str(tmp_path)))

    assert inputs.files == {"gps_fix": str(tmp_path / "rig.mcap"), "gps_raw": str(tmp_path / "rig.mcap")}
    assert inputs.unresolved == {}


def test_an_empty_session_is_empty_rather_than_every_sensor_missing(tmp_path: pathlib.Path) -> None:
    """A wrong session path reads as empty."""
    assert plan_session(str(tmp_path), _config(checks=declared_checks(gps_glob="gps.mcap"))) == SessionInputs(
        files={}, empty=True
    )


def test_a_cloud_session_with_files_but_no_match_is_missing_its_sensor(monkeypatch: pytest.MonkeyPatch) -> None:
    """The suffix-filtered listing is empty, yet the session holds files, so the sensor is missing."""

    def _list(_prefix: str, *, suffixes: tuple[str, ...] | None = None, **_k: object) -> list[str]:
        return [] if suffixes else ["s3://b/clips/x/notes.json"]

    monkeypatch.setattr("cosmos_curator.next.recipes.data_integrity.discovery.list_storage_objects", _list)

    inputs = plan_session(
        "s3://b/clips/x", _config(session="s3://b/clips/x", checks=declared_checks(camera_glob="*.mp4"))
    )

    assert (inputs.files, inputs.unresolved, inputs.empty) == ({}, {SENSOR_NAME: MISSING}, False)


def test_an_empty_cloud_session_stays_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing at all under the prefix reads as an empty session."""
    monkeypatch.setattr(
        "cosmos_curator.next.recipes.data_integrity.discovery.list_storage_objects", lambda *_a, **_k: []
    )

    inputs = plan_session(
        "s3://b/clips/x", _config(session="s3://b/clips/x", checks=declared_checks(camera_glob="*.mp4"))
    )

    assert inputs.empty


def test_an_azure_session_is_refused_even_when_called_directly() -> None:
    """Data integrity reads local paths and s3:// only, through every entry point."""
    with pytest.raises(ValueError, match="az:// is not supported"):
        plan_session("az://container/clips/x", _config())


@pytest.mark.parametrize(
    ("sensor", "selector"),
    [("gps_fix", (SELECTOR_MCAP_TOPIC, "/gps/fix")), ("gps_raw", (SELECTOR_MCAP_TOPIC, "/gps/raw"))],
)
def test_a_sensor_names_the_stream_inside_its_file(sensor: str, selector: tuple[str, str]) -> None:
    """The store keys a sensor input on its file and the stream inside it."""
    assert sensor_selector(_two_topic_config("sess"), sensor) == selector
    assert sensor_selector(_config(), "front") == (SELECTOR_VIDEO_STREAM, "0")


# -- an unresolved session is never opened ---------------------------------------------------


@pytest.mark.parametrize(
    ("unresolved", "empty", "reason"),
    [
        ({"rear": MISSING}, False, "sensor 'rear': missing"),
        ({"rear": AMBIGUOUS}, False, "sensor 'rear': ambiguous"),
        ({}, True, "the session holds no files"),
    ],
)
def test_a_session_without_every_input_is_incomplete_and_opens_nothing(
    monkeypatch: pytest.MonkeyPatch,
    unresolved: dict[str, str],
    empty: bool,  # noqa: FBT001 -- a parametrized case
    reason: str,
) -> None:
    """Missing, ambiguous and empty all leave the session INCOMPLETE, saying why, before any read."""
    opened = _open_with(monkeypatch, _ok)
    files = {} if empty else {"front": "s3://b/front.mp4"}

    result = measure_session("sess", SessionInputs(files, unresolved, empty=empty), _config())

    assert result.status is OverallStatus.INCOMPLETE
    assert result.error == reason
    assert (result.measurements, result.judgment, result.num_measured_sensor_inputs) == (None, None, 0)
    assert result.num_expected_sensor_inputs == 2
    assert opened == []


# -- measuring ----------------------------------------------------------------------------------


def test_a_session_measures_every_sensor_and_judges_its_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every sensor once, then the group over their bounds; the hooks name files, not sensors."""
    _open_with(monkeypatch, _ok)
    started: list[tuple[int, int, str]] = []
    done: list[tuple[int, int, str, OverallStatus]] = []
    stats: dict[str, dict[str, float]] = {}

    result = _measure(
        _config(),
        on_sensor_start=lambda *args: started.append(args),
        on_sensor_done=lambda *args: done.append(args),
        stats=stats,
    )

    assert result.status is OverallStatus.PASS
    assert result.num_measured_sensor_inputs == result.num_expected_sensor_inputs == 2
    assert result.measurements is not None
    assert result.judgment is not None
    assert list(result.measurements.sensors) == ["front", "rear"]
    assert set(result.judgment.groups["rig"]) == set(SESSION_METRICS)
    assert started == [(1, 2, "s3://b/front.mp4"), (2, 2, "s3://b/rear.mp4")]
    assert done == [(1, 2, "s3://b/front.mp4", OverallStatus.PASS), (2, 2, "s3://b/rear.mp4", OverallStatus.PASS)]
    assert set(stats) == {"front", "rear"}
    assert all("read_ms" in timing for timing in stats.values())


def test_a_sensor_without_samples_leaves_the_session_incomplete(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otherwise every check would skip and the session would pass."""

    @contextmanager
    def _empty(source: str, **_kwargs: object) -> Iterator[FakeSensor]:
        yield FakeSensor([] if source.endswith("rear.mp4") else _frames())

    _open_with(monkeypatch, _empty)

    result = _measure(_config())

    assert result.status is OverallStatus.INCOMPLETE
    assert result.error == "sensor 'rear' holds no samples"


@pytest.mark.parametrize("max_workers", [1, 4])
def test_sensors_keep_plan_order_regardless_of_completion_order(
    monkeypatch: pytest.MonkeyPatch, max_workers: int
) -> None:
    """Concurrency must not reorder the result: slow sensors still land in plan order."""
    names = ["a", "b", "c", "d"]

    @contextmanager
    def _slow(source: str, **_kwargs: object) -> Iterator[FakeSensor]:
        rank = names.index(pathlib.PurePosixPath(source).stem)
        yield _Sensor(_frames(), on_read=lambda: time.sleep(0.02 * (len(names) - rank)))

    _open_with(monkeypatch, _slow)

    result = _measure(_config(names, group=False), max_workers=max_workers)

    assert result.measurements is not None
    assert list(result.measurements.sensors) == names


def test_sensors_are_read_together_when_given_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A barrier that only trips once all four are inside it: four are genuinely in flight together."""
    names = ["a", "b", "c", "d"]
    barrier = threading.Barrier(len(names), timeout=30)

    @contextmanager
    def _together(_source: str, **_kwargs: object) -> Iterator[FakeSensor]:
        def _wait() -> None:
            barrier.wait()

        yield _Sensor(_frames(), on_read=_wait)

    _open_with(monkeypatch, _together)

    result = _measure(_config(names, group=False), max_workers=len(names))

    assert result.status is OverallStatus.PASS


def test_a_serial_session_reads_on_the_callers_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default keeps the work on the caller's thread, so hooks stay where callers expect."""
    threads: list[str] = []

    @contextmanager
    def _here(_source: str, **_kwargs: object) -> Iterator[FakeSensor]:
        yield _Sensor(_frames(), on_read=lambda: threads.append(threading.current_thread().name))

    _open_with(monkeypatch, _here)

    _measure(_config(["front"], group=False))

    assert threads == [threading.current_thread().name]


# -- cancellation ---------------------------------------------------------------------------


def test_cancelling_aborts_in_flight_reads_instead_of_waiting_for_them(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancelled session stops at its next read boundary, not at the end of the download."""
    cancel = threading.Event()
    reads_after_cancel = 0

    class _Endless(io.RawIOBase):
        """A source that never runs out, standing in for a large object."""

        def read(self, _size: int | None = -1) -> bytes:
            nonlocal reads_after_cancel
            if cancel.is_set():
                reads_after_cancel += 1
            return b"\0" * 4096

        def readable(self) -> bool:
            return True

    @contextmanager
    def _read(_source: str, *, stream_wrapper: Any = None, **_kwargs: object) -> Iterator[FakeSensor]:  # noqa: ANN401
        assert callable(stream_wrapper), "the runner must install a cancellation wrapper"
        reader = stream_wrapper(_Endless())

        def _download() -> None:
            assert reader.read(4096) != b"", "reads must pass through until cancelled"
            cancel.set()  # stands in for the SIGINT landing mid-read
            # EOF, rather than an exception, is what stops the demuxer quietly.
            assert reader.read(4096) == b""

        yield _Sensor(_frames(), on_read=_download)

    _open_with(monkeypatch, _read)

    with pytest.raises(KeyboardInterrupt):
        _measure(_config(), cancel=cancel, max_workers=2)

    assert reads_after_cancel == 0, "kept reading the source after the cancellation"


def test_cancelling_wraps_the_callers_own_stream_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancellation composes with a caller's wrapper rather than displacing it."""
    counted: list[int] = []

    def _make_counter(_index: int, _total: int, _source: str) -> Callable[[BinaryIO], BinaryIO]:
        def _wrap(stream: BinaryIO) -> BinaryIO:
            counted.append(id(stream))
            return stream

        return _wrap

    @contextmanager
    def _read(_source: str, *, stream_wrapper: Any = None, **_kwargs: object) -> Iterator[FakeSensor]:  # noqa: ANN401
        assert callable(stream_wrapper)
        stream_wrapper(io.BytesIO(b"x"))
        yield FakeSensor(_frames())

    _open_with(monkeypatch, _read)

    _measure(_config(["front"], group=False), cancel=threading.Event(), make_stream_wrapper=_make_counter)

    assert len(counted) == 1, "the caller's wrapper was not applied"


def test_cancelling_while_preparing_inputs_opens_nothing_more(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Ctrl-C during one input's metadata request stops before that input or any other is opened."""
    cancel = threading.Event()
    prepared: list[str] = []

    def _make_wrapper(_index: int, _total: int, source: str) -> Callable[[BinaryIO], BinaryIO]:
        prepared.append(source)
        cancel.set()  # stands in for the SIGINT landing during this input's HEAD
        return lambda stream: stream

    opened = _open_with(monkeypatch, _ok)

    with pytest.raises(KeyboardInterrupt):
        _measure(_config(["a", "b", "c"]), cancel=cancel, make_stream_wrapper=_make_wrapper)

    assert prepared == ["s3://b/a.mp4"]
    assert opened == []


def test_an_interrupt_stops_starting_queued_sensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interrupt propagates and the pool abandons its backlog rather than draining it."""
    names = ["boom", *[f"s{i}" for i in range(39)]]
    started: list[str] = []
    lock = threading.Lock()

    @contextmanager
    def _read(source: str, **_kwargs: object) -> Iterator[FakeSensor]:
        name = pathlib.PurePosixPath(source).stem

        def _go() -> None:
            with lock:
                started.append(name)
            if name == "boom":
                raise KeyboardInterrupt
            time.sleep(0.05)

        yield _Sensor(_frames(), on_read=_go)

    _open_with(monkeypatch, _read)

    with pytest.raises(KeyboardInterrupt):
        _measure(_config(names, group=False), max_workers=2)

    assert len(started) <= 10, f"kept starting sensors after the interrupt: {started}"


def test_a_cancelled_session_is_not_logged_as_a_failed_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """An aborted read propagates instead of being diagnosed as the session's failure.

    Cancelling makes the reader report EOF, which libav raises as a decode error.
    """
    cancel = threading.Event()
    logged: list[str] = []
    monkeypatch.setattr(session_runner.logger, "opt", lambda **_k: SimpleNamespace(debug=logged.append))

    def _abort() -> None:
        cancel.set()
        msg = "Invalid data found when processing input"
        raise ValueError(msg)

    @contextmanager
    def _read(_source: str, **_kwargs: object) -> Iterator[FakeSensor]:
        yield _Sensor(_frames(), on_read=_abort)

    _open_with(monkeypatch, _read)

    with pytest.raises(KeyboardInterrupt):
        _measure(_config(["front"], group=False, attempts=3), cancel=cancel)

    assert logged == [], "diagnosed an operator abort as a failed run"


# -- retrying the whole session -----------------------------------------------------------------


def _count_attempts(
    monkeypatch: pytest.MonkeyPatch,
    exc: BaseException,
    *,
    max_attempts: int,
    succeed_after: int = 0,
    names: Sequence[str] = ("front", "rear"),
) -> tuple[SessionResult, int, list[str]]:
    """Measure a session whose reads raise ``exc`` until attempt ``succeed_after``; count attempts and opens."""
    attempts = 0

    @contextmanager
    def _flaky(source: str, **_kwargs: object) -> Iterator[FakeSensor]:
        def _read() -> None:
            nonlocal attempts
            # The first sensor read starts an attempt; the rest of it shares the count.
            if source.endswith(f"{names[0]}.mp4"):
                attempts += 1
            if not succeed_after or attempts <= succeed_after:
                raise exc

        yield _Sensor(_frames(), on_read=_read)

    opened = _open_with(monkeypatch, _flaky)
    monkeypatch.setattr(session_runner.time, "sleep", lambda _s: None)

    result = _measure(_config(names, attempts=max_attempts))
    return result, attempts, opened


def test_a_budget_of_one_attempt_does_not_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """A budget of one is a budget, not a floor: one attempt, then INCOMPLETE with the cause."""
    result, attempts, _ = _count_attempts(monkeypatch, TimeoutError("read timed out"), max_attempts=1)

    assert attempts == 1
    assert (result.status, result.error) == (OverallStatus.INCOMPLETE, "read timed out")


def test_a_transport_hiccup_retries_the_whole_session_reopening_every_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Over thousands of cloud sessions, a read timeout is not a data-quality finding."""
    result, attempts, opened = _count_attempts(
        monkeypatch, ConnectionResetError("reset"), max_attempts=3, succeed_after=2
    )

    assert attempts == 3
    assert opened == ["s3://b/front.mp4", "s3://b/rear.mp4"] * 3
    assert result.status is OverallStatus.PASS
    assert result.num_measured_sensor_inputs == 2


def test_an_exhausted_retry_budget_leaves_the_session_incomplete_with_the_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last attempt's failure is reported, so the session is never silently dropped."""
    result, attempts, _ = _count_attempts(monkeypatch, TimeoutError("read timed out"), max_attempts=3)

    assert attempts == 3
    assert (result.status, result.error, result.measurements) == (OverallStatus.INCOMPLETE, "read timed out", None)


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("Invalid data found when processing input"),
        FileNotFoundError("no such object"),
        PermissionError("access denied"),
    ],
)
def test_a_failure_that_is_not_transport_is_not_retried(monkeypatch: pytest.MonkeyPatch, exc: BaseException) -> None:
    """A malformed or missing file is not a transport problem, and re-reading it wastes the budget."""
    result, attempts, _ = _count_attempts(monkeypatch, exc, max_attempts=3)

    assert attempts == 1
    assert result.status is OverallStatus.INCOMPLETE
    assert result.error == str(exc)


def test_a_failure_while_opening_is_retried_like_one_while_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opening a source is part of the attempt: a transport error there reopens the session too."""
    calls = 0

    def _open(source: str, **_kwargs: object) -> AbstractContextManager[FakeSensor]:
        nonlocal calls
        calls += 1
        if calls == 1:
            msg = "connect timeout"
            raise TimeoutError(msg)
        return _ok(source)

    opened = _open_with(monkeypatch, _open)
    monkeypatch.setattr(session_runner.time, "sleep", lambda _s: None)

    result = _measure(_config(attempts=2))

    assert result.status is OverallStatus.PASS
    assert opened == ["s3://b/front.mp4", "s3://b/front.mp4", "s3://b/rear.mp4"]


def test_an_interrupt_during_the_backoff_is_not_held_for_the_whole_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancel landing mid-backoff ends the session at once, and buys it no further attempt."""
    cancel = threading.Event()
    attempts = 0
    backoff_s = 30.0
    monkeypatch.setattr(session_runner, "_RETRY_BACKOFF_FACTOR", backoff_s)
    monkeypatch.setattr(session_runner, "_RETRY_MAX_WAIT_S", backoff_s)

    def _timeout() -> None:
        nonlocal attempts
        attempts += 1
        threading.Timer(0.05, cancel.set).start()  # stands in for the SIGINT landing
        msg = "read timed out"
        raise TimeoutError(msg)

    @contextmanager
    def _read(_source: str, **_kwargs: object) -> Iterator[FakeSensor]:
        yield _Sensor(_frames(), on_read=_timeout)

    _open_with(monkeypatch, _read)

    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        _measure(_config(["front"], group=False, attempts=2), cancel=cancel)
    elapsed = time.monotonic() - started

    assert attempts == 1, "an interrupt bought the aborted read another attempt"
    assert elapsed < backoff_s / 2, f"waited out the backoff before noticing the interrupt ({elapsed:.1f}s)"


# -- real files -------------------------------------------------------------------------------


def _lookups(config: ResolvedDataIntegrityConfig) -> dict[str, Mp4IndexLookup]:
    return {uri: Mp4IndexLookup.open_required(uri) for uri in config.index_uris()}


def test_a_session_verdict_can_fail_a_set_of_passing_sensors(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
    sensor_timeline: Callable[..., pathlib.Path],
) -> None:
    """Sensors that stopped at different times fail on the group's own verdict."""
    for name, frames in (("front", 30), ("rear", 15)):
        (tmp_path / f"{name}.mp4").write_bytes(h264_video(frames=frames))
        manifest = sensor_timeline(tmp_path / f"{name}.mp4", frames=frames)
    config = _config(session=str(tmp_path), index_uri=str(manifest), timestamp_fields=("eof_ns",))

    result = run_session(str(tmp_path), config, index_lookups=_lookups(config))

    assert result.judgment is not None
    assert {verdict.status for by_metric in result.judgment.sensors.values() for verdict in by_metric.values()} <= {
        EvaluationStatus.PASS,
        EvaluationStatus.SKIPPED,
    }, "each sensor is fine on its own"
    assert result.judgment.groups["rig"]["multi_sensor_overlap"].status is EvaluationStatus.FAIL
    assert result.status is OverallStatus.FAIL


def test_a_one_camera_group_has_nothing_to_compare(tmp_path: pathlib.Path, h264_video: Callable[..., bytes]) -> None:
    """The common case for a single-camera clip, and it must not read as agreement."""
    (tmp_path / "front.mp4").write_bytes(h264_video())

    result = run_session(str(tmp_path), _config(["front"], session=str(tmp_path)))

    assert result.judgment is not None
    assert {verdict.status for verdict in result.judgment.groups["rig"].values()} == {EvaluationStatus.SKIPPED}
    assert result.status is OverallStatus.PASS


def test_a_rig_on_container_pts_is_skipped_rather_than_passed(
    tmp_path: pathlib.Path, h264_video: Callable[..., bytes]
) -> None:
    """Two cameras on container PTS agree by construction, so the group is skipped, naming the clock."""
    for name in ("front", "rear"):
        (tmp_path / f"{name}.mp4").write_bytes(h264_video(frames=30))

    result = run_session(str(tmp_path), _config(session=str(tmp_path)))

    assert result.measurements is not None
    assert result.judgment is not None
    assert {sensor.timestamp_source for sensor in result.measurements.sensors.values()} == {
        TimestampSource.CONTAINER_PTS
    }
    rig = result.judgment.groups["rig"]
    assert {verdict.status for verdict in rig.values()} == {EvaluationStatus.SKIPPED}
    assert all("container PTS" in verdict.reason for verdict in rig.values())
    assert result.status is OverallStatus.PASS


def test_a_rig_where_only_some_cameras_have_sensor_timelines_is_skipped_too(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
    sensor_timeline: Callable[..., pathlib.Path],
) -> None:
    """Half a rig's real clock is not half an answer: the comparison needs one clock."""
    for name in ("front", "rear"):
        (tmp_path / f"{name}.mp4").write_bytes(h264_video(frames=30))
    manifest = sensor_timeline(tmp_path / "front.mp4", frames=30)
    config = _config(session=str(tmp_path), index_uri=str(manifest))

    result = run_session(str(tmp_path), config, index_lookups=_lookups(config))

    assert result.judgment is not None
    assert all("disagree" in verdict.reason for verdict in result.judgment.groups["rig"].values())


def test_a_camera_without_its_sensor_clock_leaves_the_whole_session_incomplete(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
    sensor_timeline: Callable[..., pathlib.Path],
) -> None:
    """EOF only: a camera that cannot supply it is a read error, and a read error stops the session."""
    for name in ("front", "rear"):
        (tmp_path / f"{name}.mp4").write_bytes(h264_video(frames=30))
    manifest = sensor_timeline(tmp_path / "front.mp4", frames=30)
    config = _config(session=str(tmp_path), index_uri=str(manifest), timestamp_fields=("eof_ns",))

    result = run_session(str(tmp_path), config, index_lookups=_lookups(config))

    assert result.status is OverallStatus.INCOMPLETE
    assert result.error is not None
    assert "no requested camera timestamps" in result.error
    assert result.num_measured_sensor_inputs == 0


def test_a_corrupt_file_leaves_the_session_incomplete_without_a_retry(
    tmp_path: pathlib.Path, h264_video: Callable[..., bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that is not a decodable video is a finding, not a transport hiccup."""
    (tmp_path / "front.mp4").write_bytes(h264_video())
    (tmp_path / "rear.mp4").write_bytes(b"not a real video")
    opened: list[str] = []
    real_open = sources.open_sensor

    def _counting(source: str, *args: object, **kwargs: object) -> AbstractContextManager[Any]:
        opened.append(pathlib.Path(source).name)
        return real_open(source, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(session_runner, "open_sensor", _counting)

    result = run_session(str(tmp_path), _config(session=str(tmp_path), attempts=3))

    assert result.status is OverallStatus.INCOMPLETE
    assert result.error is not None
    assert "could not be read as MP4/MOV" in result.error
    assert opened == ["front.mp4", "rear.mp4"]


def test_an_unreadable_file_leaves_the_session_incomplete(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
    unreachable_video: Callable[[pathlib.Path], pathlib.Path],
) -> None:
    """A file the run cannot open says nothing about the data, and nothing is measured."""
    (tmp_path / "front.mp4").write_bytes(h264_video())
    unreachable_video(tmp_path / "rear.mp4")

    result = run_session(str(tmp_path), _config(session=str(tmp_path)))

    assert result.status is OverallStatus.INCOMPLETE
    assert result.error is not None
    assert "Permission denied" in result.error


def test_a_session_missing_a_declared_sensor_is_incomplete(tmp_path: pathlib.Path) -> None:
    """A declared sensor with no file leaves the session INCOMPLETE, so it cannot pass without it."""
    (tmp_path / "rig_meta.json").write_bytes(b"{}")
    (tmp_path / "front.mp4").write_bytes(b"")

    result = run_session(str(tmp_path), _config(session=str(tmp_path)))

    assert result.inputs.unresolved == {"rear": MISSING}
    assert (result.status, result.error) == (OverallStatus.INCOMPLETE, "sensor 'rear': missing")


_SECOND = 1_000_000_000
_GPS_ORIGIN_NS = 9_552_949_023_997


def _two_topic_config(session: str) -> ResolvedDataIntegrityConfig:
    """Two GPS sensors reading two topics of one ``rig.mcap``."""
    sensors = {
        name: {
            "type": "gps",
            "source": "rig",
            "expected_hz": 1.0,
            "container": {"kind": "mcap", "topic": topic},
        }
        for name, topic in (("gps_fix", "/gps/fix"), ("gps_raw", "/gps/raw"))
    }
    return ResolvedDataIntegrityConfig.resolve_data(
        {
            "schema_version": 2,
            "kind": "data-integrity",
            "input": {"sessions": [session]},
            "sources": {"rig": {"glob": ["rig.mcap"]}},
            "sensors": sensors,
            "metrics": {
                f"{name}_timing": {"sensor": name, "metrics": ["timestamp_ordering", "rate"]} for name in sensors
            },
        }
    )


def _write_two_topics(path: pathlib.Path, counts: dict[str, int]) -> None:
    """Write 1 Hz ``foxglove.LocationFix`` fixes on each topic of *counts*, interleaved, into one MCAP."""
    with path.open("wb") as out:
        writer = Writer(out, compression=CompressionType.ZSTD)
        writer.start(library="data-integrity test")
        schema_id = writer.register_schema(
            name="foxglove.LocationFix",
            encoding="protobuf",
            data=location_fix_descriptor_set().SerializeToString(),
        )
        channels = {
            topic: writer.register_channel(schema_id=schema_id, topic=topic, message_encoding="protobuf")
            for topic in counts
        }
        for i in range(max(counts.values())):
            for topic, count in counts.items():
                if i >= count:
                    continue
                log_time = _GPS_ORIGIN_NS + i * _SECOND
                message = LocationFix(latitude=37.4, longitude=-122.26, altitude=150.0)
                message.timestamp.seconds, message.timestamp.nanos = divmod(log_time, _SECOND)
                writer.add_message(
                    channel_id=channels[topic],
                    log_time=log_time,
                    publish_time=log_time,
                    data=message.SerializeToString(),
                )
        writer.finish()  # type: ignore[no-untyped-call]


def test_two_sensors_read_two_topics_of_one_mcap(tmp_path: pathlib.Path) -> None:
    """One file, two sensor inputs, each measured on its own topic."""
    _write_two_topics(tmp_path / "rig.mcap", {"/gps/fix": 20, "/gps/raw": 12})

    result = run_session(str(tmp_path), _two_topic_config(str(tmp_path)))

    assert result.status is OverallStatus.PASS
    assert result.measurements is not None
    assert {name: sensor.num_samples for name, sensor in result.measurements.sensors.items()} == {
        "gps_fix": 20,
        "gps_raw": 12,
    }
    assert set(result.inputs.files.values()) == {str(tmp_path / "rig.mcap")}
