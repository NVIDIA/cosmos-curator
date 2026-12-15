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

"""Run the declared data-integrity metrics over one session.

:func:`plan_session` lists a session and resolves each declared sensor to exactly one
file: no match is *missing*, two or more *ambiguous*. :func:`measure_session` opens the
resolved files as sensors and hands them to the kernel's
:func:`~cosmos_curator.sensors.data_integrity.engine.run_metrics`. One call of that is
one attempt, so retrying lives here: a transient transport error reopens every source
and measures the session again, up to ``execution.session_attempts`` times. A session
that cannot be measured through, because a sensor is unresolved or a read keeps
failing, is reported INCOMPLETE with the reason. :func:`run_session` ties the two
together for ``di``; the pipeline plans and measures separately so a listing failure
becomes a row.
"""

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from typing import BinaryIO

import attrs
from loguru import logger

from cosmos_curator.next.recipes.data_integrity.cli_support import cancellable_reader, raise_if_interrupted
from cosmos_curator.next.recipes.data_integrity.config import McapContainerConfig, ResolvedDataIntegrityConfig
from cosmos_curator.next.recipes.data_integrity.discovery import (
    list_session_files,
    listing_suffixes,
    match_source,
    session_has_files,
)
from cosmos_curator.next.recipes.data_integrity.sources import open_sensor
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.sensors.data_integrity.engine import missing_sensors, run_metrics, validate_positive_int
from cosmos_curator.sensors.data_integrity.identity import SELECTOR_MCAP_TOPIC, SELECTOR_VIDEO_STREAM
from cosmos_curator.sensors.data_integrity.instruments import judge_metric
from cosmos_curator.sensors.data_integrity.judge import judge
from cosmos_curator.sensors.data_integrity.results import (
    OverallStatus,
    SensorMeasurements,
    SessionJudgment,
    SessionMeasurements,
    sensor_status,
)

#: Why a declared sensor has no input: its source matched no file, or more than one.
MISSING = "missing"
AMBIGUOUS = "ambiguous"


@attrs.define(frozen=True)
class SessionInputs:
    """One session's files, resolved per declared sensor.

    Attributes:
        files: by sensor name, the one file its source matched.
        unresolved: by sensor name, why it has no file: :data:`MISSING` or :data:`AMBIGUOUS`.
        empty: whether the session held no files at all, which reads as a wrong path
            rather than as every sensor missing.

    """

    files: Mapping[str, str]
    unresolved: Mapping[str, str] = attrs.field(factory=dict)
    empty: bool = False


@attrs.define(frozen=True)
class SessionResult:
    """What one session run found.

    Attributes:
        session_path: the session measured.
        inputs: its resolved files.
        num_expected_sensor_inputs: how many sensors the plan needs.
        measurements: what was measured, or ``None`` when the session was not measured through.
        judgment: the verdicts under the config's thresholds, alongside ``measurements``.
        error: why ``measurements`` is ``None``.

    """

    session_path: str
    inputs: SessionInputs
    num_expected_sensor_inputs: int
    measurements: SessionMeasurements | None = None
    judgment: SessionJudgment | None = None
    error: str | None = None

    @property
    def status(self) -> OverallStatus:
        """``INCOMPLETE`` unless every needed sensor was measured, else the judgment's verdict."""
        if self.judgment is None:
            return OverallStatus.INCOMPLETE
        return self.judgment.status

    @property
    def num_measured_sensor_inputs(self) -> int:
        """How many sensors were measured: all or none, since any read error stops the session."""
        return 0 if self.measurements is None else len(self.measurements.sensors)


def sensor_selector(config: ResolvedDataIntegrityConfig, sensor_name: str) -> tuple[str, str]:
    """Name which stream inside its file a sensor reads: its MCAP topic, or the MP4's first video track."""
    container = config.sensors[sensor_name].container
    if isinstance(container, McapContainerConfig):
        return SELECTOR_MCAP_TOPIC, container.topic
    return SELECTOR_VIDEO_STREAM, "0"


def plan_session(
    session_path: str,
    config: ResolvedDataIntegrityConfig,
    *,
    endpoint_url: str | None = None,
    nested: Sequence[str] = (),
) -> SessionInputs:
    """List one session and resolve every declared sensor to the one file its source matches.

    ``nested`` names other sessions of the run that lie under this one; their files are
    theirs, and left out of this session's listing so no file is measured twice.

    Raises:
        FileNotFoundError: if a local session is not a directory.
        ValueError: if the session is on ``az://``, which is not supported.

    """
    if session_path.startswith("az://"):
        msg = f"data-integrity reads local paths and s3:// only; az:// is not supported: {session_path!r}"
        raise ValueError(msg)
    execution = config.execution
    suffixes = listing_suffixes(config.sources.values())
    files = list_session_files(
        session_path,
        suffixes=suffixes,
        s3_profile_name=execution.s3_profile_name,
        endpoint_url=endpoint_url,
    )
    if nested:
        prefixes = tuple(f"{child.rstrip('/')}/" for child in nested)
        files = [file for file in files if not file.startswith(prefixes)]
    # A wrong session path reads as empty, not as every sensor missing. A suffix-filtered
    # listing cannot tell, so an empty one is checked for any file at all.
    if not files and (
        suffixes is None
        or not session_has_files(
            session_path,
            s3_profile_name=execution.s3_profile_name,
            endpoint_url=endpoint_url,
        )
    ):
        return SessionInputs(files={}, empty=True)
    resolved: dict[str, str] = {}
    unresolved: dict[str, str] = {}
    for name, sensor in config.sensors.items():
        matched = match_source(files, session_path, config.sources[sensor.source])
        if len(matched) == 1:
            resolved[name] = matched[0]
        else:
            unresolved[name] = MISSING if not matched else AMBIGUOUS
            if matched:
                logger.warning("sensor {!r} matched {} files under {}: {}", name, len(matched), session_path, matched)
    return SessionInputs(files=resolved, unresolved=unresolved)


def describe_unresolved(inputs: SessionInputs) -> str:
    """Phrase why a session could not be measured from its inputs."""
    if inputs.empty:
        return "the session holds no files"
    return "; ".join(f"sensor {name!r}: {reason}" for name, reason in inputs.unresolved.items())


#: Exception class names, matched anywhere in the raised exception's class hierarchy,
#: that mean "the transport hiccuped" rather than "this stream is bad".
#:
#: Named rather than imported because the types live in botocore, urllib3 and
#: http.client, and this module should not import a transport stack to describe one.
#: Matching the hierarchy (not just the concrete class) is what makes the short list
#: sufficient: ``ConnectionResetError`` arrives via ``ConnectionError``, and a socket
#: stall via ``TimeoutError``.
#:
#: Bare ``OSError`` is deliberately absent even though Ray's own list carries it (see
#: ``next/core/ray_runtime.py``): Ray matches a formatted string and so cannot see the
#: hierarchy, while here it would drag in every deterministic filesystem failure --
#: ``FileNotFoundError``, ``PermissionError`` -- and spend the whole retry budget
#: re-confirming that a path is still missing. ``botocore.exceptions.ClientError`` is
#: absent for the same reason: it is the base of every AWS HTTP response, 4xx included.
_TRANSIENT_TRANSPORT_ERRORS = frozenset(
    {
        "ConnectionError",
        "TimeoutError",
        "EndpointConnectionError",
        "ReadTimeoutError",
        "ConnectionClosedError",
        "IncompleteRead",
    }
)
_RETRY_BACKOFF_FACTOR = 2.0
_RETRY_MAX_WAIT_S = 8.0


def _is_transient_transport_error(exc: BaseException) -> bool:
    """Report whether ``exc`` names a transport failure worth another attempt."""
    return any(cls.__name__ in _TRANSIENT_TRANSPORT_ERRORS for cls in type(exc).__mro__)


def _retry_wait(attempt: int, max_attempts: int, exc: BaseException, cancel: threading.Event | None) -> bool:
    """Wait out the backoff before another attempt; ``False`` when ``exc`` is not worth one.

    Raises:
        KeyboardInterrupt: if *cancel* is set before or during the wait.

    """
    # An abort is not a diagnosis, and must never buy the read another attempt.
    raise_if_interrupted(cancel)
    if attempt >= max_attempts or not _is_transient_transport_error(exc):
        return False
    wait_s = min(_RETRY_BACKOFF_FACTOR**attempt, _RETRY_MAX_WAIT_S)
    logger.warning(
        "data-integrity attempt {}/{} hit a transport error ({}); retrying in {}s", attempt, max_attempts, exc, wait_s
    )
    if cancel is None:
        time.sleep(wait_s)
    else:
        cancel.wait(wait_s)
    raise_if_interrupted(cancel)
    return True


def _stream_wrapper(
    make_stream_wrapper: Callable[[int, int, str], Callable[[BinaryIO], BinaryIO]] | None,
    index: int,
    total: int,
    source: str,
    cancel: threading.Event | None,
) -> Callable[[BinaryIO], BinaryIO] | None:
    """Compose the caller's stream wrapper, if any, with cancellation outermost."""
    # The caller's factory may issue a HEAD per input, so stop before and after it.
    raise_if_interrupted(cancel)
    caller_wrapper = make_stream_wrapper(index, total, source) if make_stream_wrapper is not None else None
    raise_if_interrupted(cancel)
    if cancel is None:
        return caller_wrapper
    return lambda stream: cancellable_reader(caller_wrapper(stream) if caller_wrapper is not None else stream, cancel)


def measure_session(  # noqa: PLR0913 -- the session, its inputs, and one keyword per optional hook
    session_path: str,
    inputs: SessionInputs,
    config: ResolvedDataIntegrityConfig,
    *,
    endpoint_url: str | None = None,
    index_lookups: Mapping[str, Mp4IndexLookup] | None = None,
    max_workers: int = 1,
    cancel: threading.Event | None = None,
    on_sensor_start: Callable[[int, int, str], None] | None = None,
    on_sensor_done: Callable[[int, int, str, OverallStatus], None] | None = None,
    make_stream_wrapper: Callable[[int, int, str], Callable[[BinaryIO], BinaryIO]] | None = None,
    stats: dict[str, dict[str, float]] | None = None,
) -> SessionResult:
    """Measure a planned session through the kernel, retrying it whole on a transient transport error.

    Args:
        session_path: the session the inputs were planned from.
        inputs: its resolved files, from :func:`plan_session`.
        config: the resolved config.
        endpoint_url: S3 endpoint override, already resolved.
        index_lookups: opened mp4-index manifests, by ``container.index_uri``.
        max_workers: sensors read at once; above 1 the hooks run on worker threads.
        cancel: optional event that stops the session; the run then raises ``KeyboardInterrupt``.
        on_sensor_start: optional hook called with ``(index, total, source)`` before each sensor is read.
        on_sensor_done: optional hook called with ``(index, total, source, status)`` after each sensor.
        make_stream_wrapper: optional factory of a per-file byte-stream wrapper.
        stats: optional out-parameter of read timings, by sensor name.

    Returns:
        The session's measurements and verdicts, or an INCOMPLETE result saying why there are none.

    Raises:
        KeyboardInterrupt: on cancellation.

    """
    plan = config.metric_plan()
    result = SessionResult(session_path=session_path, inputs=inputs, num_expected_sensor_inputs=len(config.sensors))
    missing = missing_sensors(plan, inputs.files)
    if inputs.empty or missing:
        return attrs.evolve(result, error=describe_unresolved(inputs))
    max_attempts = validate_positive_int("session_attempts", config.execution.session_attempts)
    names = list(inputs.files)
    total = len(names)

    def _start(index: int, count: int, name: str) -> None:
        raise_if_interrupted(cancel)
        if on_sensor_start is not None:
            on_sensor_start(index, count, inputs.files[name])

    def _done(index: int, count: int, measured: SensorMeasurements) -> None:
        # libav can swallow an abort and finish a truncated source; that verdict is not reportable.
        raise_if_interrupted(cancel)
        if on_sensor_done is not None:
            verdicts = (judge_metric(m, o, plan.thresholds) for m, o in measured.outcomes.items())
            on_sensor_done(index, count, inputs.files[measured.sensor_name], sensor_status(verdicts))

    def _attempt() -> SessionMeasurements:
        with ExitStack() as opened:
            sensors = {
                name: opened.enter_context(
                    open_sensor(
                        inputs.files[name],
                        config.sensors[name],
                        clock=config.sensor_clock(name),
                        s3_profile_name=config.execution.s3_profile_name,
                        endpoint_url=endpoint_url,
                        index_lookups=index_lookups,
                        stream_wrapper=_stream_wrapper(make_stream_wrapper, index, total, inputs.files[name], cancel),
                    )
                )
                for index, name in enumerate(names, start=1)
            }
            return run_metrics(
                sensors,
                plan,
                batch_size=config.checks.batch_size,
                max_workers=max_workers,
                on_sensor_start=_start,
                on_sensor_done=_done,
                stats=stats,
            )

    attempt = 1
    while True:
        try:
            measured = _attempt()
        # Wide on purpose: whatever stopped the read, the session was not measured through.
        except Exception as exc:  # noqa: BLE001 - classified by _retry_wait
            if _retry_wait(attempt, max_attempts, exc, cancel):
                attempt += 1
                continue
            logger.opt(exception=True).debug("data-integrity run failed for {}", session_path)
            return attrs.evolve(result, error=str(exc) or type(exc).__name__)
        raise_if_interrupted(cancel)
        return attrs.evolve(result, measurements=measured, judgment=judge(measured, plan.thresholds))


def run_session(  # noqa: PLR0913
    session_path: str,
    config: ResolvedDataIntegrityConfig,
    *,
    endpoint_url: str | None = None,
    index_lookups: Mapping[str, Mp4IndexLookup] | None = None,
    cancel: threading.Event | None = None,
    on_sensor_start: Callable[[int, int, str], None] | None = None,
    on_sensor_done: Callable[[int, int, str, OverallStatus], None] | None = None,
    make_stream_wrapper: Callable[[int, int, str], Callable[[BinaryIO], BinaryIO]] | None = None,
    stats: dict[str, dict[str, float]] | None = None,
) -> SessionResult:
    """Plan one session and measure it, ``execution.stream_concurrency`` sensors at a time.

    See :func:`measure_session` for the arguments.

    Raises:
        KeyboardInterrupt: on cancellation.

    """
    inputs = plan_session(session_path, config, endpoint_url=endpoint_url)
    return measure_session(
        session_path,
        inputs,
        config,
        endpoint_url=endpoint_url,
        index_lookups=index_lookups,
        max_workers=config.execution.stream_concurrency,
        cancel=cancel,
        on_sensor_start=on_sensor_start,
        on_sensor_done=on_sensor_done,
        make_stream_wrapper=make_stream_wrapper,
        stats=stats,
    )
