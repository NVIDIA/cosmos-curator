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

"""What a data-integrity run *found*: the vocabulary every other module speaks.

:func:`~.engine.run_metrics` returns :class:`SessionMeasurements`: one
:class:`SensorMeasurements` per sensor and one :class:`GroupMeasurements` per
cross-sensor group, each holding a :data:`Outcome` per metric. :func:`~.judge.judge`
turns those into :class:`~.evaluation.EvaluationResult` s under a threshold policy.

Deliberately a leaf: it imports the kernel and nothing else in this package. The
engine, the reports and the store all produce or consume these types, so anything
they share belongs here rather than in whichever of them happened to define it
first -- otherwise the store ends up importing the CLI to learn what a verdict is.
"""

import enum
from collections.abc import Iterable, Mapping
from typing import Any

import attrs

from cosmos_curator.sensors.contracts import TimeAxis, TimestampSource
from cosmos_curator.sensors.data_integrity.evaluation import EvaluationResult, EvaluationStatus
from cosmos_curator.sensors.data_integrity.metrics import Measurement

#: What kind of sensor a sensor input is, as carried on :attr:`SensorMeasurements.sensor_type`.
SENSOR_TYPE_CAMERA = "camera"
SENSOR_TYPE_GPS = "gps"


class OverallStatus(enum.Enum):
    """Rolled-up verdict for a sensor or a session.

    ``INCOMPLETE`` means something the plan needs was not measured: a sensor had no
    file, or two, or could not be read. It outranks ``FAIL``, because a ``FAIL`` can be
    re-judged under a new policy while an unmeasured sensor can only be read again.
    """

    PASS = "PASS"  # noqa: S105
    FAIL = "FAIL"
    INCOMPLETE = "INCOMPLETE"


class ExpectedHzSource(enum.Enum):
    """Origin of the effective expected sample rate used by rate-dependent metrics.

    Variants, in fallback priority:

    * ``USER`` -- an expected rate supplied by the caller; the authoritative baseline.
    * ``HEADER`` -- the video's average frame rate from its stream index; best-effort
      only, and not a sound basis for the rate check (see :func:`resolve_expected_hz`).
    * ``UNAVAILABLE`` -- neither is usable; rate-dependent metrics SKIP.

    Reported alongside the rate itself so a reader can tell which of those three
    situations produced a given verdict.
    """

    USER = "user"
    HEADER = "header"
    UNAVAILABLE = "unavailable"


class SessionTimestampSource(enum.Enum):
    """Which clock a whole session was measured on, rolled up from its streams.

    Distinct from :class:`~cosmos_curator.sensors.contracts.TimestampSource`
    because the two answer different questions: a sensor has one clock, a session has
    one per camera. Rolling twelve of those into one value needs a third variant that
    a single stream could never take.

    Variants:

    * ``SENSOR`` -- every contributing stream reported real sensor times. The only
      value on which a cross-sensor comparison means anything.
    * ``CONTAINER_PTS`` -- no stream reported sensor times. Every one was measured on a
      clock the container supplied, either presentation or decode timestamps. Both have
      the same defect; the per-stream rows record which one each stream used.
    * ``MIXED`` -- the streams disagree. Not a lesser ``SENSOR``: comparing a rig's
      real sensor times against another camera's synthesized grid produces a spread
      that is an artifact of the mux, which is the same defect as ``CONTAINER_PTS``
      and is why both skip.

    See :func:`session_timestamp_source` for the roll-up, and
    ``docs/curator/design/data-integrity-metrics.md`` for why it gates the
    session-grain metrics at all.
    """

    SENSOR = "sensor"
    CONTAINER_PTS = "container_pts"
    MIXED = "mixed"


def session_timestamp_source(sources: Iterable[TimestampSource]) -> SessionTimestampSource | None:
    """Roll each contributing stream's clock into the session's own.

    The single home of the all-or-nothing rule. Two callers need this answer -- the
    engine, to decide whether a session-grain metric may run, and the store, to fill
    ``session.lance.timestamp_source`` -- and two implementations of it could disagree
    about the same session, which is exactly the drift a shared helper exists to stop.

    Args:
        sources: one clock per *contributing* stream. A stream that produced no
            bounds contributes nothing to judge and so belongs to neither answer;
            filtering it out is the caller's, since only the caller knows which
            streams it expected.

    Returns:
        The shared clock, ``MIXED`` when the streams disagree, or ``None`` when
        nothing contributed at all -- an unlisted or empty session, which has no
        clock rather than a bad one.

    """
    distinct = set(sources)
    if not distinct:
        return None
    if distinct == {TimestampSource.SENSOR}:
        return SessionTimestampSource.SENSOR
    # Test for the absence of SENSOR rather than listing the container clocks, so a
    # session read partly from an index and partly from files is not reported as MIXED.
    if TimestampSource.SENSOR not in distinct:
        return SessionTimestampSource.CONTAINER_PTS
    return SessionTimestampSource.MIXED


@attrs.define(frozen=True)
class SensorBounds:
    """One sensor's recording bounds and the clock they were measured on.

    What a cross-sensor group compares. The clock travels attached to the bounds rather
    than alongside them in a second sequence, so a session's cameras cannot end up
    labelled with each other's provenance.

    Attributes:
        start_ns: first timestamp, in nanoseconds.
        end_ns: last timestamp, in nanoseconds.
        timestamp_source: which kind of timestamps the two above are. A cross-sensor
            comparison needs sensor timestamps on every stream.
        clock: the named clock the two above are on; ``None`` when unknown.
        sensor_name: the declared sensor the stream was read as, which picks its clock mapping.

    """

    start_ns: int
    end_ns: int
    timestamp_source: TimestampSource
    clock: str | None = None
    sensor_name: str | None = None


@attrs.define(frozen=True)
class ResolvedConfig:
    """Effective expected rate resolved from user args + sensor metadata.

    ``expected_hz`` is ``None`` iff ``expected_hz_source`` is ``UNAVAILABLE``; the
    invariant is enforced by :func:`~.engine.resolve_expected_hz`.
    """

    expected_hz: float | None
    expected_hz_source: ExpectedHzSource


@attrs.define(frozen=True)
class NotMeasured:
    """A metric that did not run, and why: no expected rate, no shared sensor clock, ..."""

    reason: str


#: What one metric produced: a measurement, or why there is none.
type Outcome = Measurement | NotMeasured


@attrs.define(frozen=True)
class SensorMeasurements:
    """What one sensor input measured, on its own clock.

    Attributes:
        sensor_name: the plan's name for the sensor.
        sensor_type: :data:`SENSOR_TYPE_CAMERA` or :data:`SENSOR_TYPE_GPS`, from the plan.
        num_samples: samples read.
        start_ns / end_ns: first and last sample, on :attr:`time_axis`, as recorded.
        timestamp_source: whether the samples carry sensor or container timestamps.
        time_axis: the field and clock the samples were read on (the sensor's source axis).
        expected_hz / expected_hz_source: the rate the rate-dependent metrics used, and its origin.
        codec_name / has_bframes: video facts, ``None`` for a sensor that is not video.
        compared_clock / compared_start_ns / compared_end_ns: the bounds cross-sensor
            metrics compared, after the plan's clock mapping; ``None`` outside such a group
            or when they could not be put on one clock.
        outcomes: one outcome per per-sensor metric, in plan order.

    """

    sensor_name: str
    sensor_type: str
    num_samples: int
    start_ns: int
    end_ns: int
    timestamp_source: TimestampSource
    time_axis: TimeAxis
    expected_hz: float | None
    expected_hz_source: ExpectedHzSource
    outcomes: Mapping[str, Outcome]
    codec_name: str | None = None
    has_bframes: bool | None = None
    compared_clock: str | None = None
    compared_start_ns: int | None = None
    compared_end_ns: int | None = None

    @property
    def clock(self) -> str:
        """The clock :attr:`start_ns` and :attr:`end_ns` are on."""
        return self.time_axis.clock


@attrs.define(frozen=True)
class GroupMeasurements:
    """What one cross-sensor group measured.

    Attributes:
        name: the plan's group name.
        sensors: the sensors compared, in plan order.
        timestamp_source: the sensors' clocks rolled up; see :func:`session_timestamp_source`.
        clock: the common clock the bounds were compared on, or ``None`` when there was none.
        outcomes: one outcome per cross-sensor metric, in plan order.

    """

    name: str
    sensors: tuple[str, ...]
    timestamp_source: SessionTimestampSource | None
    clock: str | None
    outcomes: Mapping[str, Outcome]


@attrs.define(frozen=True)
class SessionMeasurements:
    """Everything :func:`~.engine.run_metrics` measured for one session, by sensor and by group."""

    sensors: Mapping[str, SensorMeasurements]
    groups: Mapping[str, GroupMeasurements] = attrs.field(factory=dict)

    @property
    def timestamp_source(self) -> SessionTimestampSource | None:
        """Roll up the clocks of the sensors the groups compared, or of every sensor when there are no groups."""
        compared = {name for group in self.groups.values() for name in group.sensors}
        return session_timestamp_source(
            sensor.timestamp_source for name, sensor in self.sensors.items() if not compared or name in compared
        )


@attrs.define(frozen=True)
class SessionJudgment:
    """Verdicts for one session: per sensor, then per cross-sensor group, each by metric name."""

    sensors: Mapping[str, Mapping[str, EvaluationResult[Any]]]
    groups: Mapping[str, Mapping[str, EvaluationResult[Any]]] = attrs.field(factory=dict)

    @property
    def status(self) -> OverallStatus:
        """``FAIL`` if any metric failed, else ``PASS``; SKIPPED never fails a session."""
        verdicts = [v for by_metric in (*self.sensors.values(), *self.groups.values()) for v in by_metric.values()]
        return OverallStatus.FAIL if any(v.status is EvaluationStatus.FAIL for v in verdicts) else OverallStatus.PASS


def sensor_status(verdicts: Iterable[EvaluationResult[Any]]) -> OverallStatus:
    """Roll one sensor's verdicts up: ``FAIL`` if any failed, else ``PASS``."""
    return OverallStatus.FAIL if any(v.status is EvaluationStatus.FAIL for v in verdicts) else OverallStatus.PASS
