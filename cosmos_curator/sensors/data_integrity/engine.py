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

"""Engine for the data-integrity metrics: measure one session's sensors.

:func:`run_metrics` is the entry point. Given the session's sensors, already opened
by the caller, and a :class:`MetricPlan`, it reads each sensor once on its own clock,
then compares the cross-sensor groups from each sensor's first and last timestamp,
converted to a common clock with the plan's clock mappings. It only measures:
:func:`~.judge.judge` applies a threshold policy afterwards.

There is no URI handling, retrying or scheduling here. The caller opens the sources,
composes the sensors, and decides what to do when a read fails, which is what lets
the same checks run from a CLI, Ray or Airflow. One call is one attempt: any error
reading a sensor propagates.
"""

import math
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import attrs
import numpy as np
from numpy.typing import NDArray

from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.contracts import StreamIndex, TimeAxis, TimestampSource
from cosmos_curator.sensors.data_integrity.instruments import (
    DEFAULT_THRESHOLDS,
    InstrumentSpec,
    MetricContext,
    Thresholds,
)
from cosmos_curator.sensors.data_integrity.metrics import Measurement, SensorBatch
from cosmos_curator.sensors.data_integrity.results import (
    ExpectedHzSource,
    GroupMeasurements,
    NotMeasured,
    Outcome,
    ResolvedConfig,
    SensorBounds,
    SensorMeasurements,
    SessionMeasurements,
    SessionTimestampSource,
    session_timestamp_source,
)

# Reason attached to a rate-dependent check that has no usable expected rate.
REASON_MISSING_HZ = "skipped: no expected rate provided and container header lacks a nominal frame rate"

#: Reason on a cross-sensor check whose streams, all on sensor timestamps, could not be put
#: on one clock: different clocks with no mapping between them, or bounds outside a mapping.
REASON_NO_COMMON_CLOCK = (
    "skipped: the compared sensors share no common clock; declare one clock for them, "
    "or a clock_mapping that covers their recordings"
)

#: What a session was measured on, for the reason on a check that needed sensor times.
#: ``None`` is its own phrase because "no sensor reported a clock" is not a clock.
#: ``SENSOR`` is absent: a session on sensor times that still skips lacked a common
#: clock (:data:`REASON_NO_COMMON_CLOCK`).
_SESSION_SOURCE_PHRASES: dict[SessionTimestampSource | None, str] = {
    SessionTimestampSource.CONTAINER_PTS: "every sensor was measured on container PTS",
    SessionTimestampSource.MIXED: "the sensors disagree on which clock they were measured on",
    None: "no sensor reported a clock",
}

#: Fallback for a caller that has no cause to name, such as a stored row recording no clock.
_UNEXPLAINED_SOURCE_PHRASE = "the session's record does not name a clock that explains it"


def validate_expected_hz(value: float | None) -> float | None:
    """Validate an already-typed expected sample rate at a library boundary.

    The argparse ``type=`` layer only guards the CLIs; this is the value-level
    counterpart so direct callers of the runner / resolver APIs get the same
    fail-fast contract. ``None`` (auto-detect from the container header) is
    allowed; ``0``, negatives, ``NaN``, and ``inf`` are not, since they would feed
    a meaningless cadence into the rate/gap/jitter metrics.
    """
    if value is not None and (not math.isfinite(value) or value <= 0.0):
        msg = f"expected_hz must be a positive finite number or None, got {value!r}"
        raise ValueError(msg)
    return value


def validate_non_negative_int(name: str, value: int) -> int:
    """Validate that an already-typed integer flag (e.g. ``batch_size`` / ``limit``) is non-negative."""
    if value < 0:
        msg = f"{name} must be >= 0, got {value!r}"
        raise ValueError(msg)
    return value


def validate_positive_int(name: str, value: int) -> int:
    """Validate that an already-typed integer count (e.g. ``max_workers``) is at least one."""
    if value < 1:
        msg = f"{name} must be >= 1, got {value!r}"
        raise ValueError(msg)
    return value


def resolve_expected_hz(user_hz: float | None, nominal_hz: float | None) -> ResolvedConfig:
    """Resolve the effective expected sample rate and record its origin.

    Priority: explicit ``user_hz`` > the container's ``nominal_hz`` > unavailable.

    An explicit ``user_hz`` is the authoritative baseline: it states independently
    what the sensor sampling rate was supposed to be, which is the only way to judge
    whether it was right.

    The header value is best-effort and weaker than it looks. It comes from
    libav's ``AVStream.avg_frame_rate``, which is not guaranteed to preserve an
    encoder-declared cadence -- for MP4 it is commonly derived from the
    container's own sample-duration table, the same timing data the checked
    timestamps come from. Judged against such a value, gap and jitter still bite,
    because they measure variation *between* samples: an irregular cadence shows
    up whatever the baseline. The rate check does not, and cannot be relied on to
    catch a uniformly wrong sensor sampling rate, since a stream that ran entirely
    at the wrong speed tends to declare a header rate that matches it. Supply an
    expected rate explicitly whenever that distinction matters.

    A ``nominal_hz`` of ``None`` or ``0`` is ``UNAVAILABLE`` and rate-dependent
    metrics SKIP.

    Raises:
        ValueError: if ``user_hz`` is non-positive or non-finite (see
            :func:`validate_expected_hz`).

    """
    user_hz = validate_expected_hz(user_hz)
    if user_hz is not None:
        return ResolvedConfig(expected_hz=user_hz, expected_hz_source=ExpectedHzSource.USER)
    if not nominal_hz:
        return ResolvedConfig(expected_hz=None, expected_hz_source=ExpectedHzSource.UNAVAILABLE)
    return ResolvedConfig(expected_hz=float(nominal_hz), expected_hz_source=ExpectedHzSource.HEADER)


@attrs.define
class _Extent:
    """Sample count and ``sensor_timestamps_ns`` bounds over every batch."""

    num_samples: int = 0
    start_ns: int | None = None
    end_ns: int | None = None

    def update(self, timestamps_ns: NDArray[np.int64]) -> None:
        if not len(timestamps_ns):
            return
        self.num_samples += len(timestamps_ns)
        low, high = int(timestamps_ns.min()), int(timestamps_ns.max())
        self.start_ns = low if self.start_ns is None else min(self.start_ns, low)
        self.end_ns = high if self.end_ns is None else max(self.end_ns, high)


def reason_without_sensor_timestamps(session_source: SessionTimestampSource | None) -> str:
    """Phrase why a session metric needing sensor times could not run.

    Public because a re-judge has to say the same thing. Nothing about a stored
    never-ran row explains itself -- every metric column on it is null -- so
    ``di-reevaluate`` rebuilds the reason from that row's recorded ``timestamp_source``,
    and rebuilding it here rather than beside the reader is what keeps the two
    invocations describing one session the same way.

    The cause is named rather than elided because the fix differs by cause: a session
    on container PTS needs recorded sensor clocks, while a mixed one has some
    already and is missing the rest. A session on sensor timestamps that still did not
    run lacked a common clock.
    """
    if session_source is SessionTimestampSource.SENSOR:
        return REASON_NO_COMMON_CLOCK
    phrase = _SESSION_SOURCE_PHRASES.get(session_source, _UNEXPLAINED_SOURCE_PHRASE)
    return f"skipped: comparing sensors needs sensor timestamps, but {phrase}"


class _StreamInstrument(Protocol):  # pragma: no cover
    """A per-stream metric: fed every batch, then finalized once."""

    def update(self, batch: SensorBatch) -> None:
        """Fold one sensor-data batch."""
        ...

    def measurement(self) -> Measurement:
        """Finalize the immutable measurement."""
        ...


class _CrossInstrument(Protocol):  # pragma: no cover
    """A cross-sensor metric: fed each finished stream's bounds."""

    def add(self, start_ns: int, end_ns: int) -> None:
        """Fold one stream's first and last sensor timestamp."""
        ...

    def measurement(self) -> Measurement:
        """Finalize the immutable measurement."""
        ...


def _on_common_clock(
    bounds: Sequence[SensorBounds], clock_mappings: Mapping[str, ClockMapping]
) -> tuple[list[SensorBounds], str] | None:
    """Map each stream's bounds through its sensor's clock mapping; ``None`` unless all land on one clock."""
    mapped: list[SensorBounds] = []
    for bound in bounds:
        mapping = None if bound.sensor_name is None else clock_mappings.get(bound.sensor_name)
        if mapping is not None:
            if bound.clock != mapping.source_clock:
                return None
            try:
                start_ns, end_ns = mapping.map(np.array([bound.start_ns, bound.end_ns], dtype=np.int64)).tolist()
            except ValueError:  # outside the mapping's measured support
                return None
            mapped.append(attrs.evolve(bound, start_ns=start_ns, end_ns=end_ns, clock=mapping.target_clock))
        else:
            mapped.append(bound)
    clocks = {bound.clock for bound in mapped}
    if len(clocks) != 1 or None in clocks:
        return None
    (clock,) = clocks
    assert clock is not None
    return mapped, clock


#: Samples per batch when the caller asks for the reader's default.
DEFAULT_BATCH_SIZE = 4096

#: Timestamp fields a video container supplies itself, rather than a sensor clock.
CONTAINER_TIME_FIELDS = frozenset({"dts_ns", "pts_ns", "edited_pts_ns"})


#: The axis field a decoded batch's ``sensor_timestamps_ns`` carries when the sensor has no index.
SENSOR_TIMESTAMP_FIELD = "sensor_timestamp_ns"


class SensorInput(Protocol):  # pragma: no cover
    """What :func:`run_metrics` reads from a sensor; :class:`~cosmos_curator.sensors.sensor.Sensor` is one."""

    @property
    def time_axis(self) -> TimeAxis:
        """The axis batches are delivered on."""
        ...

    @property
    def source_time_axis(self) -> TimeAxis:
        """The axis the source recorded."""
        ...

    @property
    def index(self) -> StreamIndex | None:
        """The stream index, when the sensor has one."""
        ...

    def iter_batches(self, batch_size: int = 1) -> Any:  # noqa: ANN401 -- Sensor's own generator type
        """Yield batches in source order."""
        ...


@attrs.define(frozen=True)
class SensorMetrics:
    """The per-sensor metrics declared for one sensor, and its kind."""

    sensor_type: str
    specs: tuple[InstrumentSpec, ...]
    expected_hz: float | None = None


@attrs.define(frozen=True)
class CrossSensorGroup:
    """Cross-sensor metrics over ``sensors``."""

    name: str
    sensors: tuple[str, ...]
    specs: tuple[InstrumentSpec, ...]


def validate_group_sensors(group: str, sensors: Collection[str], known: Collection[str]) -> None:
    """Refuse a cross-sensor group that is empty or names a sensor not in ``known``.

    Raises:
        ValueError: if ``sensors`` is empty or names an unknown sensor.

    """
    if not sensors:
        msg = f"metric group {group!r} names no sensors"
        raise ValueError(msg)
    unknown = [sensor for sensor in sensors if sensor not in known]
    if unknown:
        msg = f"metric group {group!r} names unknown sensor {unknown[0]!r}"
        raise ValueError(msg)


@attrs.define(frozen=True)
class MetricPlan:
    """Which metrics run on a session: per sensor, then across sensors.

    Raises:
        ValueError: if a group is empty or names a sensor not in ``sensors``, or a
            metric is declared where it cannot run: a cross-sensor one on a sensor,
            or a per-sensor one in a group.

    """

    sensors: Mapping[str, SensorMetrics]
    groups: tuple[CrossSensorGroup, ...] = ()
    thresholds: Thresholds = DEFAULT_THRESHOLDS
    #: By sensor name: how that sensor's clock maps onto the clock its groups compare on.
    clock_mappings: Mapping[str, ClockMapping] = attrs.field(factory=dict)

    def __attrs_post_init__(self) -> None:
        """Refuse an empty group, one naming a sensor the plan does not measure, or a misplaced metric."""
        for name, metrics in self.sensors.items():
            for spec in metrics.specs:
                if spec.cross_sensor:
                    msg = f"sensor {name!r}: {spec.name!r} is a cross-sensor metric; declare it in a group"
                    raise ValueError(msg)
        for group in self.groups:
            validate_group_sensors(group.name, group.sensors, self.sensors)
            for spec in group.specs:
                if not spec.cross_sensor:
                    msg = f"metric group {group.name!r}: {spec.name!r} is a per-sensor metric; declare it on a sensor"
                    raise ValueError(msg)


@attrs.define(frozen=True, auto_exc=True)
class MissingSensorsError(Exception):
    """The plan needs sensors the caller did not supply; nothing was read.

    Attributes:
        missing_by_group: by cross-sensor group name, or by the sensor's own name for its
            per-sensor metrics, the missing sensors that block it, in plan order.

    """

    missing_by_group: Mapping[str, tuple[str, ...]]

    @property
    def missing(self) -> tuple[str, ...]:
        """Every missing sensor, once, in plan order."""
        return tuple(dict.fromkeys(name for names in self.missing_by_group.values() for name in names))

    def __str__(self) -> str:
        """Name the missing sensors."""
        return f"missing sensor input(s): {', '.join(repr(name) for name in self.missing)}"


def _needed(plan: MetricPlan) -> list[str]:
    """Every sensor the plan measures or compares, in plan order."""
    in_groups = {sensor for group in plan.groups for sensor in group.sensors}
    return [name for name, metrics in plan.sensors.items() if metrics.specs or name in in_groups]


def missing_sensors(plan: MetricPlan, names: Collection[str]) -> dict[str, tuple[str, ...]]:
    """Return what :class:`MissingSensorsError` would carry for ``names``; empty when none are missing.

    Pure, with no I/O, so a caller can check before opening anything.
    """
    present = set(names)
    missing: dict[str, tuple[str, ...]] = {
        name: (name,) for name, metrics in plan.sensors.items() if metrics.specs and name not in present
    }
    for group in plan.groups:
        absent = tuple(sensor for sensor in group.sensors if sensor not in present)
        if absent:
            missing[group.name] = absent
    return missing


def _video_facts(index: StreamIndex | None) -> tuple[str | None, bool | None, float | None]:
    """Read ``(codec_name, has_bframes, nominal_hz)`` from an MP4 index; all ``None`` for any other sensor."""
    video = getattr(index, "video", None)
    if video is None:
        return None, None, None
    metadata, frame_index = video.metadata, video.frame_index
    offsets = frame_index.composition_offset_ticks
    nominal_hz = metadata.avg_frame_rate_num / metadata.avg_frame_rate_den if metadata.avg_frame_rate_den else None
    return metadata.codec_name, offsets is not None and bool(np.any(offsets != 0)), nominal_hz


def _require_readable(name: str, specs: Iterable[InstrumentSpec], data_type: type) -> None:
    """Refuse a metric that reads another sensor type's batches.

    Raises:
        TypeError: naming the first such metric.

    """
    for spec in specs:
        if not spec.accepts(data_type):
            msg = (
                f"sensor {name!r}: {spec.name!r} reads {spec.input_type.__name__} batches, "
                f"but the sensor yields {data_type.__name__}"
            )
            raise TypeError(msg)


def _measure_sensor(
    name: str,
    sensor: SensorInput,
    metrics: SensorMetrics,
    *,
    batch_size: int,
    stats: dict[str, float] | None,
) -> SensorMeasurements:
    """Read one sensor once, feeding every per-sensor metric.

    Raises:
        TypeError: on the first batch, if a declared metric cannot read the sensor's data.
        ValueError: if the sensor holds no samples.

    """
    codec_name, has_bframes, nominal_hz = _video_facts(sensor.index)
    resolved = resolve_expected_hz(metrics.expected_hz, nominal_hz)
    context = MetricContext(expected_hz=resolved.expected_hz, has_bframes=has_bframes)
    built: dict[str, _StreamInstrument | None] = {spec.name: spec.build(context) for spec in metrics.specs}
    runnable = [metric for metric in built.values() if metric is not None]
    extent = _Extent()
    t0 = time.perf_counter()
    for batch in sensor.iter_batches(batch_size):
        if not extent.num_samples:
            _require_readable(name, metrics.specs, type(batch))
        extent.update(batch.sensor_timestamps_ns)
        for metric in runnable:
            metric.update(batch)
    if stats is not None:
        stats["read_ms"] = (time.perf_counter() - t0) * 1000
    if extent.start_ns is None or extent.end_ns is None:
        # Otherwise every check skips and the sensor passes.
        msg = f"sensor {name!r} holds no samples"
        raise ValueError(msg)
    outcomes: dict[str, Outcome] = {}
    for spec in metrics.specs:
        instrument = built[spec.name]
        outcomes[spec.name] = NotMeasured(REASON_MISSING_HZ) if instrument is None else instrument.measurement()
    axis = sensor.source_time_axis
    return SensorMeasurements(
        sensor_name=name,
        sensor_type=metrics.sensor_type,
        num_samples=extent.num_samples,
        start_ns=extent.start_ns,
        end_ns=extent.end_ns,
        timestamp_source=(
            TimestampSource.CONTAINER_PTS if axis.field in CONTAINER_TIME_FIELDS else TimestampSource.SENSOR
        ),
        time_axis=axis,
        expected_hz=resolved.expected_hz,
        expected_hz_source=resolved.expected_hz_source,
        outcomes=outcomes,
        codec_name=codec_name,
        has_bframes=has_bframes,
    )


def _measure_group(
    group: CrossSensorGroup,
    sensors: Mapping[str, SensorMeasurements],
    clock_mappings: Mapping[str, ClockMapping],
) -> tuple[GroupMeasurements, list[SensorBounds] | None]:
    """Compare one group's sensors from their bounds; also return the bounds on the common clock, if any."""
    bounds = [
        SensorBounds(
            start_ns=sensors[name].start_ns,
            end_ns=sensors[name].end_ns,
            timestamp_source=sensors[name].timestamp_source,
            clock=sensors[name].clock,
            sensor_name=name,
        )
        for name in group.sensors
    ]
    session_source = session_timestamp_source(bound.timestamp_source for bound in bounds)
    common = _on_common_clock(bounds, clock_mappings) if session_source is SessionTimestampSource.SENSOR else None
    outcomes: dict[str, Outcome] = {}
    for spec in group.specs:
        if spec.requires_sensor_timestamps and common is None:
            outcomes[spec.name] = NotMeasured(reason_without_sensor_timestamps(session_source))
            continue
        metric: _CrossInstrument = spec.build(MetricContext())
        for bound in bounds if common is None else common[0]:
            metric.add(bound.start_ns, bound.end_ns)
        outcomes[spec.name] = metric.measurement()
    measured = GroupMeasurements(
        name=group.name,
        sensors=group.sensors,
        timestamp_source=session_source,
        clock=None if common is None else common[1],
        outcomes=outcomes,
    )
    return measured, None if common is None else common[0]


def _require_inputs(sensors: Mapping[str, SensorInput], plan: MetricPlan) -> list[str]:
    """Return the sensors to read, in plan order, after refusing a missing or clock-mapped one."""
    missing = missing_sensors(plan, sensors)
    if missing:
        raise MissingSensorsError(missing)
    needed = _needed(plan)
    for name in needed:
        if sensors[name].time_axis != sensors[name].source_time_axis:
            msg = (
                f"sensor {name!r} is clock-mapped; pass it unmapped and declare its clock_mapping "
                "in the plan, so checks run on its own clock and the mapping is applied once"
            )
            raise ValueError(msg)
        axis = sensors[name].source_time_axis
        if sensors[name].index is None and axis.field != SENSOR_TIMESTAMP_FIELD:
            # Checks read each batch's sensor_timestamps_ns, which only an indexed
            # sensor delivers on an arbitrary axis field.
            msg = f"sensor {name!r} has no index, so it must be timed on {SENSOR_TIMESTAMP_FIELD!r}, not {axis.field!r}"
            raise ValueError(msg)
    return needed


def run_metrics(  # noqa: PLR0913 -- the sensors, the plan, and one keyword per optional hook
    sensors: Mapping[str, SensorInput],
    plan: MetricPlan,
    *,
    batch_size: int = 0,
    max_workers: int = 1,
    on_sensor_start: Callable[[int, int, str], None] | None = None,
    on_sensor_done: Callable[[int, int, SensorMeasurements], None] | None = None,
    stats: dict[str, dict[str, float]] | None = None,
) -> SessionMeasurements:
    """Measure one session: each needed sensor once, then every cross-sensor group.

    One call is one attempt. Odd timestamps are measured; any error reading a sensor
    propagates, and the caller decides whether to retry. Sensors the plan does not use
    are ignored.

    Args:
        sensors: by plan name, sensors opened by the caller and not clock-mapped:
            checks run on each sensor's own clock, and only the bounds are mapped.
        plan: which metrics run, and the clock mappings between sensors.
        batch_size: samples per batch; ``0`` takes :data:`DEFAULT_BATCH_SIZE`.
        max_workers: sensors read at once; above 1 the hooks run on worker threads.
        on_sensor_start: called with ``(index, total, sensor_name)`` before each sensor.
        on_sensor_done: called with ``(index, total, measurements)`` after each sensor.
        stats: optional out-parameter of read timings, by sensor name.

    Raises:
        MissingSensorsError: before reading anything, if the plan needs a sensor not in ``sensors``.
        ValueError: before reading anything, if a sensor is already clock-mapped, or
            ``batch_size`` / ``max_workers`` is invalid; or if a sensor holds no samples.
        TypeError: on a sensor's first batch, if a declared metric cannot read its data.

    """
    workers = validate_positive_int("max_workers", max_workers)
    size = validate_non_negative_int("batch_size", batch_size) or DEFAULT_BATCH_SIZE
    needed = _require_inputs(sensors, plan)
    total = len(needed)

    def _measure(numbered: tuple[int, str]) -> SensorMeasurements:
        index, name = numbered
        if on_sensor_start is not None:
            on_sensor_start(index, total, name)
        sensor_stats: dict[str, float] | None = None if stats is None else {}
        measured = _measure_sensor(name, sensors[name], plan.sensors[name], batch_size=size, stats=sensor_stats)
        if stats is not None and sensor_stats is not None:
            stats[name] = sensor_stats
        if on_sensor_done is not None:
            on_sensor_done(index, total, measured)
        return measured

    work = list(enumerate(needed, start=1))
    if workers == 1:
        measured = [_measure(item) for item in work]
    else:
        # Threads: the time goes to network waits and decoding, both of which release the GIL.
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="di-sensor") as pool:
            measured = list(pool.map(_measure, work))
    by_name = {sensor.sensor_name: sensor for sensor in measured}
    groups: dict[str, GroupMeasurements] = {}
    for group in plan.groups:
        groups[group.name], compared = _measure_group(group, by_name, plan.clock_mappings)
        for bound in compared or ():
            assert bound.sensor_name is not None
            by_name[bound.sensor_name] = attrs.evolve(
                by_name[bound.sensor_name],
                compared_clock=bound.clock,
                compared_start_ns=bound.start_ns,
                compared_end_ns=bound.end_ns,
            )
    return SessionMeasurements(sensors=by_name, groups=groups)
