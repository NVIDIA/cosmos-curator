# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SensorGroup: top-level coordinator for aligned multi-sensor sampling."""

from collections.abc import Generator, Iterator, Mapping
from typing import Protocol

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.aligned_frame import AlignedFrame
from cosmos_curator.sensors.data.sensor_data import SensorData
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.sensors.sampling.spec import SamplingSpec


class _SampleableSensor(Protocol):
    @property
    def time_axis(self) -> TimeAxis: ...

    @property
    def start_ns(self) -> int: ...

    @property
    def end_ns(self) -> int: ...

    def supports_sampling_policy(self, policy: object) -> bool: ...

    def sample(self, spec: SamplingSpec, *, policy: object) -> Iterator[SensorData]: ...


def _advance_one_sensor(
    sensor_id: str,
    generator: Iterator[SensorData],
    align_timestamps_ns: npt.NDArray[np.int64],
    clock: str,
) -> SensorData:
    """Advance one sensor by a window and return its payload, or raise the window's failure.

    Kept separate from the frame loop so that a failure raises before the next
    sensor's generator is touched. That is what makes "first configured failure"
    deterministic rather than a race between sensors.

    Only an empty batch is judged here, because it is the one failure the group
    can see and ``AlignedFrame`` cannot distinguish: an empty payload would reach
    its validator as a length mismatch, indistinguishable from a broken sensor.
    Every other structural defect is left to ``AlignedFrame``, whose ``ValueError``
    is the right outcome for a sensor that returned something no recording could
    produce.
    """
    try:
        data = next(generator)
    except AlignmentError as error:
        # Attribute the failure to the configured id unconditionally, so
        # sensor_id is always a key into the group's sensors rather than
        # sometimes a key and sometimes a label. Re-raise the same object to keep
        # the original traceback.
        error.sensor_id = sensor_id
        # Preserve a sampler's narrower failure timeline when one is available.
        if error.align_timestamps_ns is None:
            error.align_timestamps_ns = align_timestamps_ns
        raise

    if data.clock != clock:
        msg = f"sensor {sensor_id!r} returned batch clock {data.clock!r}, expected {clock!r}"
        raise ValueError(msg)
    returned_ns = data.align_timestamps_ns
    if len(returned_ns) == 0 and len(align_timestamps_ns) > 0:
        # Unbind the payload before raising. This frame lands in the error's
        # traceback, and a caller holding the error would otherwise keep a
        # decoded batch alive with it.
        del data
        raise AlignmentError(
            AlignmentFailureReason.EMPTY_BATCH,
            f"no rows for the {len(align_timestamps_ns)} timestamps this window requested",
            sensor_id=sensor_id,
            align_timestamps_ns=align_timestamps_ns,
        )
    return data


class SensorGroup:
    """Sample named sensors on a shared reference grid with explicit per-sensor policies.

    Every sensor must declare the same clock; callers apply clock mappings before
    composition. Matching labels alone do not establish physical synchronization.
    Bounds cover the union of sensors, not their common coverage.

    Each window yields a complete AlignedFrame or fails. AlignmentError identifies
    the first configured sensor that cannot serve the window; malformed outputs
    raise ValueError. A failed window terminates iteration. Empty reference windows
    yield empty aligned frames. Consume lazy camera frames before advancing.
    """

    def __init__(self, sensors: dict[str, _SampleableSensor]) -> None:
        """Initialise with a non-empty mapping of named sensors.

        Args:
            sensors: named sensors; must contain at least one entry.

        Raises:
            ValueError: if ``sensors`` is empty or declares different clocks.

        """
        if not sensors:
            msg = "sensors must be non-empty"
            raise ValueError(msg)
        if len({sensor.time_axis.clock for sensor in sensors.values()}) != 1:
            msg = "sensor group requires one declared clock; apply clock mappings before grouping"
            raise ValueError(msg)
        self._sensors = dict(sensors)

    @property
    def start_ns(self) -> int:
        """Minimum ``start_ns`` across all sensors."""
        return min(s.start_ns for s in self._sensors.values())

    @property
    def end_ns(self) -> int:
        """Maximum ``end_ns`` across all sensors."""
        return max(s.end_ns for s in self._sensors.values())

    def _validate_policies(self, policies: Mapping[str, object]) -> dict[str, object]:
        """Validate and return a concrete policy mapping for every sensor."""
        expected = set(self._sensors)
        provided = set(policies)
        errors: list[str] = []

        missing = sorted(expected - provided)
        if missing:
            errors.append(f"missing policy ids: {missing}")

        unknown = sorted(provided - expected)
        if unknown:
            errors.append(f"unknown policy ids: {unknown}")

        for sensor_id in sorted(expected & provided):
            policy = policies[sensor_id]
            if policy is None:
                errors.append(f"policy for {sensor_id!r} must be a concrete policy, got None")
                continue
            supports_policy = getattr(self._sensors[sensor_id], "supports_sampling_policy", None)
            if not callable(supports_policy) or not supports_policy(policy):
                errors.append(
                    f"unsupported policy type for {sensor_id!r}: {type(policy).__name__}",
                )

        if errors:
            msg = "; ".join(errors)
            raise ValueError(msg)

        return {sensor_id: policies[sensor_id] for sensor_id in self._sensors}

    def sample(self, spec: SamplingSpec, *, policies: Mapping[str, object]) -> Generator[AlignedFrame]:
        """Yield one complete aligned frame per window, closing all iterators on exit.

        Validate every policy before advancing a sensor. Preserve the original
        failure if cleanup also fails; surface cleanup failures after normal completion.
        """
        policies_by_id = self._validate_policies(policies)
        # ``sample()`` is a generator function, so this acquires nothing and cannot
        # fail — the bodies do not run until the first advance below.
        generators = {name: sensor.sample(spec, policy=policies_by_id[name]) for name, sensor in self._sensors.items()}
        drained = False
        try:
            for window in spec.grid:
                # Built inline rather than through a named local. A raised
                # AlignmentError keeps this frame alive through its traceback, and
                # a local here would pin the previous window's decoded payloads —
                # a whole window of frame buffers per retained error.
                yield AlignedFrame(
                    align_timestamps_ns=window.timestamps_ns,
                    sensor_data={
                        name: _advance_one_sensor(name, gen, window.timestamps_ns, self._sensors[name].time_axis.clock)
                        for name, gen in generators.items()
                    },
                )
            drained = True
        finally:
            # Sensors suspend inside their own `with` blocks, holding decoders and
            # MCAP readers. A failed window leaves every generator parked there,
            # and a caller that keeps the AlignmentError keeps this frame — and so
            # these generators — reachable, so refcounting never releases them.
            # Close them here rather than at some later finalization.
            #
            # Teardown can itself fail — a decoder rejecting a stream on flush,
            # say. Every sensor still gets a close attempt, and a teardown error
            # never replaces whatever we were already unwinding: that would
            # silence the AlignmentError callers were told to catch and turn a
            # droppable recording into a dead stage. Only when this iteration
            # ran to completion is there nothing to protect, so the teardown
            # error surfaces then. That is tracked here rather than read from
            # interpreter state, which would also see an exception the caller
            # happened to be handling around the loop.
            teardown_errors: list[Exception] = []
            for generator in generators.values():
                try:
                    if close := getattr(generator, "close", None):
                        close()
                except Exception as error:  # noqa: BLE001
                    teardown_errors.append(error)
            if drained and teardown_errors:
                raise teardown_errors[0]
