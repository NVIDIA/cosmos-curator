# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measured clock-map declarations independent of storage and orchestration."""

from collections.abc import Collection, Mapping
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

if TYPE_CHECKING:
    from cosmos_curator.sensors.clocks import ClockMap, ClockMapping
    from cosmos_curator.sensors.data.novatel import NovatelTimeData
    from cosmos_curator.sensors.data.pps import PpsData

_MIN_CLOCK_PAIRS = 2


class ClockMappingStep(BaseModel):
    """Reference a named measured mapping in either direction."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    mapping: str = Field(min_length=1, description="Name of an existing clock mapping.")
    inverse: bool = Field(default=False, description="Apply the mapping in reverse.")


class ClockMappingConfig(BaseModel):
    """Explicit pairs, references to clock evidence, or a connected sequence of maps."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, validate_default=True)
    kind: Literal["paired_values", "paired_readings", "novatel_time", "chain"] = Field(
        description="Explicit pairs, PPS readings, NovAtel TIME evidence, or an ordered chain."
    )
    sensor: str | None = Field(default=None, min_length=1, description="Sensor providing PPS or NovAtel TIME evidence.")
    source_clock: str | None = Field(default=None, min_length=1, description="Clock of the source readings.")
    target_clock: str | None = Field(default=None, min_length=1, description="Clock of the target readings.")
    source_timestamps_ns: tuple[int, ...] = Field(default=(), description="Source readings of the paired events.")
    target_timestamps_ns: tuple[int, ...] = Field(default=(), description="Target readings of the same events.")
    max_extrapolation_ns: int = Field(
        default=0,
        ge=0,
        le=2**63 - 1,
        description="Maximum source-clock ns beyond either recorded endpoint; zero forbids extrapolation.",
    )
    max_gap_ns: int = Field(
        default=2_000_000_000,
        gt=0,
        le=2**63 - 1,
        description="Maximum source-clock gap between qualified evidence readings in nanoseconds.",
    )
    steps: tuple[ClockMappingStep, ...] = Field(default=(), description="Named mapping steps, in application order.")

    @field_validator("source_timestamps_ns", "target_timestamps_ns", "steps", mode="before")
    @classmethod
    def _tuples(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def _form(self) -> Self:  # noqa: C901 -- explicit pairs, evidence references, and chain declarations.
        if self.kind == "chain":
            if self.max_extrapolation_ns:
                msg = "Declare max_extrapolation_ns on individual maps, not on a chain"
                raise ValueError(msg)
            if not self.steps or any(
                (
                    self.sensor,
                    self.source_clock,
                    self.target_clock,
                    self.source_timestamps_ns,
                    self.target_timestamps_ns,
                )
            ):
                msg = "Clock chains require only ordered steps"
                raise ValueError(msg)
            return self
        if self.steps or not self.source_clock or not self.target_clock or self.source_clock == self.target_clock:
            msg = "Direct mappings require distinct source_clock and target_clock and no steps"
            raise ValueError(msg)
        if self.kind != "paired_values":
            if not self.sensor or self.source_timestamps_ns or self.target_timestamps_ns:
                msg = "Measured mappings require an evidence sensor and no explicit clock correspondences"
                raise ValueError(msg)
            if self.kind == "novatel_time" and self.target_clock != "utc":
                msg = "NovAtel TIME maps GPS-reference readings to utc"
                raise ValueError(msg)
            return self
        if self.sensor:
            msg = "Explicit clock correspondences cannot also reference an evidence sensor"
            raise ValueError(msg)
        if len(self.source_timestamps_ns) < _MIN_CLOCK_PAIRS or len(self.source_timestamps_ns) != len(
            self.target_timestamps_ns
        ):
            msg = "Clock correspondences require equal arrays with at least two pairs"
            raise ValueError(msg)
        for values in (self.source_timestamps_ns, self.target_timestamps_ns):
            if any(not -(2**63) <= value < 2**63 for value in values) or any(
                not 0 < right - left < 2**63 for left, right in pairwise(values)
            ):
                msg = "Clock correspondences must strictly increase and fit signed int64 ns"
                raise ValueError(msg)
        return self


def clock_mapping_endpoints(
    specs: Mapping[str, ClockMappingConfig], name: str, visiting: tuple[str, ...] = ()
) -> tuple[str, str]:
    """Validate references and connectivity without importing numerical runtimes."""
    if name in visiting or name not in specs:
        msg = f"Unknown or cyclic clock mapping: {(*visiting, name)}"
        raise ValueError(msg)
    spec = specs[name]
    if spec.kind != "chain":
        assert spec.source_clock is not None
        assert spec.target_clock is not None
        return spec.source_clock, spec.target_clock
    endpoints = []
    for step in spec.steps:
        source, target = clock_mapping_endpoints(specs, step.mapping, (*visiting, name))
        endpoints.append((target, source) if step.inverse else (source, target))
    if any(left[1] != right[0] for left, right in pairwise(endpoints)):
        msg = f"Clock mapping {name!r} has disconnected steps"
        raise ValueError(msg)
    return endpoints[0][0], endpoints[-1][1]


def validate_clock_mappings(
    specs: Mapping[str, ClockMappingConfig], *, supported_kinds: Collection[str] | None = None
) -> None:
    """Validate every declaration's references and clock connections, including unused maps.

    This does not open evidence sources or calculate chain support. Numerical coverage
    is checked when ClockMap and ClockMapChain are constructed from actual readings.
    """
    for name, spec in specs.items():
        if supported_kinds is not None and spec.kind not in supported_kinds:
            msg = f"Clock mapping {name!r} kind {spec.kind!r} is unsupported by this consumer"
            raise ValueError(msg)
        clock_mapping_endpoints(specs, name)


def validate_sensor_clock_mapping(
    specs: Mapping[str, ClockMappingConfig],
    mapping_name: str | None,
    *,
    sensor_clock: str | None = None,
    target_clock: str | None = None,
    sensor_id: str = "sensor",
) -> str | None:
    """Check one sensor's declared clock path and return its effective clock when known.

    Omitted clock declarations defer their comparison until input metadata is read.
    A sensor without a mapping must already use the requested target clock.
    """
    effective_clock = sensor_clock
    if mapping_name is not None:
        source, effective_clock = clock_mapping_endpoints(specs, mapping_name)
        if sensor_clock is not None and source != sensor_clock:
            msg = f"Mapping source clock {source!r} does not match sensor {sensor_id!r} clock {sensor_clock!r}"
            raise ValueError(msg)
    if target_clock is not None and effective_clock is not None and effective_clock != target_clock:
        msg = f"Sensor {sensor_id!r} effective clock {effective_clock!r} does not match target clock {target_clock!r}"
        raise ValueError(msg)
    return effective_clock


def _build_evidence_mapping(spec: ClockMappingConfig, batch: "PpsData | NovatelTimeData") -> "ClockMap":
    assert spec.source_clock is not None
    assert spec.target_clock is not None

    if spec.kind == "paired_readings":
        from cosmos_curator.sensors.data.pps import PpsData  # noqa: PLC0415 -- Only needed for PPS evidence.

        if not isinstance(batch, PpsData):
            msg = "paired_readings requires PpsData"
            raise TypeError(msg)
        return batch.clock_map(
            spec.source_clock,
            spec.target_clock,
            max_gap_ns=spec.max_gap_ns,
            max_extrapolation_ns=spec.max_extrapolation_ns,
        )
    from cosmos_curator.sensors.data.novatel import NovatelTimeData  # noqa: PLC0415 -- Only needed for TIME evidence.

    if not isinstance(batch, NovatelTimeData):
        msg = "novatel_time requires NovatelTimeData"
        raise TypeError(msg)
    if batch.clock != spec.source_clock:
        msg = f"source clock {spec.source_clock!r} does not match the TIME batch clock {batch.clock!r}"
        raise ValueError(msg)
    return batch.utc_clock_map(
        source_clock=spec.source_clock,
        target_clock=spec.target_clock,
        max_gap_ns=spec.max_gap_ns,
        max_extrapolation_ns=spec.max_extrapolation_ns,
    )


def build_clock_mappings(
    specs: Mapping[str, ClockMappingConfig],
    *,
    evidence: "Mapping[str, PpsData | NovatelTimeData] | None" = None,
) -> dict[str, "ClockMapping"]:
    """Construct numerical maps from explicit pairs or caller-decoded evidence keyed by sensor name.

    Evidence batches are borrowed. Chains require representable common support.
    """
    import numpy as np  # noqa: PLC0415 -- config inspection does not need NumPy.

    from cosmos_curator.sensors.clocks import ClockMap, ClockMapChain, ClockMapping  # noqa: PLC0415

    validate_clock_mappings(specs)
    evidence_by_sensor = evidence if evidence is not None else {}
    result: dict[str, ClockMapping] = {}

    def resolve(name: str) -> ClockMapping:
        if name in result:
            return result[name]
        spec = specs[name]
        if spec.kind == "paired_values":
            assert spec.source_clock is not None
            assert spec.target_clock is not None
            result[name] = ClockMap(
                spec.source_clock,
                spec.target_clock,
                np.asarray(spec.source_timestamps_ns, dtype=np.int64),
                np.asarray(spec.target_timestamps_ns, dtype=np.int64),
                max_extrapolation_ns=spec.max_extrapolation_ns,
            )
        elif spec.kind == "chain":
            edges: list[ClockMap] = []
            for step in spec.steps:
                item = resolve(step.mapping)
                parts = item.maps if isinstance(item, ClockMapChain) else (item,)
                edges.extend(tuple(edge.inverse() for edge in reversed(parts)) if step.inverse else parts)
            result[name] = ClockMapChain(tuple(edges))
        else:
            assert spec.sensor is not None
            batch = evidence_by_sensor.get(spec.sensor)
            if batch is None:
                msg = f"Clock mapping {name!r} is missing evidence for sensor {spec.sensor!r}"
                raise ValueError(msg)
            try:
                result[name] = _build_evidence_mapping(spec, batch)
            except KeyError as exc:
                msg = f"Clock mapping {name!r} has a missing clock {exc} in evidence from sensor {spec.sensor!r}"
                raise ValueError(msg) from exc
            except (TypeError, ValueError, OverflowError) as exc:
                msg = f"Clock mapping {name!r} using evidence from sensor {spec.sensor!r}: {exc}"
                raise ValueError(msg) from exc
        return result[name]

    for name in specs:
        resolve(name)
    return result
