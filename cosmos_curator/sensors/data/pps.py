# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Named clock readings and their source-provided correlation evidence."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.data._arrays import as_readonly_view


@dataclass(frozen=True, eq=False)
class ClockReadings:
    """One clock column, retaining integer source units and explicit availability."""

    values: npt.NDArray[np.int64]
    valid: npt.NDArray[np.bool_]
    nanoseconds_per_unit: int

    def __post_init__(self) -> None:
        """Validate equal column shapes without sorting or discarding source values."""
        if self.values.ndim != 1 or self.values.dtype != np.int64:
            msg = "clock values must be 1D int64"
            raise ValueError(msg)
        if self.valid.shape != self.values.shape or self.valid.dtype != np.bool_:
            msg = "clock validity must be a matching bool array"
            raise ValueError(msg)
        if (
            isinstance(self.nanoseconds_per_unit, bool)
            or not isinstance(self.nanoseconds_per_unit, int)
            or not 0 < self.nanoseconds_per_unit < 2**32
        ):
            msg = "nanoseconds_per_unit must be a positive uint32 integer"
            raise ValueError(msg)
        object.__setattr__(self, "values", as_readonly_view(self.values))
        object.__setattr__(self, "valid", as_readonly_view(self.valid))

    def timestamps_ns(self, positions: npt.NDArray[np.bool_] | None = None) -> npt.NDArray[np.int64]:
        """Convert only selected values with checked integer multiplication."""
        values = self.values if positions is None else self.values[positions]
        bounds = np.iinfo(np.int64)
        if np.any(values > bounds.max // self.nanoseconds_per_unit) or np.any(
            values < -((-bounds.min) // self.nanoseconds_per_unit)
        ):
            msg = "clock values cannot be represented as signed int64 nanoseconds"
            raise ValueError(msg)
        return values * self.nanoseconds_per_unit


@dataclass(frozen=True, eq=False)
class PpsData:
    """Array-based clock correlations; a row does not guarantee simultaneous events.

    Clock IDs identify actual timelines, independently of file/source identity.
    Absent clock columns differ from present but unavailable readings. No UTC
    column is required, and integer source values are preserved without mapping.
    """

    source_id: str
    clocks: Mapping[str, ClockReadings]

    def __post_init__(self) -> None:
        """Validate the source identity and one reading per row in each clock column."""
        if not self.source_id or not self.clocks:
            msg = "PPS requires a source identity and clock readings"
            raise ValueError(msg)
        if any(not name or not isinstance(readings, ClockReadings) for name, readings in self.clocks.items()):
            msg = "PPS clocks must have nonempty identities and valid readings columns"
            raise ValueError(msg)
        if len({len(readings.values) for readings in self.clocks.values()}) != 1:
            msg = "PPS clocks must have one reading per row"
            raise ValueError(msg)
        object.__setattr__(self, "clocks", MappingProxyType(dict(self.clocks)))

    def __len__(self) -> int:
        """Return the number of recorded correlations."""
        return len(next(iter(self.clocks.values())).values)

    def clock_map(
        self,
        source_clock: str,
        target_clock: str,
        *,
        max_gap_ns: int | None = None,
        max_extrapolation_ns: int = 0,
    ) -> ClockMap:
        """Build a map from valid pairs with optional source-clock gap and extrapolation limits."""
        if max_gap_ns is not None and (
            isinstance(max_gap_ns, bool) or not isinstance(max_gap_ns, int) or not 0 < max_gap_ns < 2**63
        ):
            msg = "max_gap_ns must be a positive signed int64 integer in nanoseconds"
            raise ValueError(msg)
        before, after = self.clocks[source_clock], self.clocks[target_clock]
        valid = before.valid & after.valid
        source_ns = before.timestamps_ns(valid)
        if max_gap_ns is not None and any(int(b) - int(a) > max_gap_ns for a, b in pairwise(source_ns)):
            msg = "PPS readings exceed maximum clock correspondence gap"
            raise ValueError(msg)
        return ClockMap(
            source_clock, target_clock, source_ns, after.timestamps_ns(valid), max_extrapolation_ns=max_extrapolation_ns
        )
