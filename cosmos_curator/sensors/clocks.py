# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit, bounded clock conversion over integer nanosecond correspondences."""

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
import numpy.typing as npt

_MAX = np.iinfo(np.int64).max
_MIN = np.iinfo(np.int64).min
_MIN_CORRESPONDENCES = 2


def _round_ratio(numerator: int, denominator: int, base: int) -> int:
    quotient, remainder = divmod(numerator, denominator)
    return quotient + int(
        remainder > denominator - remainder or (remainder == denominator - remainder and (base + quotient) % 2)
    )


@dataclass(frozen=True, eq=False)
class ClockMap:
    """Piecewise-linear measured clock mapping with exact half-even ns rounding.

    Correspondences must increase in both clocks. ``max_extrapolation_ns`` permits
    extending the first/last segment by that duration in the source clock; zero
    forbids extrapolation. Queries beyond the permitted interval fail. Same-valued
    readings in two named clocks require measured correspondences like any offset.
    """

    source_clock: str
    target_clock: str
    source_timestamps_ns: npt.NDArray[np.int64]
    target_timestamps_ns: npt.NDArray[np.int64]
    max_extrapolation_ns: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        """Validate ordered measured support and retain immutable snapshots."""
        if not self.source_clock or not self.target_clock:
            msg = "source and target clocks must be named"
            raise ValueError(msg)
        if isinstance(self.max_extrapolation_ns, bool) or not isinstance(self.max_extrapolation_ns, int):
            msg = "max_extrapolation_ns must be an integer"
            raise TypeError(msg)
        if not 0 <= self.max_extrapolation_ns <= _MAX:
            msg = "max_extrapolation_ns must be a nonnegative signed-int64 duration"
            raise ValueError(msg)
        source, target = self.source_timestamps_ns, self.target_timestamps_ns
        if source.dtype != np.int64 or target.dtype != np.int64 or source.ndim != 1 or target.shape != source.shape:
            msg = "clock correspondences require equal 1D int64 arrays"
            raise ValueError(msg)
        if len(source) < _MIN_CORRESPONDENCES:
            msg = "clock conversion requires at least two correspondences"
            raise ValueError(msg)
        for name, values in (("source", source), ("target", target)):
            if any(not 0 < int(b) - int(a) <= _MAX for a, b in pairwise(values)):
                msg = f"{name} clock correspondences must strictly increase with representable int64 spans"
                raise ValueError(msg)
            snapshot = values.copy()
            snapshot.flags.writeable = False
            object.__setattr__(self, f"{name}_timestamps_ns", snapshot)
        if self.max_extrapolation_ns:
            for endpoint in self.source_support_ns:
                self._extrapolate(endpoint)

    @property
    def source_support_ns(self) -> tuple[int, int]:
        """Inclusive permitted source interval, including explicitly bounded extrapolation."""
        return (
            max(_MIN, int(self.source_timestamps_ns[0]) - self.max_extrapolation_ns),
            min(_MAX, int(self.source_timestamps_ns[-1]) + self.max_extrapolation_ns),
        )

    @property
    def target_support_ns(self) -> tuple[int, int]:
        """Inclusive reachable target interval, including permitted extrapolation."""
        if self.max_extrapolation_ns:
            lower, upper = self.source_support_ns
            return self._extrapolate(lower), self._extrapolate(upper)
        return int(self.target_timestamps_ns[0]), int(self.target_timestamps_ns[-1])

    def inverse(self) -> "ClockMap":
        """Reverse the relationship; the same duration bound applies in the inverse source clock."""
        return ClockMap(
            self.target_clock,
            self.source_clock,
            self.target_timestamps_ns,
            self.source_timestamps_ns,
            max_extrapolation_ns=self.max_extrapolation_ns,
        )

    def _extrapolate(self, timestamp_ns: int) -> int:
        left = 0 if timestamp_ns <= int(self.source_timestamps_ns[0]) else len(self.source_timestamps_ns) - 2
        source = int(self.source_timestamps_ns[left])
        target = int(self.target_timestamps_ns[left])
        source_span = int(self.source_timestamps_ns[left + 1]) - source
        target_span = int(self.target_timestamps_ns[left + 1]) - target
        result = target + _round_ratio((timestamp_ns - source) * target_span, source_span, target)
        if not _MIN <= result <= _MAX:
            msg = "clock extrapolation exceeds the target int64 range"
            raise OverflowError(msg)
        return result

    def map(self, timestamps_ns: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        """Convert arrays of any shape without sorting or mutating them."""
        if timestamps_ns.dtype != np.int64:
            msg = "clock queries must have dtype int64"
            raise TypeError(msg)
        values = timestamps_ns.reshape(-1)
        lower, upper = self.source_support_ns
        if np.any((values < lower) | (values > upper)):
            msg = f"{self.source_clock} queries exceed clock support [{lower}, {upper}] ns"
            raise ValueError(msg)
        if self.max_extrapolation_ns:
            extrapolated = (values < self.source_timestamps_ns[0]) | (values > self.source_timestamps_ns[-1])
            if np.any(extrapolated):
                result = np.empty_like(values)
                # Edge queries use Python integers so negative deltas and wide products cannot overflow.
                result[extrapolated] = np.fromiter(
                    (self._extrapolate(int(value)) for value in values[extrapolated]), dtype=np.int64
                )
                result[~extrapolated] = self.map(values[~extrapolated])
                return result.reshape(timestamps_ns.shape)
        left = np.clip(
            np.searchsorted(self.source_timestamps_ns, values, side="right") - 1, 0, len(self.source_timestamps_ns) - 2
        )
        source_span = self.source_timestamps_ns[left + 1] - self.source_timestamps_ns[left]
        target_span = self.target_timestamps_ns[left + 1] - self.target_timestamps_ns[left]
        delta = values - self.source_timestamps_ns[left]
        drift = target_span - source_span
        magnitude = np.maximum(np.abs(drift), 1)
        safe = delta <= _MAX // magnitude
        correction = np.empty_like(delta)
        numerator = delta[safe] * drift[safe]
        quotient, remainder = np.divmod(numerator, source_span[safe])
        complement = source_span[safe] - remainder
        parity = (self.target_timestamps_ns[left[safe]] % 2 + delta[safe] % 2 + quotient % 2) % 2
        correction[safe] = quotient + ((remainder > complement) | ((remainder == complement) & (parity != 0)))
        # Rare wide-span mappings use Python integers rather than overflow or float epochs.
        correction[~safe] = np.fromiter(
            (
                _round_ratio(int(d) * int(r), int(s), int(t) + int(d))
                for d, r, s, t in zip(
                    delta[~safe], drift[~safe], source_span[~safe], self.target_timestamps_ns[left[~safe]], strict=True
                )
            ),
            dtype=np.int64,
            count=int((~safe).sum()),
        )
        return (self.target_timestamps_ns[left] + (delta + correction)).reshape(timestamps_ns.shape)


@dataclass(frozen=True)
class ClockMapChain:
    """An explicit sequence of measured maps, with support restricted at every hop.

    Keep each map's integer rounding and knots; do not approximate the composition
    by connecting only its endpoints. No clock relationships are inferred.
    """

    maps: tuple[ClockMap, ...]
    _support_ns: tuple[int, int] = field(init=False)

    def __post_init__(self) -> None:
        """Compute the exact integer source interval that every hop can serve."""
        object.__setattr__(self, "maps", tuple(self.maps))
        if not self.maps or any(a.target_clock != b.source_clock for a, b in pairwise(self.maps)):
            msg = "Clock-map chain must be nonempty and declare connected clocks"
            raise ValueError(msg)
        low, high = self.maps[0].source_support_ns
        for index, edge in enumerate(self.maps[1:], start=1):

            def prefix(value: int, edges: tuple[ClockMap, ...] = self.maps[:index]) -> int:
                result = np.array([value], dtype=np.int64)
                for preceding in edges:
                    result = preceding.map(result)
                return int(result[0])

            start, end = edge.source_support_ns
            left, right = low, high
            while left < right:
                middle = (left + right) // 2
                if prefix(middle) < start:
                    left = middle + 1
                else:
                    right = middle
            low = left
            left, right = low, high
            while left < right:
                middle = (left + right + 1) // 2
                if prefix(middle) > end:
                    right = middle - 1
                else:
                    left = middle
            high = left
            if prefix(low) > end or prefix(high) < start:
                msg = "Clock-map chain has no representable common support"
                raise ValueError(msg)
        object.__setattr__(self, "_support_ns", (low, high))

    @property
    def source_clock(self) -> str:
        """Original source clock."""
        return self.maps[0].source_clock

    @property
    def target_clock(self) -> str:
        """Selected computation clock."""
        return self.maps[-1].target_clock

    @property
    def source_support_ns(self) -> tuple[int, int]:
        """Inclusive common source support across all maps."""
        return self._support_ns

    @property
    def target_support_ns(self) -> tuple[int, int]:
        """Inclusive reachable target support."""
        result = self.map(np.array(self._support_ns, dtype=np.int64))
        return int(result[0]), int(result[1])

    def map(self, timestamps_ns: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        """Apply every map explicitly, rejecting queries outside common support."""
        low, high = self._support_ns
        if timestamps_ns.dtype != np.int64 or np.any((timestamps_ns < low) | (timestamps_ns > high)):
            msg = f"{self.source_clock} queries exceed common clock support [{low}, {high}] ns"
            raise ValueError(msg)
        result = timestamps_ns
        for edge in self.maps:
            result = edge.map(result)
        return result


type ClockMapping = ClockMap | ClockMapChain
