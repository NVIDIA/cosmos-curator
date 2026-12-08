# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persisted contracts shared by source metadata gates and frame filters."""

import enum
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Self

import attrs
import pyarrow as pa

# The persisted form of FilterResult. Every host's output schema carries
# FILTER_RESULTS_FIELD, so a new plugin never changes the table schema.
FILTER_RESULT_TYPE = pa.struct(
    [
        pa.field("name", pa.string(), nullable=False),
        pa.field("kind", pa.string(), nullable=False),
        pa.field("passed", pa.bool_()),
        pa.field("score", pa.float64()),
    ]
)
FILTER_RESULTS_FIELD = pa.field("filter_results", pa.list_(FILTER_RESULT_TYPE))


@attrs.frozen
class FilterResult:
    """Represent one filter's persisted source-level outcome."""

    name: str
    kind: str
    passed: bool | None  # None in score-only mode: the filter did not decide.
    score: float | None

    @classmethod
    def to_column(cls, results: Sequence[Self]) -> list[dict[str, Any]]:
        """Return one row's Python ``filter_results`` value."""
        return [attrs.asdict(result) for result in results]

    @classmethod
    def from_column(cls, entries: Sequence[Mapping[str, Any]] | None) -> tuple[Self, ...]:
        """Read one row's ``filter_results`` value; null means not evaluated.

        Each entry is one evaluated filter's result. A filter without an entry
        was not evaluated, so null and an empty list both read as ``()``.
        """
        return tuple(cls(**entry) for entry in entries or ())


@attrs.frozen
class FilterRejection:
    """Represent a source rejected by one frame filter.

    ``str()`` returns the persisted reason; the generated repr remains the
    developer-facing representation.
    """

    # Queries select this published format with LIKE 'filter:%'. Changing it
    # requires migrating every table that persists a rejection reason.
    PREFIX: ClassVar[str] = "filter:"

    name: str

    def __str__(self) -> str:
        """Return the persisted ``filter:<name>`` reason."""
        return f"{self.PREFIX}{self.name}"

    @classmethod
    def parse(cls, reason: str) -> Self | None:
        """Return the named filter rejection, or null for another reason."""
        if not reason.startswith(cls.PREFIX):
            return None
        return cls(reason.removeprefix(cls.PREFIX))


class GateReason(enum.StrEnum):
    """Name a source-gate rejection in first-failure evaluation order."""

    MIN_DURATION = "min_duration"
    MAX_DURATION = "max_duration"
    FRAME_RATE = "frame_rate"
    MIN_RESOLUTION = "min_resolution"
    # Bit rate runs last because it needs the packet index built after cheap probe gates pass.
    MIN_BIT_RATE = "min_bit_rate"
