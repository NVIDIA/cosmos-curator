# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a shared checkpointed run spent its time and what its processing plan staged.

``run_enrichment`` and ``run_append`` time their phases with ``RunTimer``, and the
checkpoint writer reports a ``ProcessingReport`` for the plan it executed. A recipe
outside the shared runners can time its own phases with ``RunTimer``.
"""

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import attrs

# A run's phases in order: open the input or target and select work, start the
# recipe's Ray runtime, execute the checkpointed processing plan, then prepare,
# commit, verify, and clean up the publication.
RUN_PHASES = ("selection", "ray_start", "processing", "publication")
_PRECISION = 3


@attrs.frozen
class ProcessingReport:
    """What one executed processing plan staged.

    ``rows`` counts the results this execution staged; results that an earlier
    run checkpointed are filtered out before processing and not counted.
    ``stats`` holds ``ray_stats.execution_stats`` for the plan, or ``None`` when
    Ray's statistics were unavailable.
    """

    rows: int
    stats: dict[str, object] | None = attrs.field(eq=False)


def empty_phase_seconds(phases: Sequence[str] = RUN_PHASES) -> dict[str, float | None]:
    """Report every phase as not measured, in run order."""
    if not phases or len(set(phases)) != len(phases):
        msg = f"Run phases must be unique and nonempty, got {tuple(phases)}"
        raise ValueError(msg)
    return dict.fromkeys(phases)


@attrs.define
class RunTimer:
    """Measure each phase's wall seconds; a phase that never ran stays ``None``.

    ``phases`` names a run's phases in order; the shared runners use ``RUN_PHASES``.
    """

    _seconds: dict[str, float | None] = attrs.field(alias="phases", default=RUN_PHASES, converter=empty_phase_seconds)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time the enclosed block as ``name``, recording it only when the block completes."""
        if name not in self._seconds:
            msg = f"Unknown run phase {name!r}; expected one of {tuple(self._seconds)}"
            raise ValueError(msg)
        started = time.monotonic()
        yield
        self._seconds[name] = round(time.monotonic() - started, _PRECISION)

    @property
    def seconds(self) -> dict[str, float | None]:
        """Return an independent copy of the phase durations, in run order."""
        return dict(self._seconds)
