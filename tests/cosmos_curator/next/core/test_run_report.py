# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run phases are timed in order, and a phase that never ran or never finished stays unmeasured."""

import pytest

from cosmos_curator.next.core import run_report
from cosmos_curator.next.core.run_report import RUN_PHASES, RunTimer


def test_phases_report_in_run_order_and_unrun_phases_stay_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only completed phases are timed, rounded to milliseconds, whatever order they ran in."""
    clock = iter([10.0, 12.34567, 20.0, 20.5])
    monkeypatch.setattr(run_report.time, "monotonic", lambda: next(clock))
    timer = RunTimer()
    with timer.phase("publication"):
        pass
    with timer.phase("selection"):
        pass
    assert timer.seconds == {"selection": 0.5, "ray_start": None, "processing": None, "publication": 2.346}
    assert list(timer.seconds) == list(RUN_PHASES)
    timer.seconds["selection"] = None
    assert timer.seconds["selection"] == 0.5


def test_a_failed_phase_and_an_unknown_phase_are_not_recorded() -> None:
    """A phase that raises leaves no partial time, and a misspelled phase is rejected before it runs."""
    timer = RunTimer()
    message = "interrupted"
    with pytest.raises(RuntimeError, match=message), timer.phase("processing"):
        raise RuntimeError(message)
    with pytest.raises(ValueError, match="Unknown run phase 'process'"), timer.phase("process"):
        pass
    assert timer.seconds == dict.fromkeys(RUN_PHASES)


def test_a_recipe_outside_the_shared_runners_names_its_own_phases() -> None:
    """A global operation that cannot resume times its own phases, in their order."""
    timer = RunTimer(phases=("count", "fit", "dedup", "publication"))
    with timer.phase("fit"):
        pass
    assert list(timer.seconds) == ["count", "fit", "dedup", "publication"]
    assert (timer.seconds["count"], timer.seconds["fit"] is not None) == (None, True)
    with pytest.raises(ValueError, match="Unknown run phase 'selection'"), timer.phase("selection"):
        pass
    for phases in ((), ("fit", "fit")):
        with pytest.raises(ValueError, match="unique and nonempty"):
            RunTimer(phases=phases)
