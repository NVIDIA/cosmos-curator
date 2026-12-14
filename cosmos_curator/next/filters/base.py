# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural interface implemented by built-in frame-filter plugins."""

from collections.abc import Sequence
from typing import Protocol

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.next.filters.config import FrameFilterConfig
from cosmos_curator.next.filters.contracts import FilterResult


@attrs.frozen(eq=False)
class FrameSample:
    """Carry each distinct frame's display timestamp and grid weight.

    ``pts_ns`` and ``weights`` are parallel. ``weights[i]`` is how many sample-grid
    points selected that frame, so a held frame still counts for the tail it covers.
    """

    pts_ns: npt.NDArray[np.int64]
    weights: npt.NDArray[np.int64]


class FrameFilter[PreparedT](Protocol):
    """Prepare sampled frames in a host and evaluate one media item's result.

    A host calls ``preflight`` on the driver, ``prepare`` once per selected
    frame inside its decode, and ``evaluate`` once per media item. A GPU plugin
    ``load``s inside its actor before the first batch. ``prepare`` does not
    decide; ``evaluate`` returns the one ``FilterResult``, with ``passed``
    null when the plugin is score-only.
    """

    @property
    def config(self) -> FrameFilterConfig:
        """Return this plugin's validated identity, sampling, and decision settings."""
        ...

    def preflight(self) -> None:
        """Validate driver-side prerequisites before distributed work starts."""
        ...

    def prepare(self, frame_rgb: npt.NDArray[np.uint8]) -> PreparedT:
        """Prepare one sampled RGB frame inside the host's decode pass."""
        ...

    def load(self, *, batch_size: int) -> None:
        """Load actor-local state and retain execution tuning."""
        ...

    def evaluate(
        self,
        prepared: Sequence[PreparedT],
        sample: FrameSample,
    ) -> FilterResult:
        """Evaluate distinct prepared frames with their timestamps and weights."""
        ...
