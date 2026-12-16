# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural interface implemented by built-in frame-filter plugins."""

from collections.abc import Sequence
from typing import Protocol, cast

import attrs
import av
import numpy as np
import numpy.typing as npt

from cosmos_curator.next.filters.config import FrameFilterConfig
from cosmos_curator.next.filters.contracts import FilterResult


@attrs.define(eq=False)
class FilterFrame:
    """Carry one decoded frame to every plugin that selected it.

    The frame is valid only during ``prepare``: a plugin must not retain it or
    the RGB array. ``codec`` is the stream's libavcodec name, which a plugin may keep,
    or None when no decoder was configured.
    ``rgb`` converts on first use and returns the same array to every plugin
    that prepares this frame. The shared array is read-only; a write raises ``ValueError``.
    """

    video_frame: av.VideoFrame
    codec: str | None = None
    _rgb: npt.NDArray[np.uint8] | None = attrs.field(init=False, default=None, repr=False)

    def rgb(self) -> npt.NDArray[np.uint8]:
        """Return the native-resolution RGB pixels, converting on the first call only."""
        if self._rgb is None:
            self._rgb = cast("npt.NDArray[np.uint8]", self.video_frame.to_ndarray(format="rgb24"))
            self._rgb.flags.writeable = False
        return self._rgb


@attrs.frozen(eq=False)
class FrameSample:
    """Carry each distinct frame's display timestamp and sample weight.

    ``pts_ns`` and ``weights`` are parallel. ``weights[i]`` is how many sample points
    selected that frame: the grid points for a rate-sampled filter, so a held frame
    still counts for the tail it covers, and one for a filter taking every display frame.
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

    def prepare(self, frame: FilterFrame) -> PreparedT:
        """Prepare one sampled frame inside the host's decode pass, within ``FilterFrame``'s lifetime."""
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
