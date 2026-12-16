# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blockiness frame-filter plugin hosted by a recipe's decode pass.

Block-based codecs leave visible tile edges at low bit rates: luminance jumps abruptly on a regular 4-, 8- or
16-pixel grid while the pixels inside each tile stay smooth. The score compares adjacent-pixel differences on
those grid lines with a shared luminance baseline. A higher score means more visible blocking; 0 means no
boundary excess was scored. It is a classical signal-processing metric: no model, no checkpoint, CPU only.

::

    decode pass --------> prepare(frame)   -> (raw score, width, height)   per selected frame
    end of media item --> evaluate(all)    -> normalize each to 1280x720, weighted mean -> score
                                              passed = score <= max_score  (None when max_score is unset)

``prepare`` runs inside the host's decode pass on the full-resolution RGB frame and keeps only three numbers, so
no frame is retained. The metric compares luminance differences at each block scale with one shared baseline
that includes block boundaries. It combines the scales with weights 0.35, 0.5 and 0.15. A frame too small for
the first block size scores 0.
The pure metric (``frame_blockiness``, ``normalized_blockiness``) is defined here and applies no filter policy.

``evaluate`` rescales each raw score to a 1280x720 pixel count, so one ``max_score`` means the same thing at any
native resolution, then averages the values by ``sample.weights``, the nearest-grid selection counts that keep
a repeated frame counted as many times as the sampling grid selected it. With ``max_score`` unset the filter
only records the score and never counts toward the decision.
"""

import math
from collections.abc import Sequence

import attrs
import cv2
import numpy as np
import numpy.typing as npt

from cosmos_curator.next.filters.base import FilterFrame, FrameSample
from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.contracts import FilterResult

type PreparedBlockiness = tuple[float, int, int]

_SCALES = ((4, 0.35), (8, 0.5), (16, 0.15))
_FLAT_INTERIOR = 1e-6
_REFERENCE_PIXELS = 1280 * 720


def frame_blockiness(frame_rgb: npt.NDArray[np.uint8]) -> float:
    """Return weighted block-boundary edge strengths relative to a shared baseline."""
    # OpenCV rounds luminance to uint8 before the float cast, matching the
    # accepted reference computation.
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    if min(gray.shape) // 2 <= _SCALES[0][0]:
        return 0.0

    row_differences = np.abs(np.diff(gray, axis=0))
    column_differences = np.abs(np.diff(gray, axis=1))
    interior = (row_differences[1:].mean() + column_differences[:, 1:].mean()) / 2
    score = 0.0
    for block_size, weight in _SCALES:
        if block_size >= min(gray.shape) // 2:
            continue
        boundary = (
            row_differences[block_size - 1 :: block_size].mean()
            + column_differences[:, block_size - 1 :: block_size].mean()
        ) / 2
        scale_score = boundary if interior < _FLAT_INTERIOR else max(0.0, boundary - interior)
        score += weight * scale_score
    return float(score)


def normalized_blockiness(score: float, *, width: int, height: int) -> float:
    """Scale a frame score to the 1280x720 reference resolution."""
    return score * math.sqrt(_REFERENCE_PIXELS / (width * height))


@attrs.define
class BlockinessFilter:
    """Score compression blockiness on native-resolution sampled frames."""

    config: BlockinessFilterConfig

    def preflight(self) -> None:
        """Stage nothing because the metric has no model."""

    def prepare(self, frame: FilterFrame) -> PreparedBlockiness:
        """Reduce one frame to its raw score and dimensions."""
        frame_rgb = frame.rgb()
        return frame_blockiness(frame_rgb), frame_rgb.shape[1], frame_rgb.shape[0]

    def load(self, *, batch_size: int) -> None:
        """Load nothing because this CPU plugin has no actor-local model."""

    def evaluate(
        self,
        prepared: Sequence[PreparedBlockiness],
        sample: FrameSample,
    ) -> FilterResult:
        """Average distinct-frame values using their nearest-grid weights."""
        values = np.asarray(
            [normalized_blockiness(score, width=width, height=height) for score, width, height in prepared],
            dtype=np.float64,
        )
        score = float(np.average(values, weights=sample.weights))
        # Pass at or below max_score. None is score-only and does not decide.
        passed = None if self.config.max_score is None else score <= self.config.max_score
        return FilterResult(
            name=self.config.name,
            kind=self.config.kind,
            passed=passed,
            score=score,
        )
