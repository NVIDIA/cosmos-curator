# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RTMDet object-presence frame-filter plugin.

The filter answers one question about a source: does a configured kind of object, such as ``person`` or ``car``,
appear across enough of the footage? It uses RTMDet-m, a COCO object detector (``cosmos_curator.models.rtmdet``),
so the categories are the closed set of 80 COCO names and a category outside it needs new detector weights or a new
filter kind. ``person`` is not hand detection: cropped, rotated, or occluded hands may not count, while people in
photographs or graphics may.

::

    decode pass (CPU)     prepare(frame): keep-ratio BGR, 640-pixel long side
            |
            v
    GPU actor             evaluate(prepared, sample): RTMDet-m on batches, then check for
            |             matching detections per frame
            v
    source score          weighted share of frames with at least one counted detection
                          passed = score >= min_ratio  (None when min_ratio is unset)

``prepare`` runs inside the host's decode pass and only resizes each selected frame, so the transient frame column
that crosses to the GPU stage stays small. ``preflight`` checks the staged checkpoint on the driver before any actor
starts, and ``load`` builds the detector once per actor. The detector pads to 640x640, normalizes, runs the network,
and applies its reference postprocessing: detections above a very low score cutoff are decoded and overlapping boxes
of the same class are removed with non-maximum suppression.

``evaluate`` calls ``Detections.count`` for each frame with the configured labels and ``min_score``.
A frame counts as present when that count is at least one, so a frame with many objects
counts once. The source score is the share of present frames, weighted by ``sample.weights`` (the nearest-grid
selection counts), and the filter passes when the score reaches ``min_ratio``. With ``min_ratio`` unset the filter
only records the score and never counts toward the decision. Only the source score and decision are persisted;
per-frame presence values are transient inputs to the score.
"""

from collections.abc import Sequence

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.models.rtmdet import RTMDetDetector, open_rtmdet_checkpoint, resize_for_rtmdet
from cosmos_curator.models.rtmdet_identity import coco_label_indices
from cosmos_curator.next.filters.base import FilterFrame, FrameSample
from cosmos_curator.next.filters.contracts import FilterResult
from cosmos_curator.next.filters.object_presence.config import ObjectPresenceFilterConfig


@attrs.define
class ObjectPresenceFilter:
    """Score how much of the sample grid contains a configured COCO object."""

    config: ObjectPresenceFilterConfig
    _detector: RTMDetDetector = attrs.field(init=False)
    _batch_size: int = attrs.field(init=False)
    _labels: npt.NDArray[np.int64] = attrs.field(init=False)

    def preflight(self) -> None:
        """Verify the staged checkpoint on the driver before actors start."""
        with open_rtmdet_checkpoint():
            pass

    def prepare(self, frame: FilterFrame) -> npt.NDArray[np.uint8]:
        """Return the keep-ratio BGR frame consumed by RTMDet-m."""
        return resize_for_rtmdet(frame.rgb())

    def load(self, *, batch_size: int) -> None:
        """Load the verified detector once for this actor."""
        with open_rtmdet_checkpoint() as checkpoint:
            self._detector = RTMDetDetector(checkpoint)
        self._batch_size = batch_size
        self._labels = np.asarray(coco_label_indices(self.config.classes), dtype=np.int64)

    def evaluate(
        self,
        prepared: Sequence[npt.NDArray[np.uint8]],
        sample: FrameSample,
    ) -> FilterResult:
        """Weight target-object presence over the sampled grid."""
        frames = np.asarray(prepared)
        detections = self._detector.detect(frames, batch_size=self._batch_size)
        present = np.asarray(
            [found.count(self._labels, self.config.min_score) > 0 for found in detections],
            dtype=np.bool_,
        )
        # Average presence, not the counts: a frame with many objects counts once.
        score = float(np.average(present, weights=sample.weights))
        # Pass at or above min_ratio. None is score-only and does not decide.
        passed = None if self.config.min_ratio is None else score >= self.config.min_ratio
        return FilterResult(
            name=self.config.name,
            kind=self.config.kind,
            passed=passed,
            score=score,
        )
