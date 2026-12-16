# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motion frame-filter plugin hosted by a recipe's decode pass.

An inter-coded frame's motion vectors say, per coded block, how far the block's content moved from a reference
frame. The score turns them into the frame's mean per-pixel motion length relative to the frame's size, so a higher
score means more motion and 0 means none. It reads decoder side data and the stream's codec name: no pixels, no RGB
conversion, no model, CPU only. The configuration takes every display frame, so each frame's weight is 1.

Only progressive I/P streams are measured: MPEG-1/2/4 and H.264. Picture types do not identify which frame a P
picture predicts from. An H.264 P picture predicting from an older frame is scored as if its vectors span one
frame interval; see the motion domain in ``docs/curator/design/curator-next-filters.md``. The mean excludes the
first frame and any frame whose preceding timestamp step differs from the median step by at least half that
median.

::

    decode pass ----> prepare(frame)  -> s_f, None (no vectors), or out-of-domain marker
    end of item   --> evaluate(all)   -> mean of eligible s_f, or None outside the domain or with no eligible vectors
                                         passed = score >= min_score  (None when min_score is unset)

For a frame f of width W and height H:

    s_f = sum_b a_b * m_b / (W * H * (W + H))

    b       a coded block with one vector, its centre (dst_x, dst_y) and its size (w, h)
    a_b     the block's area clipped to the frame [0, W) x [0, H); area no block covers,
            such as intra-coded area, adds 0
    m_b     the block's vector length: hypot(motion_x, motion_y) / motion_scale

Dividing by W * H makes ``s_f`` a per-pixel mean, and dividing by W + H scores a motion of the same fraction of
the frame alike at any resolution. Which frames carry vectors, and which blocks they describe, depend on the
encoder and the frame rate, so a score compares media items produced by the same encoder at the same frame rate.
``frame_motion`` defines the metric and applies no filter policy.
"""

from collections.abc import Sequence
from enum import Enum, auto
from itertools import pairwise

import attrs
import numpy as np
import numpy.typing as npt
from av.sidedata.sidedata import SideDataContainer
from av.video.frame import PictureType

from cosmos_curator.next.filters.base import FilterFrame, FrameSample
from cosmos_curator.next.filters.contracts import FilterResult
from cosmos_curator.next.filters.motion.config import MotionFilterConfig


class _Domain(Enum):
    """Mark an out-of-domain frame that nulls the item; None marks only a frame without vectors."""

    OUTSIDE = auto()


def frame_motion(vectors: npt.NDArray[np.void], width: int, height: int) -> float:
    """Return one frame's motion score ``s_f`` from its motion-vector records.

    Args:
        vectors: PyAV ``MotionVectors.to_ndarray()`` records, one vector per block.
        width: Decoded frame width in pixels.
        height: Decoded frame height in pixels.

    """
    centre_x = vectors["dst_x"].astype(np.int64)
    centre_y = vectors["dst_y"].astype(np.int64)
    block_w = vectors["w"].astype(np.int64)
    block_h = vectors["h"].astype(np.int64)
    # FFmpeg sets motion_scale = 1 << (1 + quarter_sample), so the divisor is 2 or 4, never zero.
    lengths = np.hypot(vectors["motion_x"], vectors["motion_y"]) / vectors["motion_scale"]

    left = centre_x - block_w // 2
    top = centre_y - block_h // 2
    clipped_w = np.clip(left + block_w, 0, width) - np.clip(left, 0, width)
    clipped_h = np.clip(top + block_h, 0, height) - np.clip(top, 0, height)
    return float(np.sum(clipped_w * clipped_h * lengths) / (width * height * (width + height)))


@attrs.define
class MotionFilter:
    """Reduce each display frame's motion vectors in the host's decode pass and average them per media item."""

    config: MotionFilterConfig

    def preflight(self) -> None:
        """Check nothing: the filter stages no model or artifact."""

    def prepare(self, frame: FilterFrame) -> float | _Domain | None:
        """Return the frame's score, None for absent vectors, or the out-of-domain marker."""
        video_frame = frame.video_frame
        if video_frame.pict_type not in (PictureType.I, PictureType.P) or video_frame.interlaced_frame:
            return _Domain.OUTSIDE
        if frame.codec not in {"h264", "mpeg1video", "mpeg2video", "mpeg4"}:
            return _Domain.OUTSIDE
        # PyAV's name for the data; the FrameSideData member is the export flag "mvs" and would read as absent.
        # A container built here, not frame.side_data: that property caches one holding the frame, a cycle that
        # keeps every decoded frame alive until the garbage collector runs. PyAV's stub omits the constructor.
        vectors = SideDataContainer(video_frame).get("MOTION_VECTORS")  # type: ignore[call-arg]
        # Empty and absent data both carry no vectors; frame_motion would score an empty array 0, not None.
        if vectors is None or len(vectors) == 0:
            return None
        return frame_motion(vectors.to_ndarray(), video_frame.width, video_frame.height)

    def load(self, *, batch_size: int) -> None:
        """Load nothing: the CPU plugin keeps no actor-local state."""

    def evaluate(self, prepared: Sequence[float | _Domain | None], sample: FrameSample) -> FilterResult:
        """Average the eligible frame scores; a null score fails a configured decision."""
        score = None
        if _Domain.OUTSIDE not in prepared and len(prepared) > 1:
            steps = [end - start for start, end in pairwise(map(int, sample.pts_ns))]
            ordered = sorted(steps)
            # Compare with twice the median so a half-nanosecond midpoint stays exact.
            twice_median = ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]
            eligible = [
                value
                for value, step in zip(prepared[1:], steps, strict=True)
                if isinstance(value, float) and 2 * abs(2 * step - twice_median) < twice_median
            ]
            if eligible:
                score = float(np.mean(eligible))
        min_score = self.config.min_score
        passed = None if min_score is None else score is not None and score >= min_score
        return FilterResult(name=self.config.name, kind=self.config.kind, passed=passed, score=score)
