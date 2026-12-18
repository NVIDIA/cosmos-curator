# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select decode dependencies for indexed presentation frames."""

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.containers.mp4.errors import UnindexableVideoError
from cosmos_curator.sensors.containers.mp4.index import Mp4FrameIndex
from cosmos_curator.sensors.data._validation import require_1d


class NoPrecedingKeyframeError(UnindexableVideoError):
    """No keyframe precedes every selected frame in both decode and presentation order."""


@attrs.define(frozen=True)
class StreamingDecodePlan:
    """Which frames to return, how often to return each, and where decoding begins.

    The caller has already selected the frames. Their positions follow
    presentation order: the order frames are intended to be shown. Each selected
    frame is stored once, with a count of how many times to return it.

    For example, selecting presentation positions ``[101, 101, 103]`` produces
    ``frame_indices=[101, 103]`` and ``counts=[2, 1]``: return frame 101
    twice, then frame 103 once.

    Attributes:
        preceding_keyframe_idx: Latest keyframe in decode order at or before
            every selected frame in both decode and presentation order.
            ``None`` for an empty plan.
        frame_indices: Strictly increasing frame positions in presentation order.
        counts: Number of outputs for each entry in ``frame_indices``.

    """

    preceding_keyframe_idx: int | None
    frame_indices: npt.NDArray[np.int64]
    counts: npt.NDArray[np.int64]


def _frame_pts_ticks(index: Mp4FrameIndex, frame_idx: int) -> int:
    """Return PTS for a decode-order index row in stream time-base ticks."""
    offset = 0 if index.composition_offset_ticks is None else int(index.composition_offset_ticks[frame_idx])
    return int(index.dts_ticks[frame_idx]) + offset


def make_streaming_decode_plan(index: Mp4FrameIndex, frame_indices: npt.NDArray[np.int64]) -> StreamingDecodePlan:
    """Plan selected frames in presentation order without reading media or allocating pixels."""
    require_1d("frame_indices", frame_indices, np.int64)
    if np.any(frame_indices < 0) or np.any(frame_indices >= len(index)):
        msg = "frame_indices must lie within the frame index"
        raise ValueError(msg)
    if np.any(frame_indices[1:] < frame_indices[:-1]):
        msg = "frame_indices must be nondecreasing"
        raise ValueError(msg)
    positions, counts = np.unique(frame_indices, return_counts=True)
    positions.flags.writeable = counts.flags.writeable = False
    if not len(positions):
        return StreamingDecodePlan(None, positions, counts)
    # A frame presented later can need a packet decoded before the first presentation target.
    decode_rows = index.pts_sort_order[positions]
    first_pts = _frame_pts_ticks(index, int(decode_rows[0]))
    first_decode_row = int(decode_rows.min())
    candidates = index.keyframe_indices[: np.searchsorted(index.keyframe_indices, first_decode_row, side="right")]
    for keyframe_idx in reversed(candidates):
        if _frame_pts_ticks(index, int(keyframe_idx)) <= first_pts:
            return StreamingDecodePlan(int(keyframe_idx), positions, counts)
    msg = f"no preceding keyframe can decode presentation position {positions[0]} and cover all selected packets"
    raise NoPrecedingKeyframeError(msg)
