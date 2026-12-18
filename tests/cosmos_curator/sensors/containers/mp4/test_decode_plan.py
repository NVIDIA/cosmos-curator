# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packet dependencies for reordered MP4 selections."""

import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.sensors.containers.mp4.decode_plan import (
    NoPrecedingKeyframeError,
    make_streaming_decode_plan,
)
from cosmos_curator.sensors.containers.mp4.errors import UnindexableVideoError
from cosmos_curator.sensors.containers.mp4.index import Mp4FrameIndex
from cosmos_curator.sensors.containers.mp4.index_artifact import FRAME_INDEX_SCHEMA


@pytest.mark.parametrize("first_is_keyframe", [True, False])
def test_later_presentation_frame_can_require_an_earlier_packet(*, first_is_keyframe: bool) -> None:
    """Reject keyframes that either skip an earlier decode row (row 2) or present after the first target (row 1)."""
    frames = pa.Table.from_pylist(
        [
            {"dts_ticks": 0, "composition_offset_ticks": 1, "is_keyframe": first_is_keyframe, "offset": 0, "size": 1},
            {"dts_ticks": 1, "composition_offset_ticks": 2, "is_keyframe": True, "offset": 1, "size": 1},
            {"dts_ticks": 2, "composition_offset_ticks": 0, "is_keyframe": True, "offset": 2, "size": 1},
        ],
        schema=FRAME_INDEX_SCHEMA,
    )
    index = Mp4FrameIndex.from_frame_index_table(frames, time_base_num=1, time_base_den=30)
    assert index.pts_sort_order.tolist() == [0, 2, 1]
    assert make_streaming_decode_plan(index, np.array([1], dtype=np.int64)).preceding_keyframe_idx == 2
    assert make_streaming_decode_plan(index, np.array([2], dtype=np.int64)).preceding_keyframe_idx == 1

    selected = np.array([1, 2], dtype=np.int64)
    if first_is_keyframe:
        assert make_streaming_decode_plan(index, selected).preceding_keyframe_idx == 0
    else:
        assert issubclass(NoPrecedingKeyframeError, UnindexableVideoError)
        with pytest.raises(NoPrecedingKeyframeError, match="no preceding keyframe"):
            make_streaming_decode_plan(index, selected)
