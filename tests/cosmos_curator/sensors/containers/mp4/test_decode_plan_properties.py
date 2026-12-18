# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for MP4 streaming decode-plan keyframe dependency closure."""

from fractions import Fraction

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.sensors.containers.mp4.decode_plan import make_streaming_decode_plan
from cosmos_curator.sensors.containers.mp4.index import Mp4FrameIndex
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod


def _build_frame_index(
    dts_ticks: list[int],
    composition_offset_ticks: list[int] | None,
    is_keyframe: list[bool],
) -> Mp4FrameIndex:
    """Build a pure in-memory Mp4FrameIndex from synthetic packet arrays."""
    n = len(dts_ticks)
    probe = VideoProbe(
        index_method=VideoIndexCreationMethod.FULL_DEMUX,
        time_base=Fraction(1, 90_000),
        dts=np.array(dts_ticks, dtype=np.int64),
        composition_offset=(
            None if composition_offset_ticks is None else np.array(composition_offset_ticks, dtype=np.int64)
        ),
        is_keyframe=np.array(is_keyframe, dtype=np.bool_),
        offset=np.arange(n, dtype=np.int64) * 1024,
        size=np.full(n, 512, dtype=np.int64),
        duration=np.full(n, 3000, dtype=np.int64),
        is_discard=np.zeros(n, dtype=np.bool_),
        codec_name="h264",
        extradata=b"",
        width=640,
        height=480,
        has_b_frames=composition_offset_ticks is not None,
        avg_frame_rate=Fraction(30, 1),
        container_format="mov,mp4",
    )
    return Mp4FrameIndex.from_video_probe(probe)


def _pts_ticks(index: Mp4FrameIndex, decode_idx: int) -> int:
    offset = 0 if index.composition_offset_ticks is None else int(index.composition_offset_ticks[decode_idx])
    return int(index.dts_ticks[decode_idx]) + offset


@st.composite
def _gop_index_strategy(draw: st.DrawFn, *, closed: bool = False) -> Mp4FrameIndex:
    """Generate GOPs with disjoint presentation intervals and reordering only within each GOP.

    Open GOPs may have leading pictures and the stream may start with a partial GOP.
    """
    sizes = draw(st.lists(st.integers(min_value=1, max_value=8), min_size=1, max_size=6))
    dts_ticks = [i * 3000 for i in range(sum(sizes))]
    is_keyframe = [False] * len(dts_ticks)
    offsets: list[int] | None = [] if closed or draw(st.booleans()) else None

    start = 0
    for size in sizes:
        is_keyframe[start] = closed or start > 0 or draw(st.booleans())
        if offsets is not None:
            # Open GOPs may present pictures before the keyframe that precedes them in decode order.
            times = dts_ticks[start : start + size]
            pts = [times[0], *draw(st.permutations(times[1:]))] if closed else draw(st.permutations(times))
            offsets.extend(p - d for p, d in zip(pts, times, strict=True))
        start += size
    return _build_frame_index(dts_ticks, offsets, is_keyframe)


@st.composite
def _nondecreasing_selection(draw: st.DrawFn, length: int, *, min_size: int = 0) -> npt.NDArray[np.int64]:
    """Generate a nondecreasing presentation-order frame selection, including repeated positions."""
    raw = draw(st.lists(st.integers(min_value=0, max_value=length - 1), min_size=min_size, max_size=25))
    raw.sort()
    return np.array(raw, dtype=np.int64)


@given(index=_gop_index_strategy(), data=st.data())
def test_decode_plan_keyframe_closure_maximality_and_exact_run_length_encoding(
    index: Mp4FrameIndex,
    data: st.DataObject,
) -> None:
    """Seek to the latest keyframe preceding every target in decode and presentation order, preserving counts."""
    selected = data.draw(_nondecreasing_selection(len(index), min_size=0))
    if len(selected) == 0:
        plan = make_streaming_decode_plan(index, selected)
        assert plan.preceding_keyframe_idx is None
        assert len(plan.frame_indices) == 0
        assert len(plan.counts) == 0
        assert not plan.frame_indices.flags.writeable
        assert not plan.counts.flags.writeable
        return

    selected_rows = index.pts_sort_order[selected].tolist()
    valid_keyframes = [
        kf
        for kf in index.keyframe_indices.tolist()
        if all(kf <= row and _pts_ticks(index, kf) <= _pts_ticks(index, row) for row in selected_rows)
    ]

    if not valid_keyframes:
        with pytest.raises(ValueError, match="no preceding keyframe"):
            make_streaming_decode_plan(index, selected)
        return

    plan = make_streaming_decode_plan(index, selected)

    # Run-length encoding is strictly increasing, positive, read-only, and expands back verbatim.
    assert not plan.frame_indices.flags.writeable
    assert not plan.counts.flags.writeable
    assert np.all(np.diff(plan.frame_indices) > 0)
    assert np.all(plan.counts >= 1)
    np.testing.assert_array_equal(np.repeat(plan.frame_indices, plan.counts), selected)

    assert plan.preceding_keyframe_idx == max(valid_keyframes)


@given(index=_gop_index_strategy(closed=True), data=st.data())
def test_closed_gop_decode_plan_covers_all_selected_decode_dependencies_and_is_monotonic(
    index: Mp4FrameIndex,
    data: st.DataObject,
) -> None:
    """In closed-GOP B-frame streams, every selected frame decodes at or after preceding_keyframe_idx."""
    selected = data.draw(_nondecreasing_selection(len(index), min_size=1))
    plan = make_streaming_decode_plan(index, selected)
    assert plan.preceding_keyframe_idx is not None
    kf = plan.preceding_keyframe_idx

    # Every selected frame's decode position sits at or after the chosen keyframe (full GOP dependency closure).
    for pos in plan.frame_indices.tolist():
        assert int(index.pts_sort_order[pos]) >= kf

    # In a closed GOP, adding later presentation targets cannot move the seek keyframe.
    pos_a = int(selected[0])
    pos_b = int(selected[-1])
    plan_a = make_streaming_decode_plan(index, np.array([pos_a], dtype=np.int64))
    plan_b = make_streaming_decode_plan(index, np.array([pos_b], dtype=np.int64))
    assert plan_a.preceding_keyframe_idx == kf
    assert plan_b.preceding_keyframe_idx is not None
    assert kf <= plan_b.preceding_keyframe_idx


@given(
    index=_gop_index_strategy(closed=True),
    bad_low=st.integers(min_value=-100, max_value=-1),
    overshoot=st.integers(min_value=0, max_value=100),
    data=st.data(),
)
def test_decode_plan_rejects_out_of_bounds_and_decreasing_selections(
    index: Mp4FrameIndex,
    bad_low: int,
    overshoot: int,
    data: st.DataObject,
) -> None:
    """Negative indices, indices >= len(index), and non-monotonic selections fail loudly."""
    with pytest.raises(ValueError, match="within the frame index"):
        make_streaming_decode_plan(index, np.array([bad_low], dtype=np.int64))
    with pytest.raises(ValueError, match="within the frame index"):
        make_streaming_decode_plan(index, np.array([len(index) + overshoot], dtype=np.int64))

    if len(index) >= 2:
        low_pos = data.draw(st.integers(min_value=0, max_value=len(index) - 2))
        high_pos = data.draw(st.integers(min_value=low_pos + 1, max_value=len(index) - 1))
        with pytest.raises(ValueError, match="nondecreasing"):
            make_streaming_decode_plan(index, np.array([high_pos, low_pos], dtype=np.int64))
