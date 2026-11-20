# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MP4 read plans and bounded streams preserve decoder dependencies and file coordinates."""

import io
from contextlib import closing
from unittest.mock import Mock

import attrs
import numpy as np
import pytest

from cosmos_curator.core.sensors.utils.video import iter_video_frames
from cosmos_curator.next.recipes.multimodal_split.camera_source import (
    RangeReader,
    make_video_read_plan,
)
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.decode_plan import make_streaming_decode_plan
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as fixtures


def test_read_plan_merges_nearby_packets_and_excludes_unneeded_rows() -> None:
    """Small gaps merge, large gaps remain separate, and no trailing packet is added."""
    index = index_video(io.BytesIO(fixtures.CLIP.read_bytes())).frame_index
    offsets = np.arange(len(index), dtype=np.int64) * 100
    offsets[:3] = [0, 7, 30]
    index = attrs.evolve(index, offset=offsets, size=np.full(len(index), 5, dtype=np.int64))
    decode = make_streaming_decode_plan(index, np.array([0, 2], dtype=np.int64))
    plan = make_video_read_plan(index, decode, 100 * len(index), max_gap_bytes=2)
    assert plan.start_decode_index == 0
    assert plan.stop_decode_index == 3
    assert plan.ranges == ((0, 12), (30, 35))
    assert make_video_read_plan(index, decode, 100 * len(index), max_gap_bytes=0).ranges == ((0, 5), (7, 12), (30, 35))


@pytest.mark.parametrize(("offset", "size"), [(-1, 5), (10, 0), (99, 5)])
def test_read_plan_rejects_invalid_required_byte_claims(offset: int, size: int) -> None:
    """Invalid source claims fail before storage receives any range request."""
    index = index_video(io.BytesIO(fixtures.CLIP.read_bytes())).frame_index
    offsets = index.offset.copy()
    sizes = index.size.copy()
    offsets[0], sizes[0] = offset, size
    changed = attrs.evolve(index, offset=offsets, size=sizes)
    with pytest.raises(ValueError, match=r"range|empty"):
        make_video_read_plan(changed, make_streaming_decode_plan(changed, np.array([0], dtype=np.int64)), 100)


def test_empty_decode_plan_reads_nothing() -> None:
    """An empty selection creates no byte ranges."""
    index = index_video(io.BytesIO(fixtures.CLIP.read_bytes())).frame_index
    plan = make_video_read_plan(index, make_streaming_decode_plan(index, np.array([], dtype=np.int64)), 100)
    assert plan.ranges == ()
    assert plan.start_decode_index == plan.stop_decode_index == 0


def test_decode_reads_one_coalesced_range_with_bounded_buffers() -> None:
    """Selected frames and B-frame dependencies share one bounded streaming range."""
    data = fixtures.BFRAME_CLIP.read_bytes()
    indexed = index_video(io.BytesIO(data))
    targets = np.array([237, 238, 239], dtype=np.int64)
    decode = make_streaming_decode_plan(indexed.frame_index, targets)
    plan = make_video_read_plan(indexed.frame_index, decode, len(data))
    bodies = []
    chunks = []

    class Body(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            assert size > 0
            chunks.append(size)
            return super().read(size)

    def open_range(start: int, end: int) -> Body:
        body = Body(data[start:end])
        bodies.append(body)
        return body

    fetch = Mock(side_effect=open_range)
    expected = {i: pixels for i, (_, pixels) in enumerate(iter_video_frames(data)) if i in targets}
    with RangeReader(len(data), fetch, buffer_size=8192) as source:
        assert source.seek(0, io.SEEK_END) == len(data)
        fetch.assert_not_called()
        source.set_ranges(plan.ranges, file_size=plan.file_size)
        axis = TimeAxis("pts_ns", "media")
        index = Mp4Index(indexed, {axis.field: axis.clock})
        with Mp4Container(source, index=index) as container:
            packets = container.packets(track_id=indexed.metadata.track_id)
            batch = CpuVideoDecoder().decode_indexed(
                packets.read(targets), index=index, positions=targets, time_axis=axis
            )
            with closing(batch.frames()) as frames:
                for position, (_, _, pixels) in zip(targets, frames, strict=True):
                    np.testing.assert_array_equal(pixels, expected[position])
    assert len(plan.ranges) == 1
    start, end = plan.ranges[0]
    fetch.assert_called_once_with(start, end)
    assert all(body.closed for body in bodies)
    assert max(chunks) <= max(8192, int(indexed.frame_index.size.max()))


def test_large_merged_range_is_streamed_through_a_small_buffer() -> None:
    """Read incrementally and close the active response on early exit."""
    size = 16 * 1024 * 1024
    amounts = []

    class Body(io.BytesIO):
        def read(self, amount: int = -1) -> bytes:
            amounts.append(amount)
            assert 0 < amount <= 1024
            return super().read(amount)

    body = Body(b"x" * size)
    fetch = Mock(return_value=body)
    with RangeReader(size, fetch, buffer_size=1024) as source:
        source.set_ranges(((0, size),), file_size=size)
        assert source.read(3) == b"xxx"
        assert source.tell() == 3
    assert body.closed
    assert amounts == [1024]
    fetch.assert_called_once_with(0, size)


def test_range_reader_keeps_merged_gap_reads_on_one_response_and_seeks_over_large_gaps() -> None:
    """Forward reads share a response; backward reads reopen their planned range."""
    data = bytes(range(100))
    bodies = []

    def open_range(start: int, end: int) -> io.BytesIO:
        body = io.BytesIO(data[start:end])
        bodies.append(body)
        return body

    fetch = Mock(side_effect=open_range)
    with RangeReader(len(data), fetch, buffer_size=8) as source:
        source.set_ranges(((10, 30), (70, 80)), file_size=len(data))
        source.seek(10)
        assert source.read(5) == data[10:15]
        source.seek(25)
        assert source.read(5) == data[25:30]
        source.seek(70)
        assert source.read(10) == data[70:80]
        source.seek(10)
        assert source.read(2) == data[10:12]
        source.seek(50)
        with pytest.raises(ValueError, match="outside"):
            source.read(1)
    assert [call.args for call in fetch.call_args_list] == [(10, 30), (70, 80), (10, 30)]
    assert all(body.closed for body in bodies)


def test_truncated_range_is_rejected_and_closed() -> None:
    """An incomplete response cannot silently feed fewer bytes to the decoder."""
    body = io.BytesIO(b"xx")
    with RangeReader(100, Mock(return_value=body), buffer_size=8) as source:
        source.set_ranges(((20, 30),), file_size=100)
        source.seek(20)
        with pytest.raises(EOFError, match="short read"):
            source.read(10)
    assert body.closed


@pytest.mark.parametrize("ranges", [((-1, 10),), ((90, 101),), ((10, 30), (20, 40))])
def test_invalid_planned_ranges_cannot_issue_requests(ranges: tuple[tuple[int, int], ...]) -> None:
    """Malformed plans are rejected before any body is opened."""
    fetch = Mock(side_effect=AssertionError("issued an invalid range request"))
    with RangeReader(100, fetch, buffer_size=8) as source, pytest.raises(ValueError, match="ranges"):
        source.set_ranges(ranges, file_size=100)
    fetch.assert_not_called()


def test_range_binding_validates_source_size_and_cannot_be_replaced() -> None:
    """A stale or replaced read plan fails before any source bytes are requested."""
    fetch = Mock(side_effect=AssertionError("unexpected media request"))
    with RangeReader(100, fetch, buffer_size=8) as source:
        with pytest.raises(ValueError, match="source size"):
            source.set_ranges(((10, 20),), file_size=101)
        source.set_ranges(((10, 20),), file_size=100)
        with pytest.raises(ValueError, match="already bound"):
            source.set_ranges(((30, 40),), file_size=100)
        source.seek(50)
        with pytest.raises(ValueError, match="outside"):
            source.read(1)
    fetch.assert_not_called()
