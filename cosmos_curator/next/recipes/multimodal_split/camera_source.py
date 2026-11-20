# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan and serve coalesced MP4 packet ranges in original file coordinates."""

import io
from bisect import bisect_right
from collections.abc import Buffer, Callable, Iterator
from contextlib import contextmanager
from typing import BinaryIO

import attrs
import numpy as np

from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.next.utils.storage import byte_range_source
from cosmos_curator.sensors.containers.mp4.decode_plan import StreamingDecodePlan
from cosmos_curator.sensors.containers.mp4.errors import InvalidFrameByteRangeError
from cosmos_curator.sensors.containers.mp4.index import Mp4FrameIndex
from cosmos_curator.sensors.containers.mp4.sample_validation import check_sample_data_range

DEFAULT_RANGE_BUFFER_BYTES = 8 * 1024 * 1024


@attrs.frozen
class VideoReadPlan:
    """Decode rows [start, stop) and sorted, disjoint half-open byte ranges containing their packets."""

    file_size: int
    start_decode_index: int
    stop_decode_index: int
    ranges: tuple[tuple[int, int], ...]


# shortcut: the 64 KiB merge gap is provisional; tune it from measured S3 request and byte costs.
def make_video_read_plan(
    index: Mp4FrameIndex, decode_plan: StreamingDecodePlan, file_size: int, *, max_gap_bytes: int = 64 * 1024
) -> VideoReadPlan:
    """Include the preceding keyframe and decode dependencies, merging overlaps and bounded byte gaps."""
    if file_size < 0 or max_gap_bytes < 0:
        msg = "file_size and max_gap_bytes must be nonnegative"
        raise ValueError(msg)
    if not len(decode_plan.frame_indices):
        return VideoReadPlan(file_size, 0, 0, ())
    rows = index.pts_sort_order[decode_plan.frame_indices]
    start = decode_plan.preceding_keyframe_idx
    stop = int(np.max(rows)) + 1
    if start is None or not 0 <= start < stop <= len(index):
        msg = "decode plan has invalid packet bounds"
        raise ValueError(msg)
    packets = []
    for row in range(start, stop):
        offset, size = int(index.offset[row]), int(index.size[row])
        check_sample_data_range(offset, size, file_size)
        if size == 0:
            msg = f"frame index {row} has an empty packet"
            raise InvalidFrameByteRangeError(msg)
        packets.append((offset, offset + size))
    ranges: list[tuple[int, int]] = []
    for offset, end in sorted(packets):
        if ranges and offset - ranges[-1][1] <= max_gap_bytes:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((offset, end))
    return VideoReadPlan(file_size, start, stop, tuple(ranges))


class _RangeStream(io.RawIOBase):
    def __init__(self, file_size: int, open_range: Callable[[int, int], BinaryIO]) -> None:
        self.file_size = file_size
        self.open_range = open_range
        self.ranges: tuple[tuple[int, int], ...] | None = None
        self.starts: list[int] = []
        self._pos = 0
        self._body: BinaryIO | None = None
        self._body_pos = -1
        self._range_index = -1

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        self._checkClosed()
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._checkClosed()
        if whence not in (io.SEEK_SET, io.SEEK_CUR, io.SEEK_END):
            msg = f"invalid whence {whence}"
            raise ValueError(msg)
        pos = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.file_size}[whence]
        if pos < 0:
            msg = "negative seek position"
            raise ValueError(msg)
        self._pos = pos
        return pos

    def readinto(self, buffer: Buffer) -> int:
        self._checkClosed()
        target = memoryview(buffer).cast("B")
        if not len(target) or self._pos >= self.file_size:
            return 0
        index = bisect_right(self.starts, self._pos) - 1
        if self.ranges is None or index < 0 or self._pos >= self.ranges[index][1]:
            msg = f"read at {self._pos} is outside the read plan"
            raise ValueError(msg)
        end = self.ranges[index][1]
        if self._body is None or index != self._range_index or self._pos < self._body_pos:
            if self._body is not None:
                self._body.close()
            self._body = self.open_range(self._pos, end)
            self._body_pos, self._range_index = self._pos, index
        # A seek across interleaved bytes within a merged range keeps the response open.
        while self._body_pos < self._pos:
            skipped = self._body.read(min(len(target), self._pos - self._body_pos))
            if not skipped:
                msg = "short read while advancing a selected range"
                raise EOFError(msg)
            self._body_pos += len(skipped)
        data = self._body.read(min(len(target), end - self._pos))
        if not data:
            msg = "short read within a selected range"
            raise EOFError(msg)
        target[: len(data)] = data
        self._pos += len(data)
        self._body_pos = self._pos
        return len(data)

    def close(self) -> None:
        if self._body is not None:
            self._body.close()
            self._body = None
        super().close()


class RangeReader(io.BufferedReader):
    """Read only planned byte ranges; one streaming response and a bounded buffer are retained."""

    def __init__(self, file_size: int, open_range: Callable[[int, int], BinaryIO], *, buffer_size: int) -> None:
        """Keep range requests lazy; seeks and size probes perform no media reads."""
        self._ranges = _RangeStream(file_size, open_range)
        super().__init__(self._ranges, buffer_size=buffer_size)

    def set_ranges(self, ranges: tuple[tuple[int, int], ...], *, file_size: int) -> None:
        """Bind sorted, disjoint half-open ranges before reading; the observed size must match."""
        if self._ranges.ranges is not None or file_size != self._ranges.file_size:
            msg = "read ranges are already bound or describe a different source size"
            raise ValueError(msg)
        previous_end = 0
        for start, end in ranges:
            if not previous_end <= start < end <= file_size:
                msg = "read ranges must be sorted, disjoint, and within the source"
                raise ValueError(msg)
            previous_end = end
        self._ranges.ranges = ranges
        self._ranges.starts = [start for start, _end in ranges]


@contextmanager
def open_range_reader(
    uri: str, *, client: StorageClient | None, read_buffer_bytes: int | None = None
) -> Iterator[RangeReader]:
    """Serve planned camera ranges through a bounded, caller-owned stream."""
    file_size, open_range = byte_range_source(uri, client=client)
    with RangeReader(file_size, open_range, buffer_size=read_buffer_bytes or DEFAULT_RANGE_BUFFER_BYTES) as source:
        yield source
