# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: SLF001 -- the container and packet producer share source ownership.
"""Indexed MP4 packet production over a borrowed binary source."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from threading import RLock
from types import MappingProxyType
from typing import BinaryIO, Self

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.containers.mp4.decode_plan import make_streaming_decode_plan
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.contracts import Packet, StreamMetadata, TimeAxis, VideoPacketTiming, _time_axis_clocks


@dataclass(frozen=True)
class Mp4PacketProducer:
    """Indexed encoded packets with codec timing and stable source identity."""

    _container: "Mp4Container"
    index: Mp4Index

    def scan(self) -> Iterator[Packet]:
        """Yield every encoded sample in decode order."""
        yield from self._packets(0)

    def read(self, positions: npt.NDArray[np.int64]) -> Iterator[Packet]:
        """Read from the preceding keyframe through the last selected packet; decoders flush delayed frames.

        The selection is copied now, while the decode plan is built on first iteration, so a
        caller that reads only timestamps never needs one.
        """
        return self._read_from(np.array(positions, dtype=np.int64, copy=True))

    def _read_from(self, positions: npt.NDArray[np.int64]) -> Iterator[Packet]:
        plan = make_streaming_decode_plan(self.index.video.frame_index, positions)
        if plan.preceding_keyframe_idx is None:
            return
        stop = int(np.max(self.index.observation_ids[positions])) + 1
        yield from self._packets(plan.preceding_keyframe_idx, stop=stop)

    def _packets(self, start: int, *, stop: int | None = None) -> Iterator[Packet]:
        frame_index, metadata = self.index.video.frame_index, self.index.video.metadata
        stream = StreamMetadata(metadata.track_id, f"track:{metadata.track_id}", metadata.codec_name)
        time_base = Fraction(frame_index.time_base_num, frame_index.time_base_den)
        for frame_id in range(start, len(frame_index) if stop is None else stop):
            offset, size = int(frame_index.offset[frame_id]), int(frame_index.size[frame_id])
            dts = int(frame_index.dts_ticks[frame_id])
            composition_offset = (
                0
                if frame_index.composition_offset_ticks is None
                else int(frame_index.composition_offset_ticks[frame_id])
            )
            timestamps = {
                field: int(
                    (self.index.timelines[field] if field in self.index.timelines else getattr(frame_index, field))[
                        frame_id
                    ]
                )
                for field in self.index.time_axes
            }
            yield Packet(
                data=self._container._read(offset, size),
                metadata=stream,
                timestamps_ns=MappingProxyType(timestamps),
                sequence=frame_id,
                identity=frame_id,
                video_timing=VideoPacketTiming(
                    dts, dts + composition_offset, time_base, bool(frame_index.is_keyframe[frame_id])
                ),
            )


class Mp4Container:
    """Borrow a seekable MP4 source and use or lazily build its video index."""

    def __init__(
        self,
        source: BinaryIO,
        *,
        index: Mp4Index | None = None,
        time_axes: Sequence[TimeAxis] | None = None,
    ) -> None:
        """Use an existing index, or build the first video track's index with declared clocks."""
        if not source.readable() or not source.seekable():
            msg = "MP4 source must be readable and seekable"
            raise ValueError(msg)
        if index is not None and time_axes is not None:
            msg = "time_axes must be declared in the supplied index"
            raise ValueError(msg)
        self._time_axes = _time_axis_clocks(time_axes or ())
        self._source = source
        self._index = index
        self._size = source.seek(0, 2)
        self._lock = RLock()
        self._closed = False

    @property
    def index(self) -> Mp4Index:
        """The supplied index, or one built and cached on first access."""
        with self._lock:
            self._require_open()
            if self._index is None:
                # shortcut: indexing visits every MP4 box; optimize discovery if remote rebuild latency matters.
                self._index = Mp4Index(index_video(self._source), self._time_axes)
            return self._index

    def packets(self, *, track_id: int) -> Mp4PacketProducer:
        """Bind the indexed native track ID."""
        index = self.index
        if track_id != index.video.metadata.track_id:
            msg = f"index describes track {index.video.metadata.track_id}, not {track_id}"
            raise ValueError(msg)
        return Mp4PacketProducer(self, index)

    def _require_open(self) -> None:
        if self._closed:
            msg = "MP4 container is closed"
            raise ValueError(msg)

    def _read(self, offset: int, size: int) -> bytes:
        self._require_open()
        if offset < 0 or size <= 0 or size > self._size - offset:
            msg = f"indexed packet range [{offset}, {offset + size}) exceeds source size {self._size}"
            raise ValueError(msg)
        with self._lock:
            if self._source.tell() != offset:
                self._source.seek(offset)
            data = self._source.read(size)
        if len(data) != size:
            msg = f"short MP4 packet read: expected {size} bytes at {offset}, got {len(data)}"
            raise ValueError(msg)
        return data

    def close(self) -> None:
        """Close container access without closing its borrowed source."""
        self._closed = True

    def __enter__(self) -> Self:
        """Enter while container access is open."""
        self._require_open()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Release container access, retaining caller source ownership."""
        self.close()
