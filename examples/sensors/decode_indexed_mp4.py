# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001 -- standalone example script.
"""Yield and save camera frames using a supplied MP4 index and the composable Sensor."""

import argparse
import io
import json
import math
from contextlib import closing
from pathlib import Path
from time import perf_counter
from typing import BinaryIO, cast

import numpy as np
import smart_open
from loguru import logger
from PIL import Image

from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.containers.mp4.index_artifact import read_index_artifact
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.sampling.grid import SamplingGrid
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sensor import Sensor


class _CountedSource(io.BufferedIOBase):
    def __init__(self, source: BinaryIO) -> None:
        super().__init__()
        self._source = source
        self.bytes_read = 0
        self.read_calls = 0

    def readable(self) -> bool:
        return self._source.readable()

    def seekable(self) -> bool:
        return self._source.seekable()

    def tell(self) -> int:
        return self._source.tell()

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        return self._source.seek(offset, whence)

    def read(self, size: int = -1) -> bytes:
        data = self._source.read(size)
        self.bytes_read += len(data)
        self.read_calls += 1
        return data


def main() -> None:
    """Load an index, sample requested offsets, and save exact decoded RGB arrays as PNGs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, help="Local or remote .mp4.index.arrow artifact")
    parser.add_argument("--output", required=True, type=Path, help="New local output directory")
    parser.add_argument("--offset-seconds", nargs="+", type=float, default=[60.0, 120.0, 180.0])
    args = parser.parse_args()
    if any(not math.isfinite(offset) or offset < 0 for offset in args.offset_seconds):
        parser.error("offsets must be finite and nonnegative")
    started = perf_counter()
    with smart_open.open(args.index, "rb") as source:
        index_bytes = source.read()
    artifact = read_index_artifact(index_bytes)
    # This names the stored camera timeline; it does not assert synchronization with another sensor.
    axis = TimeAxis("eof_ns", "recorded_camera_clock")
    index = Mp4Index(artifact.indexed_video(), {axis.field: axis.clock})
    timeline = index.timestamps_ns(axis)
    origin = int(timeline[0])
    requested = [origin + round(offset * 1_000_000_000) for offset in args.offset_seconds]
    if any(timestamp > int(timeline[-1]) for timestamp in requested):
        parser.error("requested offset is beyond the indexed camera timeline")
    args.output.mkdir(parents=True, exist_ok=False)
    frames = []
    with smart_open.open(artifact.media_location, "rb") as source:
        counted = _CountedSource(source)
        with Mp4Container(cast("BinaryIO", counted), index=index) as video:
            camera: Sensor[None, CameraData] = Sensor(
                packets=video.packets(track_id=artifact.metadata.track_id),
                decoder=CpuVideoDecoder(),
                time_axis=axis,
                sampler=NearestTimestampSampler(),
            )
            assert camera.start_ns == origin
            assert counted.bytes_read == 0
            for number, (offset, timestamp) in enumerate(zip(args.offset_seconds, requested, strict=True)):
                spec = SamplingSpec(
                    SamplingGrid(
                        start_ns=timestamp,
                        exclusive_end_ns=timestamp + 1,
                        timestamps_ns=np.array([timestamp], dtype=np.int64),
                        stride_ns=1,
                        duration_ns=1,
                    )
                )
                before_bytes = counted.bytes_read
                decode_started = perf_counter()
                (batch,) = camera.sample(spec, policy=NearestTimestampPolicy())
                assert counted.bytes_read == before_bytes
                with closing(batch.frames()) as decoded:
                    reference_ns, source_ns, pixels = next(decoded)
                    decode_seconds = perf_counter() - decode_started
                    assert pixels.shape == (artifact.metadata.height, artifact.metadata.width, 3)
                    assert pixels.dtype == np.uint8
                    assert reference_ns == timestamp
                    image_path = args.output / f"frame-{number:03d}-{offset:g}s.png"
                    Image.fromarray(pixels).save(image_path)
                frame = {
                    "path": str(image_path.resolve()),
                    "requested_offset_seconds": offset,
                    "reference_timestamp_ns": reference_ns,
                    "source_timestamp_ns": source_ns,
                    "decode_seconds": decode_seconds,
                    "encoded_packet_bytes": counted.bytes_read - before_bytes,
                }
                frames.append(frame)
                logger.info("Decoded frame: {}", frame)
        packet_bytes, packet_reads = counted.bytes_read, counted.read_calls
    result = {
        "index_location": args.index,
        "media_location": artifact.media_location,
        "media_size_bytes": artifact.media_size_bytes,
        "index_bytes": len(index_bytes),
        "width": artifact.metadata.width,
        "height": artifact.metadata.height,
        "indexed_frame_count": len(index.video.frame_index),
        "time_axis": {"field": axis.field, "clock": axis.clock},
        "encoded_packet_bytes": packet_bytes,
        "packet_reads": packet_reads,
        "elapsed_seconds": perf_counter() - started,
        "frames": frames,
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    logger.info("Saved {} decoded frames and result.json in {}", len(frames), args.output)


if __name__ == "__main__":
    main()
