# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure indexed camera decoding with SDK GET/body counters and per-process peak RSS.

Run each workload in a fresh process. Index loading is excluded from elapsed time and
request counts. Peak RSS is Linux procfs VmHWM for the whole process, including imports.
Response-body bytes exclude HTTP/TLS overhead and socket read-ahead below the SDK.
"""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, BinaryIO, cast

import boto3
import numpy as np
import numpy.typing as npt
import smart_open
from botocore.config import Config
from loguru import logger
from smart_open.s3 import DEFAULT_BUFFER_SIZE

from benchmarks.sensors.cloud_io_benchmark import IOStats, _CountingBinaryStream, _install_s3_hook, _uninstall_s3_hook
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


def _pixel_hash(pixels: npt.NDArray[np.uint8]) -> str:
    digest = hashlib.sha256()
    for row in pixels:
        digest.update(row)
    return digest.hexdigest()


def _batches(camera: Sensor[None, CameraData], workload: str, duration_s: int) -> Iterator[CameraData]:
    start_ns = camera.start_ns
    if workload == "continuous":
        yield from camera.read(start_ns + 60_000_000_000, start_ns + (60 + duration_s) * 1_000_000_000)
    else:
        for offset_s in (60, 120, 180):
            timestamp = start_ns + offset_s * 1_000_000_000
            spec = SamplingSpec(
                SamplingGrid(
                    start_ns=timestamp,
                    exclusive_end_ns=timestamp + 1,
                    timestamps_ns=np.array([timestamp], dtype=np.int64),
                    stride_ns=1,
                    duration_ns=1,
                )
            )
            yield from camera.sample(spec, policy=NearestTimestampPolicy())


def _count_body(totals: Counter[str], parsed: dict[str, Any], **_kwargs: Any) -> None:  # noqa: ANN401 -- boto3 event payload
    body = parsed.get("Body")
    if body is None:
        return
    original_read, original_readinto = body.read, body.readinto

    def read(*args: Any, **kwargs: Any) -> bytes:  # noqa: ANN401 -- StreamingBody read signature
        data: bytes = original_read(*args, **kwargs)
        totals["body_bytes"] += len(data)
        return data

    def readinto(buffer: Any) -> int:  # noqa: ANN401 -- writable buffer protocol
        count: int = original_readinto(buffer)
        totals["body_bytes"] += count
        return count

    body.read, body.readinto = read, readinto


def _decode(camera: Sensor[None, CameraData], workload: str, duration_s: int) -> list[dict[str, int | str]]:
    frames: list[dict[str, int | str]] = []
    for batch in _batches(camera, workload, duration_s):
        with closing(batch.frames()) as decoded:
            for (reference_ns, source_ns, pixels), expected_ref, expected_source in zip(
                decoded, batch.align_timestamps_ns, batch.sensor_timestamps_ns, strict=True
            ):
                assert (reference_ns, source_ns) == (int(expected_ref), int(expected_source))
                frames.append(
                    {
                        "reference_ns": reference_ns,
                        "source_ns": source_ns,
                        "sha256": _pixel_hash(pixels),
                    }
                )
        logger.info("Decoded {} frames", len(frames))
    return frames


def _peak_rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    msg = "Linux procfs VmHWM is unavailable"
    raise RuntimeError(msg)


def main() -> None:
    """Save frame hashes, request counts, consumed response bytes, latency, and peak RSS."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, help="Local or remote .mp4.index.arrow artifact")
    parser.add_argument("--workload", required=True, choices=("continuous", "sparse"))
    parser.add_argument("--duration-seconds", type=int, default=2, help="Continuous window length")
    parser.add_argument("--source-buffer-bytes", type=int, default=DEFAULT_BUFFER_SIZE)
    parser.add_argument("--output", required=True, type=Path, help="New JSON result file")
    args = parser.parse_args()
    if args.source_buffer_bytes <= 0 or args.duration_seconds <= 0:
        parser.error("source buffer size and continuous duration must be positive")
    if args.output.exists():
        parser.error("output already exists")
    with smart_open.open(args.index, "rb") as source:
        artifact = read_index_artifact(source.read())
    if not artifact.media_location.startswith("s3://"):
        parser.error("this benchmark measures S3 media sources")
    axis = TimeAxis("eof_ns", "recorded_camera_clock")
    index = Mp4Index(artifact.indexed_video(), {axis.field: axis.clock})
    times = index.timestamps_ns(axis)
    end_offset_s = 180 if args.workload == "sparse" else 60 + args.duration_seconds
    if int(times[-1]) - int(times[0]) < end_offset_s * 1_000_000_000:
        parser.error("the camera timeline does not cover the requested workload")
    stats = IOStats()
    totals: Counter[str] = Counter()

    count_body = partial(_count_body, totals)

    client = boto3.client("s3", config=Config(connect_timeout=10, read_timeout=20, retries={"total_max_attempts": 2}))
    hook = _install_s3_hook(client, stats)
    client.meta.events.register("after-call.s3.GetObject", count_body)
    started = perf_counter()
    try:
        with smart_open.open(
            artifact.media_location, "rb", transport_params={"client": client, "buffer_size": args.source_buffer_bytes}
        ) as source:
            counted = _CountingBinaryStream(source, stats)
            with Mp4Container(cast("BinaryIO", counted), index=index) as video:
                camera: Sensor[None, CameraData] = Sensor(
                    packets=video.packets(track_id=artifact.metadata.track_id),
                    decoder=CpuVideoDecoder(),
                    time_axis=axis,
                    sampler=NearestTimestampSampler(),
                )
                assert stats.read_calls == 0
                frames = _decode(camera, args.workload, args.duration_seconds)
    finally:
        _uninstall_s3_hook(client, hook)
        client.meta.events.unregister("after-call.s3.GetObject", count_body)
        client.close()
    assert frames
    assert stats.s3_request_count > 0
    assert totals["body_bytes"] >= stats.bytes_read
    result = {
        "workload": args.workload,
        "media_location": artifact.media_location,
        "source_buffer_bytes": args.source_buffer_bytes,
        "continuous_duration_seconds": args.duration_seconds,
        "elapsed_seconds": perf_counter() - started,
        "python_read_calls": stats.read_calls,
        "python_read_bytes": stats.bytes_read,
        "python_seek_calls": stats.seek_calls,
        "s3_get_requests_including_retries": stats.s3_request_count,
        "s3_body_bytes": totals["body_bytes"],
        "peak_rss_bytes": _peak_rss_bytes(),
        "frames": frames,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    logger.info("Saved {}", args.output)
    logger.info("{}", {key: value for key, value in result.items() if key != "frames"})


if __name__ == "__main__":
    main()
