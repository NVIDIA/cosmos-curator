# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare indexed and scanned MCAP windows using cached source data for index construction.

Run each mode in a fresh process. Both modes retain the same index to define identical
half-open windows; scan mode ignores it when reading. Query metrics exclude index construction.
RSS samples cover the query phase at 10 ms intervals; Linux VmHWM includes the entire process.
SDK body bytes exclude HTTP/TLS overhead and socket read-ahead below the SDK.
"""

import argparse
import hashlib
import json
import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, BinaryIO, cast
from unittest.mock import patch

import attrs
import boto3
import mcap.stream_reader as mcap_stream
import numpy as np
import psutil
import smart_open
from botocore.config import Config
from loguru import logger

from benchmarks.sensors.cloud_io_benchmark import IOStats, _CountingBinaryStream, _install_s3_hook, _uninstall_s3_hook
from benchmarks.sensors.composable_camera_benchmark import _count_body, _peak_rss_bytes
from cosmos_curator.sensors.containers.mcap import container as mcap
from cosmos_curator.sensors.containers.mcap.index import McapIndex
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index
from cosmos_curator.sensors.contracts import Decoder, TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sampling.nearest import timestamp_distance_ns
from cosmos_curator.sensors.sensor import Sensor

_MAPPINGS = Path(__file__).resolve().parents[2] / "cosmos_curator/sensors/examples"
_DATA_TYPES: dict[str, type[GpsData | ImuData | EgoTrajectory]] = {
    "gps": GpsData,
    "imu": ImuData,
    "egotrajectory": EgoTrajectory,
}


def _fingerprints(batch: Any) -> dict[str, object]:  # noqa: ANN401 -- heterogeneous sensor batch types
    result = {}
    for field in attrs.fields(type(batch)):
        value = getattr(batch, field.name)
        result[field.name] = (
            {
                "shape": list(value.shape),
                "dtype": value.dtype.str,
                "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
            }
            if isinstance(value, np.ndarray)
            else value
        )
    return result


def _queries(first: int, last: int) -> list[tuple[str, int, int]]:
    duration = min(1_000_000_000, last - first)
    middle = first + (last - first) // 2
    return [
        ("start", first, first + duration),
        ("middle", middle, middle + duration),
        ("overlap-middle", middle + duration // 2, middle + duration + duration // 2),
        ("repeat-middle", middle, middle + duration),
        ("end", last + 1 - duration, last + 1),
    ]


@contextmanager
def _rss_samples() -> Iterator[list[int]]:
    process = psutil.Process()
    samples = [process.memory_info().rss]
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(0.01):
            samples.append(process.memory_info().rss)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()
        samples.append(process.memory_info().rss)


@contextmanager
def _decompressions(totals: Counter[str]) -> Iterator[None]:
    original = mcap_stream.get_chunk_data_stream

    def measured(chunk: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- MCAP's untyped function
        result = original(chunk, *args, **kwargs)
        totals["chunks"] += 1
        totals["uncompressed_bytes"] += chunk.uncompressed_size
        return result

    with (
        patch.object(mcap_stream, "get_chunk_data_stream", side_effect=measured),
        patch.object(mcap, "get_chunk_data_stream", side_effect=measured),
    ):
        yield


def _counters(stats: IOStats, totals: Counter[str]) -> dict[str, int]:
    return {
        "python_read_bytes": stats.bytes_read,
        "python_read_calls": stats.read_calls,
        "python_seek_calls": stats.seek_calls,
        "s3_get_requests_including_retries": stats.s3_request_count,
        "s3_body_bytes": totals["body_bytes"],
        "chunks_decompressed": totals["chunks"],
        "uncompressed_chunk_bytes": totals["uncompressed_bytes"],
    }


@contextmanager
def _source(location: str, stats: IOStats, totals: Counter[str]) -> Iterator[BinaryIO]:
    with ExitStack() as resources:
        if location.startswith("s3://"):
            client = boto3.client(
                "s3", config=Config(connect_timeout=10, read_timeout=20, retries={"total_max_attempts": 2})
            )
            resources.callback(client.close)
            hook = _install_s3_hook(client, stats)
            resources.callback(_uninstall_s3_hook, client, hook)
            body_hook = partial(_count_body, totals)
            client.meta.events.register("after-call.s3.GetObject", body_hook)
            resources.callback(client.meta.events.unregister, "after-call.s3.GetObject", body_hook)
            source = resources.enter_context(smart_open.open(location, "rb", transport_params={"client": client}))
        else:
            source = resources.enter_context(Path(location).open("rb"))
        yield cast("BinaryIO", _CountingBinaryStream(source, stats))


def _measure_queries(
    args: argparse.Namespace, index: McapIndex, decoder: Decoder[Any, Any], axis: TimeAxis
) -> dict[str, object]:
    times = index.stream_indexes[args.channel_id].timestamps_ns(axis)
    stats, totals = IOStats(), Counter[str]()
    cases = []
    started = perf_counter()
    with (
        _rss_samples() as memory,
        _source(args.read_source or str(args.source), stats, totals) as source,
        mcap.McapContainer(source, index=index if args.mode == "indexed" else None) as container,
    ):
        sensor = Sensor(packets=container.packets(channel_id=args.channel_id), decoder=decoder, time_axis=axis)
        with _decompressions(totals):
            for label, start_ns, end_ns in _queries(int(times[0]), int(times[-1])):
                before = _counters(stats, totals)
                query_started = perf_counter()
                batch = next(sensor.read(start_ns, end_ns), None)
                if batch is None:
                    batch = decoder.batch([], time_axis=axis)
                fields = _fingerprints(batch)
                case = {
                    "name": label,
                    "start_ns": start_ns,
                    "exclusive_end_ns": end_ns,
                    "rows": len(batch.sensor_timestamps_ns),
                    "elapsed_seconds": perf_counter() - query_started,
                    "counters": {key: value - before[key] for key, value in _counters(stats, totals).items()},
                    "fields": fields,
                }
                memory.append(psutil.Process().memory_info().rss)
                cases.append(case)
                logger.info("{} {}: {} rows in {:.3f}s", args.mode, label, case["rows"], case["elapsed_seconds"])
    return {
        "elapsed_seconds": perf_counter() - started,
        "sampled_peak_rss_bytes": max(memory),
        "rss_before_queries_bytes": memory[0],
        "counters_including_source_open": _counters(stats, totals),
        "cases": cases,
    }


def main() -> None:
    """Build a measurement index, measure source-window reads, and save value fingerprints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, type=Path, help="Cached, unchanged local MCAP used to build the index"
    )
    parser.add_argument("--read-source", help="Optional S3 URI or local path for measured queries")
    parser.add_argument("--modality", choices=tuple(_DATA_TYPES), required=True)
    parser.add_argument("--channel-id", type=int, default=1)
    parser.add_argument("--mode", choices=("indexed", "scan"), required=True)
    parser.add_argument("--output", required=True, type=Path, help="New local JSON result file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    axis = TimeAxis("sensor_timestamp_ns", f"recorded_{args.modality}_clock")
    decoder = ProtobufDecoder(
        _MAPPINGS / f"{args.modality}_protobuf_mapping.yaml",
        data_type=_DATA_TYPES[args.modality],
        time_axes=[axis, TimeAxis("log_time_ns", "recorded_log_clock")],
    )
    stats, totals = IOStats(), Counter[str]()
    started = perf_counter()
    with _source(str(args.source), stats, totals) as source, _decompressions(totals):
        index = build_mcap_index(source, decoders={args.channel_id: decoder})
    stream = index.stream_indexes[args.channel_id]
    times = stream.timestamps_ns(axis)
    assert len(times) > 1
    assert np.all(times[1:] > times[:-1])
    index_build = {"elapsed_seconds": perf_counter() - started, "counters": _counters(stats, totals)}
    logger.info("Built {} index: {} observations in {:.3f}s", args.modality, len(times), index_build["elapsed_seconds"])
    result = {
        "mode": args.mode,
        "modality": args.modality,
        "source": str(args.source.resolve()),
        "read_source": args.read_source or str(args.source.resolve()),
        "source_size": index.source_size,
        "schema": stream.metadata.schema_name,
        "observation_count": len(times),
        "duration_seconds": (int(times[-1]) - int(times[0])) / 1e9,
        "log_equals_sensor_count": int(np.count_nonzero(stream.timelines["log_time_ns"] == times)),
        "max_log_sensor_distance_ns": int(np.max(timestamp_distance_ns(stream.timelines["log_time_ns"], times))),
        "index_build": index_build,
        "queries": _measure_queries(args, index, decoder, axis),
        "lifetime_peak_rss_bytes": _peak_rss_bytes(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    logger.info("Saved {}", args.output)


if __name__ == "__main__":
    main()
