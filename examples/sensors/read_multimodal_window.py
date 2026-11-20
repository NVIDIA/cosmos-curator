# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001 -- standalone example script.
"""Read or write one source-time window across an indexed camera, GPS, IMU, and egotrajectory."""

import argparse
import hashlib
import json
from collections import deque
from collections.abc import Generator, Mapping
from contextlib import ExitStack, closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO, cast

import attrs
import lance
import numpy as np
import numpy.typing as npt
import pyarrow as pa
from loguru import logger
from PIL import Image

from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.core.utils.storage.storage_utils import (
    get_lance_storage_options,
    get_storage_client,
    path_to_prefix,
)
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.next.utils.storage import open_reader
from cosmos_curator.next.utils.uris import normalize_location
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.index import McapIndex
from cosmos_curator.sensors.containers.mcap.index_artifact import McapIndexArtifact, read_index_artifact
from cosmos_curator.sensors.containers.mcap.index_artifact import write_index_artifact as write_mcap_index
from cosmos_curator.sensors.containers.mcap.writer import slice_mcap_index, write_mcap_window
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.containers.mp4.index_artifact import FRAME_INDEX_SCHEMA, Mp4IndexArtifact
from cosmos_curator.sensors.containers.mp4.index_artifact import read_index_artifact as read_mp4_index
from cosmos_curator.sensors.containers.mp4.index_artifact import write_index_artifact as write_mp4_index
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.containers.mp4.writer import write_mp4
from cosmos_curator.sensors.contracts import Decoder, TimeAxis
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sampling.window import window_positions
from cosmos_curator.sensors.sensor import Sensor

_DECODERS: dict[str, tuple[str, type[GpsData | ImuData | EgoTrajectory]]] = {
    "gps-protobuf": ("gps", GpsData),
    "imu-protobuf": ("imu", ImuData),
    "egotrajectory-protobuf": ("egotrajectory", EgoTrajectory),
}
_REQUIRED_STREAMS = frozenset({"camera", "gps", "imu", "egotrajectory"})


@dataclass(frozen=True)
class _McapInput:
    source: BinaryIO
    index: McapIndex
    channel_id: int
    decoder: Decoder[Any, Any]


def _source_stat(uri: str, client: StorageClient | None) -> tuple[int, str | None]:
    if client is not None:
        stat = client.stat(path_to_prefix(uri))
        if stat.size_bytes is None:
            msg = f"source metadata omitted its size: {uri}"
            raise ValueError(msg)
        return stat.size_bytes, stat.etag
    stat_local = Path(uri).stat()
    return stat_local.st_size, str(stat_local.st_mtime_ns)


def _common_window(
    sensors: Mapping[str, Sensor[Any, Any]], *, offset_ns: int, duration_ns: int
) -> tuple[int, int, dict[str, dict[str, int]]]:
    if offset_ns < 0 or duration_ns <= 0:
        msg = "offset must be nonnegative and duration must be positive"
        raise ValueError(msg)
    if set(sensors) != _REQUIRED_STREAMS:
        msg = f"expected camera, GPS, IMU, and egotrajectory; missing {sorted(_REQUIRED_STREAMS - sensors.keys())}"
        raise ValueError(msg)
    clocks = {name: sensor.time_axis.clock for name, sensor in sensors.items()}
    if len(set(clocks.values())) != 1:
        msg = f"a shared window requires matching declared clocks: {clocks}"
        raise ValueError(msg)
    coverage = {name: {"first_ns": sensor.start_ns, "last_ns": sensor.end_ns} for name, sensor in sensors.items()}
    first = max(value["first_ns"] for value in coverage.values())
    last = min(value["last_ns"] for value in coverage.values())
    if first > last:
        msg = f"sensor timelines have no common coverage: {coverage}"
        raise ValueError(msg)
    start, end = first + offset_ns, first + offset_ns + duration_ns
    if end > last + 1 or end > np.iinfo(np.int64).max:
        msg = "requested window exceeds the common source-time coverage"
        raise ValueError(msg)
    return start, end, coverage


def _mcap_sensors(
    catalog: str, session_uri: str, *, profile: str, client: StorageClient | None, resources: ExitStack
) -> tuple[dict[str, Sensor[Any, Any]], dict[str, str], dict[str, _McapInput]]:
    dataset = lance.dataset(catalog, storage_options=get_lance_storage_options(catalog, profile_name=profile))
    prefix = (session_uri.rstrip("/") + "/").replace("'", "''")
    rows = dataset.to_table(
        columns=["source_uri", "source_size_bytes", "source_revision", "index_uri", "error_stage", "error_message"],
        filter=f"starts_with(source_uri, '{prefix}')",
    ).to_pylist()
    sensors: dict[str, Sensor[Any, Any]] = {}
    sources = {}
    inputs = {}
    for row in rows:
        if row["error_stage"] is not None or not row["index_uri"]:
            msg = f"MCAP catalog has a failed source {row['source_uri']}: {row['error_message']}"
            raise ValueError(msg)
        with open_reader(row["index_uri"], storage_profile=profile) as artifact_source:
            artifact = read_index_artifact(artifact_source.read())
        contract = artifact.content_contract
        if contract["indexing_version"] != 1:
            msg = "this example requires MCAP indexing_version 1"
            raise ValueError(msg)
        selected = [entry for entry in contract["streams"] if entry["extractor_id"] in _DECODERS]
        if not selected:
            continue
        size, revision = _source_stat(row["source_uri"], client)
        if (size, revision) != (row["source_size_bytes"], row["source_revision"]):
            msg = f"source changed since MCAP catalog publication: {row['source_uri']}"
            raise ValueError(msg)
        artifact.validate_compatibility(
            source_id=row["source_uri"], source_size_bytes=size, source_revision=revision, content_contract=contract
        )
        index = artifact.mcap_index()
        source = resources.enter_context(open_reader(row["source_uri"], storage_profile=profile, client=client))
        container = resources.enter_context(McapContainer(cast("BinaryIO", source), index=index))
        for entry in selected:
            role, data_type = _DECODERS[entry["extractor_id"]]
            if role in sensors:
                msg = f"ambiguous {role} stream in session; found more than one indexed channel"
                raise ValueError(msg)
            if entry["extractor_version"] != "1" or set(entry["configuration"]) != {"mapping"}:
                msg = f"unsupported extractor configuration: {entry['extractor_id']}"
                raise ValueError(msg)
            stream = index.stream_indexes[entry["channel_id"]]
            if "sensor_timestamp_ns" not in stream.time_axes:
                msg = f"{role} index has no sensor_timestamp_ns timeline"
                raise ValueError(msg)
            decoder = ProtobufDecoder(
                entry["configuration"]["mapping"],
                data_type=data_type,
                time_axes=[TimeAxis(field, clock) for field, clock in stream.time_axes.items()],
            )
            sensors[role] = Sensor(
                packets=container.packets(channel_id=entry["channel_id"]),
                decoder=decoder,
                time_axis=TimeAxis("sensor_timestamp_ns", stream.time_axes["sensor_timestamp_ns"]),
            )
            sources[role] = row["source_uri"]
            inputs[role] = _McapInput(cast("BinaryIO", source), index, entry["channel_id"], decoder)
    return sensors, sources, inputs


def _summary(batch: Any, *, start_ns: int, end_ns: int) -> dict[str, Any]:  # noqa: ANN401 -- heterogeneous sensor batches.
    timestamps = batch.sensor_timestamps_ns
    before, inside, after = (
        timestamps < start_ns,
        (timestamps >= start_ns) & (timestamps < end_ns),
        timestamps >= end_ns,
    )
    return {
        "selected_count": len(timestamps),
        "inside_count": int(inside.sum()),
        "before_count": int(before.sum()),
        "after_count": int(after.sum()),
        "before_timestamp_ns": int(timestamps[before].max()) if np.any(before) else None,
        "after_timestamp_ns": int(timestamps[after].min()) if np.any(after) else None,
        "timestamps_ns": timestamps.tolist(),
    }


def _fields(batch: Any) -> dict[str, Any]:  # noqa: ANN401 -- heterogeneous sensor batches.
    return {
        field.name: {
            "shape": list(value.shape),
            "dtype": value.dtype.str,
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
        if isinstance(value, np.ndarray)
        else value
        for field in attrs.fields(type(batch))
        for value in [getattr(batch, field.name)]
    }


def _consume_camera(
    batch: CameraData, output: Path, *, start_ns: int, end_ns: int, fps: Fraction | None = None
) -> list[dict[str, Any]]:
    frames = []

    def pixels() -> Generator[npt.NDArray[np.uint8]]:
        preview_saved = False
        with closing(batch.frames()) as decoded:
            for reference_ns, source_ns, frame in decoded:
                if reference_ns != source_ns:
                    msg = "source reads must preserve camera timestamps"
                    raise ValueError(msg)
                digest = hashlib.sha256()
                for pixel_row in frame:
                    digest.update(pixel_row)
                frames.append({"timestamp_ns": source_ns, "shape": list(frame.shape), "sha256": digest.hexdigest()})
                if not preview_saved and start_ns <= source_ns < end_ns:
                    Image.fromarray(frame).save(output / "camera.png")
                    preview_saved = True
                yield frame

    with closing(pixels()) as decoded:
        if fps is None:
            deque(decoded, maxlen=0)
        else:
            with (output / "camera.mp4").open("xb") as sink:
                write_mp4(decoded, sink, fps=fps)
    if len(frames) != len(batch.sensor_timestamps_ns):
        msg = "decoded frame count does not match the selected camera timestamps"
        raise ValueError(msg)
    return frames


def _write_mcap_clip(  # noqa: PLR0913 -- source, selection, and expected decoded output.
    source: _McapInput,
    destination: Path,
    *,
    time_axis: TimeAxis,
    start_ns: int,
    end_ns: int,
    expected_fields: dict[str, Any],
) -> dict[str, Any]:
    with destination.open("xb") as sink:
        channels = write_mcap_window(
            source.source,
            sink,
            index=source.index,
            time_axes={source.channel_id: time_axis},
            start_ns=start_ns,
            exclusive_end_ns=end_ns,
        )
    channel_id = channels[source.channel_id]
    with destination.open("rb") as written:
        index = slice_mcap_index(
            written,
            index=source.index,
            channel_ids=channels,
            time_axes={source.channel_id: time_axis},
            start_ns=start_ns,
            exclusive_end_ns=end_ns,
        )
    artifact = McapIndexArtifact.from_index(
        index, source_id=str(destination.resolve()), source_revision=str(destination.stat().st_mtime_ns)
    )
    index_path = destination.with_suffix(".mcap.index.arrow")
    with index_path.open("xb") as sink:
        write_mcap_index(artifact, sink)
    restored = read_index_artifact(index_path.read_bytes())
    with destination.open("rb") as written, McapContainer(written, index=restored.mcap_index()) as container:
        sensor = Sensor(packets=container.packets(channel_id=channel_id), decoder=source.decoder, time_axis=time_axis)
        batch = next(sensor.read(start_ns, end_ns), None)
        if batch is None:
            batch = source.decoder.batch([], time_axis=time_axis)
        if _fields(batch) != expected_fields:
            msg = f"MCAP clip round trip changed decoded measurements: {destination}"
            raise ValueError(msg)
    return {"uri": str(destination), "index_uri": str(index_path), "channel_ids": channels, "verified": True}


def _camera_output(  # noqa: PLR0913 -- source provenance, window, and decoded frame report.
    index: Mp4Index,
    output: Path,
    frames: list[dict[str, Any]],
    *,
    source_uri: str,
    time_axis: TimeAxis,
    start_ns: int,
    end_ns: int,
) -> dict[str, Any]:
    destination = output / "camera.mp4"
    positions = window_positions(index.timestamps_ns(time_axis), start_ns, end_ns)
    source_ids = index.observation_ids[positions]
    with destination.open("rb") as written:
        video = index_video(written)
    if len(video.frame_index) != len(source_ids) or len(frames) != len(source_ids):
        msg = "encoded camera frame count differs from the source selection"
        raise ValueError(msg)
    decode_to_presentation = np.argsort(video.frame_index.pts_sort_order)
    columns = []
    measurement_fields = {"eof_ns", "sof_ns", "moe_ns"}
    for field in FRAME_INDEX_SCHEMA:
        values = getattr(video.frame_index, field.name)
        if field.name in measurement_fields:
            source_times = getattr(index.video.frame_index, field.name)
            values = None if source_times is None else source_times[source_ids][decode_to_presentation]
        columns.append(pa.nulls(len(frames), type=field.type) if values is None else pa.array(values, type=field.type))
    axes = {time_axis.field: time_axis.clock} if time_axis.field in measurement_fields else {}
    artifact = Mp4IndexArtifact(
        metadata=video.metadata,
        moov_bytes=video.moov_bytes,
        moofs=(),
        frames=pa.Table.from_arrays(columns, schema=FRAME_INDEX_SCHEMA),
        media_location=str(destination.resolve()),
        media_size_bytes=destination.stat().st_size,
        content_contract={
            "writer": "sensors-v2-source-window-v1",
            "source_uri": source_uri,
            "source_time_axis": {"field": time_axis.field, "clock": time_axis.clock},
            "time_axes": {**axes, "pts_ns": "output_media_clock"},
        },
    )
    index_path = output / "camera.mp4.index.arrow"
    with index_path.open("xb") as sink:
        write_mp4_index(artifact, sink)
    restored = read_mp4_index(index_path.read_bytes())
    output_index = Mp4Index(restored.indexed_video(), restored.content_contract["time_axes"])
    if time_axis.field in axes:
        read_axis, start, end = time_axis, start_ns, end_ns
        if output_index.timestamps_ns(time_axis).tolist() != [frame["timestamp_ns"] for frame in frames]:
            msg = "camera index round trip changed source timestamps"
            raise ValueError(msg)
    else:
        read_axis = TimeAxis("pts_ns", "output_media_clock")
        times = output_index.timestamps_ns(read_axis)
        start, end = int(times.min()), int(times.max()) + 1
    with destination.open("rb") as written, Mp4Container(written, index=output_index) as container:
        sensor: Sensor[Any, CameraData] = Sensor(
            packets=container.packets(track_id=video.metadata.track_id), decoder=CpuVideoDecoder(), time_axis=read_axis
        )
        (batch,) = sensor.read(start, end)
        with closing(batch.frames()) as decoded:
            for frame_id, source_id, report, (_, _, pixels) in zip(
                output_index.observation_ids, source_ids, frames, decoded, strict=True
            ):
                if list(pixels.shape) != report["shape"]:
                    msg = "camera round trip changed frame geometry"
                    raise ValueError(msg)
                digest = hashlib.sha256()
                for row in pixels:
                    digest.update(row)
                report.update(
                    source_frame_id=int(source_id),
                    output_frame_id=int(frame_id),
                    output_pts_ns=int(video.frame_index.pts_ns[frame_id]),
                    output_sha256=digest.hexdigest(),
                )
    return {"uri": str(destination), "index_uri": str(index_path), "verified": True, "lossy": True}


def read_window(  # noqa: PLR0913 -- explicit inputs for a standalone catalog example.
    *,
    mp4_catalog: str,
    mcap_catalog: str,
    session_uri: str,
    camera_uri: str,
    camera_clock: str,
    output: Path,
    offset_ns: int = 60_000_000_000,
    duration_ns: int = 1_000_000_000,
    camera_time_field: str = "eof_ns",
    storage_profile: str = "default",
    write_clip: bool = False,
) -> dict[str, Any]:
    """Read a shared source interval, optionally writing and verifying a local clip."""
    output = output.resolve()
    if output.exists():
        msg = f"output directory already exists: {output}"
        raise FileExistsError(msg)
    session_uri, camera_uri = normalize_location(session_uri), normalize_location(camera_uri)
    if not camera_uri.startswith(session_uri.rstrip("/") + "/"):
        msg = "camera source must be inside the selected session"
        raise ValueError(msg)
    client = get_storage_client(session_uri, profile_name=storage_profile)
    with ExitStack() as resources:
        sensors, sources, mcap_inputs = _mcap_sensors(
            mcap_catalog, session_uri, profile=storage_profile, client=client, resources=resources
        )
        lookup = Mp4IndexLookup.open_required(mp4_catalog, storage_profile=storage_profile)
        size, _ = _source_stat(camera_uri, client)
        video_index = lookup.require_indexed_video_for(
            camera_uri, storage_profile=storage_profile, media_size_bytes=size, client=client
        )
        axis = TimeAxis(camera_time_field, camera_clock)
        source = resources.enter_context(open_reader(camera_uri, storage_profile=storage_profile, client=client))
        camera_index = Mp4Index(video_index, {axis.field: axis.clock})
        container = resources.enter_context(Mp4Container(cast("BinaryIO", source), index=camera_index))
        sensors["camera"] = Sensor(
            packets=container.packets(track_id=video_index.metadata.track_id), decoder=CpuVideoDecoder(), time_axis=axis
        )
        sources["camera"] = camera_uri
        start, end, coverage = _common_window(sensors, offset_ns=offset_ns, duration_ns=duration_ns)
        if not len(window_positions(camera_index.timestamps_ns(axis), start, end)):
            msg = "requested interval contains no camera frames"
            raise ValueError(msg)
        output.mkdir(parents=True, exist_ok=False)
        report: dict[str, Any] = {
            "session_uri": session_uri,
            "mp4_catalog": mp4_catalog,
            "mcap_catalog": mcap_catalog,
            "start_ns": start,
            "exclusive_end_ns": end,
            "coverage": coverage,
            "streams": {},
        }
        for role, sensor in sensors.items():
            batch = next(sensor.read(start, end), None)
            if batch is None:
                batch = mcap_inputs[role].decoder.batch([], time_axis=sensor.time_axis)
            summary = _summary(batch, start_ns=start, end_ns=end)
            summary.update(
                source_uri=sources[role], time_axis={"field": sensor.time_axis.field, "clock": sensor.time_axis.clock}
            )
            if isinstance(batch, CameraData):
                fps = Fraction(video_index.metadata.avg_frame_rate_num, video_index.metadata.avg_frame_rate_den)
                summary["frames"] = _consume_camera(
                    batch, output, start_ns=start, end_ns=end, fps=fps if write_clip else None
                )
                if write_clip:
                    summary["output"] = _camera_output(
                        camera_index,
                        output,
                        summary["frames"],
                        source_uri=camera_uri,
                        time_axis=axis,
                        start_ns=start,
                        end_ns=end,
                    )
            else:
                summary["fields"] = _fields(batch)
                if write_clip:
                    summary["output"] = _write_mcap_clip(
                        mcap_inputs[role],
                        output / f"{role}.mcap",
                        time_axis=sensor.time_axis,
                        start_ns=start,
                        end_ns=end,
                        expected_fields=summary["fields"],
                    )
            report["streams"][role] = summary
    (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    """Read catalog-backed source measurements and save a report plus a camera preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mp4-catalog", required=True)
    parser.add_argument("--mcap-catalog", required=True)
    parser.add_argument("--session-uri", required=True)
    parser.add_argument("--camera-uri", required=True)
    parser.add_argument("--camera-clock", required=True, help="Declared clock domain of the chosen camera timeline")
    parser.add_argument("--camera-time-field", default="eof_ns")
    parser.add_argument("--offset-seconds", type=int, default=60, help="Offset from the beginning of common coverage")
    parser.add_argument("--duration-seconds", type=int, default=1)
    parser.add_argument("--storage-profile", default="default")
    parser.add_argument(
        "--write-clip", action="store_true", help="Write and reopen an MP4 and three MCAP source windows"
    )
    parser.add_argument("--output", type=Path, required=True, help="New local output directory")
    args = parser.parse_args()
    if args.offset_seconds < 0 or args.duration_seconds <= 0:
        parser.error("offset must be nonnegative and duration must be positive")
    report = read_window(
        mp4_catalog=args.mp4_catalog,
        mcap_catalog=args.mcap_catalog,
        session_uri=args.session_uri,
        camera_uri=args.camera_uri,
        camera_clock=args.camera_clock,
        output=args.output,
        offset_ns=args.offset_seconds * 1_000_000_000,
        duration_ns=args.duration_seconds * 1_000_000_000,
        camera_time_field=args.camera_time_field,
        storage_profile=args.storage_profile,
        write_clip=args.write_clip,
    )
    counts = {
        name: {key: stream[key] for key in ("inside_count", "before_count", "after_count")}
        for name, stream in report["streams"].items()
    }
    logger.info(
        "{} [{}, {}): {}",
        "Wrote and verified" if args.write_clip else "Read",
        report["start_ns"],
        report["exclusive_end_ns"],
        counts,
    )


if __name__ == "__main__":
    main()
