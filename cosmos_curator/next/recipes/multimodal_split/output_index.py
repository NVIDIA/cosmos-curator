# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained camera indexes, published after their MP4 payloads."""

import hashlib
import io
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast

import attrs
import numpy as np
import numpy.typing as npt
import pyarrow as pa
from pyarrow import ipc

from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.next.recipes.mp4_index.config import ResolvedMp4IndexConfig
from cosmos_curator.next.recipes.mp4_index.contracts import make_video_id
from cosmos_curator.next.recipes.mp4_index.processing import process_one_video
from cosmos_curator.next.recipes.multimodal_split.identities import MEDIA_CONTRACT_VERSION
from cosmos_curator.next.recipes.multimodal_split.records import resolve_camera_media
from cosmos_curator.next.utils.storage import open_reader, read_media_if_present, write_if_absent
from cosmos_curator.next.utils.uris import normalize_location
from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.index import Mp4FrameIndex, Mp4Index
from cosmos_curator.sensors.containers.mp4.index_artifact import (
    FRAME_INDEX_SCHEMA,
    Mp4IndexArtifact,
    read_index_artifact,
    write_index_artifact,
)
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data._validation import require_nondecreasing
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sensor import Sensor

PROVENANCE_SCHEMA = pa.schema(
    [
        pa.field("source_frame_ids", pa.large_list(pa.field("item", pa.int64(), nullable=False)), nullable=False),
        pa.field("source_timestamps_ns", pa.large_list(pa.field("item", pa.int64(), nullable=False)), nullable=False),
        pa.field("timestamp_field", pa.string(), nullable=False),
        pa.field("timestamp_clock", pa.string(), nullable=False),
        pa.field("media_sha256", pa.string(), nullable=False),
        pa.field("split_contract_digest", pa.string(), nullable=False),
    ]
)


@dataclass(frozen=True)
class CameraIndex:
    """A standard MP4 index and its recipe provenance from the same Arrow file."""

    uri: str
    artifact: Mp4IndexArtifact
    provenance: pa.Table
    sha256: str


class CameraIndexError(ValueError):
    """Index-content failure classified within opted-in content checks.

    Storage reads and setup outside those checks propagate unchanged. The
    content wrapper also classifies any ValueError raised inside its scope.
    """


@contextmanager
def _camera_index_content(*, enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return
    try:
        yield
    except (ValueError, KeyError, pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowIOError) as exc:
        raise CameraIndexError(str(exc)) from exc


def _payload_sha256(location: str, storage_profile: str, *, client: StorageClient | None = None) -> str:
    with open_reader(location, storage_profile=storage_profile, read_buffer_bytes=1024 * 1024, client=client) as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _read_index(data: bytes, *, uri: str) -> CameraIndex:
    artifact = read_index_artifact(data)
    if artifact.content_contract.get("multimodal_split") != {"media_contract_version": MEDIA_CONTRACT_VERSION}:
        msg = f"Camera index has an incompatible split contract: {uri}"
        raise ValueError(msg)
    with ipc.open_file(pa.BufferReader(data)) as source:
        table = source.read_all()
    for field in PROVENANCE_SCHEMA:
        if field.name not in table.column_names or not table.schema.field(field.name).equals(field):
            msg = f"Camera index is missing valid provenance: {field.name}"
            raise ValueError(msg)
    provenance = table.select(PROVENANCE_SCHEMA.names)
    if any(provenance[name].null_count for name in provenance.column_names) or any(
        pa.compute.list_flatten(provenance[name]).null_count for name in ("source_frame_ids", "source_timestamps_ns")
    ):
        msg = "Camera index provenance must describe every encoded frame without nulls"
        raise ValueError(msg)
    row = provenance.to_pylist()[0]
    ids = np.asarray(row["source_frame_ids"], dtype=np.int64)
    times = np.asarray(row["source_timestamps_ns"], dtype=np.int64)
    if (
        not artifact.metadata.frame_count
        or len(ids) != artifact.metadata.frame_count
        or len(times) != len(ids)
        or np.any(ids < 0)
        or len(np.unique(ids)) != len(ids)
        or not all(
            row[name] for name in ("timestamp_field", "timestamp_clock", "media_sha256", "split_contract_digest")
        )
    ):
        msg = "Camera index provenance must describe every encoded frame"
        raise ValueError(msg)
    require_nondecreasing("source_timestamps_ns", times)
    if row["timestamp_field"] in {"eof_ns", "sof_ns", "moe_ns"}:
        indexed = Mp4Index(artifact.indexed_video(), {row["timestamp_field"]: row["timestamp_clock"]})
        if not np.array_equal(indexed.timestamps_ns(TimeAxis(row["timestamp_field"], row["timestamp_clock"])), times):
            msg = "Camera index sensor times differ from its provenance"
            raise ValueError(msg)
    return CameraIndex(uri, artifact, provenance, hashlib.sha256(data).hexdigest())


def find_output_index(media_location: str, *, uri: str, storage_profile: str) -> CameraIndex | None:
    """Read a completed camera index; a missing index is an unfinished publication."""
    data = read_media_if_present(uri, storage_profile=storage_profile)
    if data is None:
        return None
    index = _read_index(data, uri=uri)
    if index.artifact.media_location != normalize_location(media_location):
        msg = "Camera index identifies different media"
        raise ValueError(msg)
    return index


def index_descriptor(index: CameraIndex) -> dict[str, Any]:
    """Describe the media and exact self-contained index bytes for a canonical camera record."""
    return {
        "media_size_bytes": index.artifact.media_size_bytes,
        "media_sha256": index.provenance["media_sha256"][0].as_py(),
        "index_uri": index.uri,
        "index_sha256": index.sha256,
    }


def validate_output_index(index: CameraIndex, *, storage_profile: str, client: StorageClient | None = None) -> None:
    """Require matching media bytes before an index is reused or opened."""
    expected = index.provenance["media_sha256"][0].as_py()
    if _payload_sha256(index.artifact.media_location, storage_profile, client=client) != expected:
        msg = "Camera media differs from its index checksum"
        raise ValueError(msg)


def prepare_output_index(  # noqa: PLR0913 -- encoded media and original source observations.
    local: Path,
    *,
    destination: str,
    uri: str,
    source_frame_ids: npt.NDArray[np.int64],
    source_frame_index: Mp4FrameIndex,
    time_axis: TimeAxis,
    source_timestamps_ns: npt.NDArray[np.int64],
    split_contract_digest: str,
    storage_profile: str,
) -> tuple[CameraIndex, bytes]:
    """Build a standard MP4 index with source provenance in additional Arrow columns."""
    config = ResolvedMp4IndexConfig.model_validate(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {"uris": [str(local)], "container_kind": "nonfragmented"},
            "output": {"path": str(local.parent / "index")},
        }
    )
    result = process_one_video({"media_location": str(local), "video_id": make_video_id(str(local))}, config=config)
    if result["status"] != "success":
        msg = f"Could not index output MP4: {result['error_message']}"
        raise ValueError(msg)
    artifact = read_index_artifact(Path(result["index_location"]).read_bytes())
    frames = artifact.indexed_video().frame_index
    if len(source_frame_ids) != len(frames) or len(source_timestamps_ns) != len(frames):
        msg = "Output index frame count differs from the selected source observations"
        raise ValueError(msg)
    table = artifact.frames
    decode_to_presentation = np.argsort(frames.pts_sort_order)
    for name in ("eof_ns", "sof_ns", "moe_ns"):
        values = getattr(source_frame_index, name)
        field = FRAME_INDEX_SCHEMA.field(name)
        selected = (
            pa.nulls(len(frames), type=field.type)
            if values is None
            else pa.array(
                values[source_frame_ids][decode_to_presentation],
                type=field.type,
            )
        )
        table = table.set_column(table.schema.get_field_index(name), field, selected)
    axes = {time_axis.field: time_axis.clock} if time_axis.field in {"eof_ns", "sof_ns", "moe_ns"} else {}
    artifact = attrs.evolve(
        artifact,
        frames=table,
        media_location=normalize_location(destination),
        media_last_modified=None,
        media_etag=None,
        content_contract={
            **artifact.content_contract,
            "time_axes": {**axes, "pts_ns": "output_media_clock"},
            "multimodal_split": {"media_contract_version": MEDIA_CONTRACT_VERSION},
        },
    )
    sink = io.BytesIO()
    write_index_artifact(artifact, sink)
    with ipc.open_file(pa.BufferReader(sink.getvalue())) as reader:
        output = reader.read_all()
    provenance = pa.Table.from_pylist(
        [
            {
                "source_frame_ids": source_frame_ids,
                "source_timestamps_ns": source_timestamps_ns,
                "timestamp_field": time_axis.field,
                "timestamp_clock": time_axis.clock,
                "media_sha256": _payload_sha256(str(local), storage_profile),
                "split_contract_digest": split_contract_digest,
            }
        ],
        schema=PROVENANCE_SCHEMA,
    )
    for field in PROVENANCE_SCHEMA:
        output = output.append_column(field, provenance[field.name])
    sink = io.BytesIO()
    with ipc.new_file(sink, output.schema) as writer:
        writer.write_table(output)
    payload = sink.getvalue()
    return _read_index(payload, uri=uri), payload


def publish_prepared_output_index(
    index: CameraIndex,
    *,
    media: bytes | Path,
    index_artifact: bytes,
    storage_profile: str,
    client: StorageClient | None = None,
) -> dict[str, Any]:
    """Publish media first and its immutable index last, with no readback on acknowledged writes."""
    for target, payload, expected in (
        (index.artifact.media_location, media, index.provenance["media_sha256"][0].as_py()),
        (index.uri, index_artifact, index.sha256),
    ):
        actual = (
            _payload_sha256(str(payload), storage_profile)
            if isinstance(payload, Path)
            else hashlib.sha256(payload).hexdigest()
        )
        if actual != expected:
            msg = f"Output payload differs from its prepared index: {target}"
            raise ValueError(msg)
        if (
            not write_if_absent(target, payload, storage_profile=storage_profile, client=client)
            and _payload_sha256(target, storage_profile, client=client) != expected
        ):
            msg = f"Output payload already exists with different bytes: {target}"
            raise ValueError(msg)
    return index_descriptor(index)


def require_episode_index(  # noqa: C901, PLR0912, PLR0913 -- explicit source, clock, and error policy.
    episode: dict[str, Any],
    camera_key: str,
    *,
    storage_profile: str = "default",
    clock_mapping: ClockMapping | None = None,
    media_payload: bytes | None = None,
    classify_content_errors: bool = False,
) -> CameraIndex:
    """Load and validate the canonical camera's exact index and source time axis.

    Content classification is opt-in; legacy callers retain original exception
    types. Storage reads always propagate their own failures.
    """
    camera = resolve_camera_media(episode, camera_key)
    data = read_media_if_present(camera["index_uri"], storage_profile=storage_profile)
    with _camera_index_content(enabled=classify_content_errors):
        if data is None:
            msg = f"Missing output index for {camera['media_location']}"
            raise ValueError(msg)
        index = _read_index(data, uri=camera["index_uri"])
        if index.artifact.media_location != normalize_location(camera["media_location"]):
            msg = "Camera index identifies different media"
            raise ValueError(msg)
        descriptor = index_descriptor(index)
        if descriptor != {name: camera[name] for name in descriptor}:
            msg = "Camera index differs from its canonical descriptor"
            raise ValueError(msg)
        row = index.provenance.to_pylist()[0]
        if episode.get("media_contract_version") != MEDIA_CONTRACT_VERSION:
            msg = "Episode media contract predates self-contained camera indexes"
            raise ValueError(msg)
        clock = row["timestamp_clock"]
        if clock_mapping is not None:
            if clock_mapping.source_clock != clock:
                msg = "Camera mapping source clock differs from its index"
                raise ValueError(msg)
            clock = clock_mapping.target_clock
        if clock != episode["timestamp_clock"] or row["timestamp_field"] != camera["timestamp_field"]:
            msg = "Camera index time axis differs from its episode"
            raise ValueError(msg)
        times = np.asarray(row["source_timestamps_ns"], dtype=np.int64)
        if clock_mapping is not None:
            times = clock_mapping.map(times)
        if np.any(times < episode["start_ns"]) or np.any(times >= episode["exclusive_end_ns"]):
            msg = "Camera index contains observations outside its episode interval"
            raise ValueError(msg)
        if row["split_contract_digest"] != episode["split_contract_digest"]:
            msg = "Camera index split contract differs from its episode"
            raise ValueError(msg)
    if media_payload is None:
        actual_sha256 = _payload_sha256(index.artifact.media_location, storage_profile)
        with _camera_index_content(enabled=classify_content_errors):
            if actual_sha256 != index.provenance["media_sha256"][0].as_py():
                msg = "Camera media differs from its index checksum"
                raise ValueError(msg)
    elif (
        len(media_payload) != camera["media_size_bytes"]
        or hashlib.sha256(media_payload).hexdigest() != camera["media_sha256"]
    ):
        msg = "Camera media differs from its canonical descriptor"
        with _camera_index_content(enabled=classify_content_errors):
            raise ValueError(msg)
    return index


def recorded_camera_index(index: CameraIndex) -> tuple[Mp4Index, TimeAxis]:
    """Expose original frame times as an additional timeline without changing playback PTS."""
    video = index.artifact.indexed_video()
    axis = TimeAxis("source_timestamps_ns", index.provenance["timestamp_clock"][0].as_py())
    times = np.asarray(index.provenance["source_timestamps_ns"][0].as_py(), dtype=np.int64)
    decode_times = np.empty_like(times)
    decode_times[video.frame_index.pts_sort_order] = times
    return Mp4Index(video, {axis.field: axis.clock}, {axis.field: decode_times}), axis


@contextmanager
def open_episode_camera(  # noqa: PLR0913 -- episode identity, storage, and explicit sampling policy.
    episode: dict[str, Any],
    camera_key: str,
    *,
    storage_profile: str = "default",
    clock_mapping: ClockMapping | None = None,
    sampling: SamplingSpec | None = None,
    policy: NearestTimestampPolicy | None = None,
) -> Iterator[CameraData]:
    """Read source-labeled frames directly from the camera's standalone Arrow index."""
    camera = resolve_camera_media(episode, camera_key)
    index = require_episode_index(episode, camera_key, storage_profile=storage_profile, clock_mapping=clock_mapping)
    output_index, axis = recorded_camera_index(index)
    with (
        open_reader(camera["media_location"], storage_profile=storage_profile) as stream,
        Mp4Container(
            cast("BinaryIO", stream),
            index=output_index,
        ) as container,
    ):
        sensor: Sensor[object, CameraData] = Sensor(
            packets=container.packets(track_id=output_index.video.metadata.track_id),
            decoder=CpuVideoDecoder(),
            time_axis=axis,
            clock_mapping=clock_mapping,
            sampler=NearestTimestampSampler(),
        )
        batches = (
            sensor.read(episode["start_ns"], episode["exclusive_end_ns"])
            if sampling is None
            else sensor.sample(sampling, policy=policy or NearestTimestampPolicy())
        )
        with closing(batches):
            (batch,) = batches
            yield batch
