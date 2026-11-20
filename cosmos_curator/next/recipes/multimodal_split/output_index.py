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
            msg = "Camera index acquisition times differ from its provenance"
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


def require_episode_index(episode: dict[str, Any], camera_key: str, *, storage_profile: str = "default") -> CameraIndex:
    """Load and validate the canonical camera's exact index and source time axis."""
    camera = resolve_camera_media(episode, camera_key)
    index = find_output_index(camera["media_location"], uri=camera["index_uri"], storage_profile=storage_profile)
    if index is None:
        msg = f"Missing output index for {camera['media_location']}"
        raise ValueError(msg)
    descriptor = index_descriptor(index)
    if descriptor != {name: camera[name] for name in descriptor}:
        msg = "Camera index differs from its canonical descriptor"
        raise ValueError(msg)
    row = index.provenance.to_pylist()[0]
    if episode.get("media_contract_version") != MEDIA_CONTRACT_VERSION:
        msg = "Episode media contract predates self-contained camera indexes"
        raise ValueError(msg)
    if row["timestamp_clock"] != episode["timestamp_clock"] or row["timestamp_field"] != camera["timestamp_field"]:
        msg = "Camera index time axis differs from its episode"
        raise ValueError(msg)
    times = np.asarray(row["source_timestamps_ns"], dtype=np.int64)
    if np.any(times < episode["start_ns"]) or np.any(times >= episode["exclusive_end_ns"]):
        msg = "Camera index contains observations outside its episode interval"
        raise ValueError(msg)
    if row["split_contract_digest"] != episode["split_contract_digest"]:
        msg = "Camera index split contract differs from its episode"
        raise ValueError(msg)
    validate_output_index(index, storage_profile=storage_profile)
    return index


@contextmanager
def open_episode_camera(
    episode: dict[str, Any], camera_key: str, *, storage_profile: str = "default"
) -> Iterator[CameraData]:
    """Read source-labeled frames directly from the camera's standalone Arrow index."""
    camera = resolve_camera_media(episode, camera_key)
    index = require_episode_index(episode, camera_key, storage_profile=storage_profile)
    labels = np.asarray(index.provenance["source_timestamps_ns"][0].as_py(), dtype=np.int64)
    indexed = index.artifact.indexed_video()
    axis = TimeAxis("pts_ns", "output_media_clock")
    output_index = Mp4Index(indexed, {axis.field: axis.clock})
    times = output_index.timestamps_ns(axis)
    with (
        open_reader(camera["media_location"], storage_profile=storage_profile) as stream,
        Mp4Container(
            cast("BinaryIO", stream),
            index=output_index,
        ) as container,
    ):
        sensor: Sensor[object, CameraData] = Sensor(
            packets=container.packets(track_id=indexed.metadata.track_id),
            decoder=CpuVideoDecoder(),
            time_axis=axis,
        )
        (batch,) = sensor.read(int(times.min()), int(times.max()) + 1)
        with closing(batch.frames()) as frames:
            yield CameraData(
                labels,
                labels,
                walk=(
                    (int(labels[position]), int(labels[position]), pixels)
                    for position, (_, _, pixels) in enumerate(frames)
                ),
            )
