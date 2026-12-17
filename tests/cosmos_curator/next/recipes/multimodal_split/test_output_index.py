# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained Arrow camera indexes and replay-safe two-payload publication."""

import hashlib
import io
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import attrs
import numpy as np
import pyarrow as pa
import pytest
from pyarrow import ipc

from cosmos_curator.core.utils.storage.s3_client import S3Client
from cosmos_curator.next.recipes.multimodal_split import output_index
from cosmos_curator.next.utils import storage
from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.containers.mp4.index_artifact import read_index_artifact
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.sampling.grid import SamplingGrid
from cosmos_curator.sensors.sampling.spec import SamplingSpec

from .conftest import DEVICE_ORIGIN_NS


@pytest.mark.parametrize("classify", [False, True])
@pytest.mark.parametrize("error_type", [ValueError, KeyError, pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowIOError])
def test_index_content_classification_is_opt_in(
    indexed_camera: tuple[dict, bytes, ClockMap],
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
    *,
    classify: bool,
) -> None:
    """Classify post-read index validation only when explicitly requested."""
    episode, payload, mapping = indexed_camera
    failure = error_type("invalid index")
    monkeypatch.setattr(output_index, "_read_index", Mock(side_effect=failure))
    with pytest.raises(output_index.CameraIndexError if classify else error_type) as caught:
        output_index.require_episode_index(
            episode,
            "front",
            media_payload=payload,
            clock_mapping=mapping,
            classify_content_errors=classify,
        )
    if classify:
        assert str(caught.value) == str(failure)
    else:
        assert caught.value is failure


@pytest.mark.parametrize("failure", [ValueError("storage setup"), PermissionError("denied")])
def test_index_transport_is_outside_content_classification(
    indexed_camera: tuple[dict, bytes, ClockMap],
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
) -> None:
    """Opt-in classification must not consume exceptions raised by index storage reads."""
    episode, payload, mapping = indexed_camera
    monkeypatch.setattr(output_index, "read_media_if_present", Mock(side_effect=failure))
    with pytest.raises(type(failure)) as caught:
        output_index.require_episode_index(
            episode,
            "front",
            media_payload=payload,
            clock_mapping=mapping,
            classify_content_errors=True,
        )
    assert caught.value is failure


@pytest.fixture
def candidate(tmp_path: Path, make_session: Callable[..., Path]) -> tuple[Path, dict[str, Any]]:
    """Build a real encoded camera and its source observations."""
    session = make_session(tmp_path / "input", "session", frames=30)
    local = session / "camera/front.mp4"
    times = np.array([DEVICE_ORIGIN_NS + round(i * 1e9 / 30) for i in range(30)], dtype=np.int64)
    source = attrs.evolve(index_video(io.BytesIO(local.read_bytes())).frame_index, eof_ns=times)
    return local, {
        "destination": str(tmp_path / "out/camera/front.mp4"),
        "uri": str(tmp_path / "out/index/camera/front.mp4.index.arrow"),
        "source_frame_ids": np.arange(30, dtype=np.int64),
        "source_frame_index": source,
        "time_axis": TimeAxis("eof_ns", "sensor_clock"),
        "source_timestamps_ns": times,
        "split_contract_digest": "contract",
        "storage_profile": "default",
    }


def test_index_is_self_contained_and_readable_by_sensor_library(candidate: tuple[Path, dict[str, Any]]) -> None:
    """One Arrow file carries native decoder/seek metadata and original source provenance."""
    local, fields = candidate
    index, payload = output_index.prepare_output_index(local, **fields)
    descriptor = output_index.publish_prepared_output_index(
        index, media=local, index_artifact=payload, storage_profile="default"
    )
    decoded = read_index_artifact(payload)
    assert decoded.media_location == fields["destination"]
    assert decoded.metadata.frame_count == len(decoded.frames) == 30
    assert index.provenance["source_frame_ids"][0].as_py() == list(range(30))
    assert descriptor["index_uri"] == fields["uri"]
    assert descriptor["index_sha256"] == hashlib.sha256(Path(fields["uri"]).read_bytes()).hexdigest()
    actual = {
        p.relative_to(Path(fields["destination"]).parents[1]).as_posix()
        for p in Path(fields["destination"]).parents[1].rglob("*")
        if p.is_file()
    }
    assert actual == {"camera/front.mp4", "index/camera/front.mp4.index.arrow"}
    restored = output_index.find_output_index(fields["destination"], uri=fields["uri"], storage_profile="default")
    assert restored is not None
    assert restored.artifact.frames.equals(decoded.frames)
    assert restored.provenance.equals(index.provenance)
    assert output_index.index_descriptor(restored) == descriptor
    output_index.validate_output_index(restored, storage_profile="default")


def test_sample_recorded_camera_times_in_another_clock(candidate: tuple[Path, dict[str, Any]]) -> None:
    """Sampling follows the supplied original timeline, independently of rewritten MP4 PTS."""
    local, fields = candidate
    labels = fields["source_timestamps_ns"].copy()
    labels[1:] += np.arange(1, len(labels), dtype=np.int64) ** 2 * 1_000_000
    fields["time_axis"] = TimeAxis("pts_ns", "source_pts")
    fields["source_timestamps_ns"] = labels
    index, payload = output_index.prepare_output_index(local, **fields)
    descriptor = output_index.publish_prepared_output_index(
        index, media=local, index_artifact=payload, storage_profile="default"
    )
    offset = 2_000_000_000
    mapping = ClockMap("source_pts", "episode", labels[[0, -1]], labels[[0, -1]] + offset)
    requested = labels[[2, 11, 27]] + offset + 1
    episode = {
        "camera_media": [
            {**descriptor, "camera_key": "front", "media_location": fields["destination"], "timestamp_field": "pts_ns"}
        ],
        "media_contract_version": output_index.MEDIA_CONTRACT_VERSION,
        "timestamp_clock": "episode",
        "start_ns": int(labels[0]) + offset,
        "exclusive_end_ns": int(labels[-1]) + offset + 1,
        "split_contract_digest": fields["split_contract_digest"],
    }
    sampling = SamplingSpec(
        SamplingGrid(
            start_ns=int(requested[0]),
            exclusive_end_ns=episode["exclusive_end_ns"],
            timestamps_ns=requested,
            stride_ns=episode["exclusive_end_ns"] - int(requested[0]),
            duration_ns=episode["exclusive_end_ns"] - int(requested[0]),
        )
    )
    with pytest.raises(ValueError, match="time axis differs"):
        output_index.require_episode_index(episode, "front")
    with output_index.open_episode_camera(episode, "front", clock_mapping=mapping, sampling=sampling) as batch:
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, labels[[2, 11, 27]] + offset)
        np.testing.assert_array_equal(batch.align_timestamps_ns, requested)
        assert batch.clock == "episode"
        assert len(list(batch.frames())) == 3


@pytest.mark.parametrize("outside", ["before", "after"])
def test_episode_rejects_one_outside_observation(candidate: tuple[Path, dict[str, Any]], outside: str) -> None:
    """A valid media/index pair still cannot contribute a frame outside its episode."""
    local, fields = candidate
    index, payload = output_index.prepare_output_index(local, **fields)
    descriptor = output_index.publish_prepared_output_index(
        index, media=local, index_artifact=payload, storage_profile="default"
    )
    times = fields["source_timestamps_ns"]
    episode = {
        "camera_media": [
            {**descriptor, "camera_key": "front", "media_location": fields["destination"], "timestamp_field": "eof_ns"}
        ],
        "media_contract_version": output_index.MEDIA_CONTRACT_VERSION,
        "timestamp_clock": "sensor_clock",
        "start_ns": int(times[0]) + (outside == "before"),
        "exclusive_end_ns": int(times[-1]) + (outside != "after"),
        "split_contract_digest": fields["split_contract_digest"],
    }
    with pytest.raises(ValueError, match="outside its episode interval"):
        output_index.require_episode_index(episode, "front")


def test_successful_publication_does_not_read_back_payloads(
    candidate: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acknowledged writes require no immediate remote visibility."""
    local, fields = candidate
    index, payload = output_index.prepare_output_index(local, **fields)
    checksum = output_index._payload_sha256

    def check_local(path: str, *args: Any, **kwargs: Any) -> str:  # noqa: ANN401 -- checksum boundary
        assert path == str(local)
        return checksum(path, *args, **kwargs)

    monkeypatch.setattr(output_index, "_payload_sha256", check_local)
    output_index.publish_prepared_output_index(index, media=local, index_artifact=payload, storage_profile="default")


@pytest.mark.parametrize("failed_target", ["media", "index"])
def test_retry_after_lost_publication_response(
    candidate: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch, failed_target: str
) -> None:
    """A replay reuses matching immutable payloads after an unacknowledged successful write."""
    local, fields = candidate
    index, payload = output_index.prepare_output_index(local, **fields)
    target = fields["destination"] if failed_target == "media" else fields["uri"]
    write = output_index.write_if_absent

    def lose_response(uri: str, *args: Any, **kwargs: Any) -> bool:  # noqa: ANN401 -- publication boundary
        result = write(uri, *args, **kwargs)
        if uri == target:
            message = "lost response"
            raise ConnectionError(message)
        return result

    monkeypatch.setattr(output_index, "write_if_absent", lose_response)
    with pytest.raises(ConnectionError, match="lost response"):
        output_index.publish_prepared_output_index(
            index, media=local, index_artifact=payload, storage_profile="default"
        )
    assert Path(fields["destination"]).exists()
    assert Path(fields["uri"]).exists() == (failed_target == "index")
    monkeypatch.setattr(output_index, "write_if_absent", write)
    assert output_index.publish_prepared_output_index(
        index, media=local, index_artifact=payload, storage_profile="default"
    ) == output_index.index_descriptor(index)


@pytest.mark.parametrize("conflicting", [False, True])
def test_concurrent_publications_cannot_replace_the_winner(
    candidate: tuple[Path, dict[str, Any]], *, conflicting: bool
) -> None:
    """Identical attempts converge; a different index cannot replace a committed camera."""
    local, fields = candidate
    first = output_index.prepare_output_index(local, **fields)
    second = (
        output_index.prepare_output_index(local, **(fields | {"split_contract_digest": "other"}))
        if conflicting
        else first
    )

    def publish(value: tuple[output_index.CameraIndex, bytes]) -> dict[str, Any]:
        index, payload = value
        return output_index.publish_prepared_output_index(
            index, media=local, index_artifact=payload, storage_profile="default"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish, value) for value in (first, second)]
        successes, failures = [], []
        for future in futures:
            try:
                successes.append(future.result())
            except ValueError as error:
                failures.append(str(error))
    assert len(successes) == (1 if conflicting else 2)
    assert len(failures) == int(conflicting)
    restored = output_index.find_output_index(fields["destination"], uri=fields["uri"], storage_profile="default")
    assert restored is not None
    assert output_index.index_descriptor(restored) == successes[0]


def test_changed_media_cannot_be_reused(candidate: tuple[Path, dict[str, Any]]) -> None:
    """A published index cannot hide corruption of its encoded media."""
    local, fields = candidate
    index, payload = output_index.prepare_output_index(local, **fields)
    output_index.publish_prepared_output_index(index, media=local, index_artifact=payload, storage_profile="default")
    Path(fields["destination"]).write_bytes(b"damaged media")
    with pytest.raises(ValueError, match="checksum"):
        output_index.validate_output_index(index, storage_profile="default")


@pytest.mark.parametrize("defect", ["count", "duplicate", "clock", "backwards", "null", "null_item"])
def test_invalid_provenance_is_rejected(candidate: tuple[Path, dict[str, Any]], defect: str) -> None:
    """Malformed extra columns are rejected without weakening the standard MP4 index reader."""
    local, fields = candidate
    _, payload = output_index.prepare_output_index(local, **fields)
    with ipc.open_file(pa.BufferReader(payload)) as reader:
        table = reader.read_all()
    name, value = {
        "count": ("source_frame_ids", [0]),
        "duplicate": ("source_frame_ids", [0] * 30),
        "clock": ("timestamp_clock", ""),
        "null": ("source_frame_ids", None),
        "null_item": ("source_timestamps_ns", [None] * 30),
        "backwards": ("source_timestamps_ns", fields["source_timestamps_ns"][::-1]),
    }[defect]
    field = table.schema.field(name)
    table = table.set_column(table.schema.get_field_index(name), field, pa.array([value], type=field.type))
    sink = io.BytesIO()
    with ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    with pytest.raises(ValueError, match=r"provenance|sorted in ascending"):
        output_index._read_index(sink.getvalue(), uri=fields["uri"])


def test_retry_checksum_streams_s3_through_a_bounded_read_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remote conflict checks never require an unbounded body allocation."""
    payload = b"video" * 1024**2

    class BoundedBody(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            assert 0 < size <= 1024**2
            return super().read(size)

    client = Mock(spec=S3Client)
    client.s3 = Mock()
    client.s3.get_object.return_value = {
        "Body": BoundedBody(payload),
        "ContentLength": len(payload),
        "ResponseMetadata": {"HTTPStatusCode": 200, "RetryAttempts": 0},
    }
    monkeypatch.setattr(storage, "get_storage_client", lambda *_a, **_k: client)
    assert output_index._payload_sha256("s3://bucket/clip.mp4", "default") == hashlib.sha256(payload).hexdigest()
