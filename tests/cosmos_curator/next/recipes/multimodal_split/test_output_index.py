# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic publication of one immutable camera-index receipt."""

import hashlib
import io
import shutil
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import lance
import numpy as np
import pyarrow as pa
import pytest
import tenacity

from cosmos_curator.core.sensors.mp4.index_artifact import read_index_artifact
from cosmos_curator.core.utils.storage.s3_client import S3Client
from cosmos_curator.next.recipes.mp4_index.lance_sink import open_or_create_manifest_table
from cosmos_curator.next.recipes.multimodal_split import output_index, storage
from cosmos_curator.next.utils import storage as storage_utils

from .conftest import DEVICE_ORIGIN_NS


def _publish(local: Path, **fields: Any) -> dict[str, Any]:  # noqa: ANN401 -- fixture receipt fields
    """Prepare and publish the compressed payloads passed between production actors."""
    table, index_artifact = output_index.prepare_output_index(local, **fields)
    return output_index.publish_prepared_output_index(
        table, media=local.read_bytes(), index_artifact=index_artifact, storage_profile=fields["storage_profile"]
    )


def test_receipt_fingerprint_uses_values_not_unused_buffer_contents(
    output_candidate: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lance may normalize unused bytes without changing a receipt's values."""
    original = output_index.result_table
    candidates = []

    def noncanonical_buffer(*args: Any, **kwargs: Any) -> pa.Table:  # noqa: ANN401 -- same table-builder signature
        table = original(*args, **kwargs)
        value = table["index_location"][0].as_py().encode()
        column = pa.Array.from_buffers(
            pa.large_string(),
            1,
            [None, pa.py_buffer(np.array([0, len(value)], dtype=np.int64)), pa.py_buffer(value + b"unused")],
        )
        table = table.set_column(table.schema.get_field_index("index_location"), "index_location", column)
        candidates.append(table.select(output_index.OUTPUT_INDEX_SCHEMA.names).cast(output_index.OUTPUT_INDEX_SCHEMA))
        return table

    monkeypatch.setattr(output_index, "result_table", noncanonical_buffer)
    local, fields = output_candidate
    descriptor = _publish(local, **fields)
    committed = output_index.find_output_index(fields["destination"], uri=fields["uri"], storage_profile="default")
    assert committed is not None
    assert committed.equals(candidates[0])
    assert output_index._digest(committed) == output_index._digest(candidates[0])
    assert output_index._digest(committed) == output_index._digest(pa.concat_tables([committed.slice(0, 0), committed]))
    assert descriptor == output_index.index_descriptor(committed, uri=fields["uri"])


def test_successful_camera_commit_does_not_require_readback(
    output_candidate: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An acknowledged commit remains successful when a fresh lookup cannot see it yet."""
    local, fields = output_candidate
    readback = Mock(side_effect=AssertionError("successful commit must not read its receipt back"))
    monkeypatch.setattr(output_index, "find_output_index", readback)
    descriptor = _publish(local, **fields)
    readback.assert_not_called()
    committed = lance.dataset(fields["uri"]).to_table()
    assert descriptor == output_index.index_descriptor(committed, uri=fields["uri"])


def test_ambiguous_commit_retries_missing_readback_without_republishing(
    output_candidate: tuple[Path, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Only the exceptional acknowledgement path waits for a missing receipt."""
    local, fields = output_candidate
    commit = lance.LanceDataset.commit
    lookup = output_index.find_output_index

    def lost_response(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401 -- native commit boundary
        commit(*args, **kwargs)
        msg = "lost commit response"
        raise OSError(msg)

    readback = Mock()
    readback.side_effect = lambda *args, **kwargs: None if readback.call_count == 1 else lookup(*args, **kwargs)
    commit_attempt = Mock(side_effect=lost_response)
    monkeypatch.setattr(lance.LanceDataset, "commit", commit_attempt)
    monkeypatch.setattr(output_index, "find_output_index", readback)
    monkeypatch.setattr(storage, "_STORAGE_RETRY_WAIT", tenacity.wait_none())
    descriptor = _publish(local, **fields)
    assert readback.call_count == 2
    assert commit_attempt.call_count == 1
    assert descriptor == output_index.index_descriptor(lance.dataset(fields["uri"]).to_table(), uri=fields["uri"])
    assert "not yet visible" in capfd.readouterr().err


def test_published_artifact_names_its_destination_and_matches_its_receipt(
    output_candidate: tuple[Path, dict[str, Any]],
) -> None:
    """The published artifact describes the destination clip, and the receipt binds its bytes."""
    local, fields = output_candidate
    _publish(local, **fields)
    receipt = output_index.find_output_index(fields["destination"], uri=fields["uri"], storage_profile="default")
    assert receipt is not None
    row = receipt.to_pylist()[0]
    artifact_bytes = Path(row["index_location"]).read_bytes()

    artifact = read_index_artifact(artifact_bytes)

    assert row["index_location"] == f"{fields['destination']}.index.arrow"
    assert artifact.media_location == row["media_location"] == fields["destination"]
    assert artifact.media_last_modified is None
    assert row["index_artifact_sha256"] == hashlib.sha256(artifact_bytes).hexdigest()
    assert len(artifact.frames) == row["source_frame_count"] == 30


def test_retry_checksum_streams_s3_through_a_bounded_read_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real smart_open reader hashes a remote payload without an unbounded body read."""
    payload = b"video payload" * (256 * 1024)

    class BoundedBody(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            assert 0 < size <= 1024 * 1024
            return super().read(size)

    client = Mock(spec=S3Client)
    client.s3 = Mock()
    client.s3.get_object.return_value = {
        "Body": BoundedBody(payload),
        "ContentLength": len(payload),
        "ResponseMetadata": {"HTTPStatusCode": 200, "RetryAttempts": 0},
    }
    monkeypatch.setattr(storage_utils, "get_storage_client", lambda *_a, **_k: client)
    assert output_index._payload_sha256("s3://bucket/clip.mp4", "default") == hashlib.sha256(payload).hexdigest()
    client.s3.get_object.assert_called_once()


@pytest.fixture
def output_candidate(tmp_path: Path, make_session: Callable[..., Path]) -> tuple[Path, dict[str, Any]]:
    """Prepare an encoded MP4 and the identity/timing fields for its output index."""
    session = make_session(tmp_path / "input", "session", frames=30)
    local = session / "camera/front.mp4"
    timestamps = np.array([DEVICE_ORIGIN_NS + round(i * 1e9 / 30) for i in range(30)], dtype=np.int64)
    destination = str(tmp_path / "output/front.mp4")
    return local, {
        "destination": destination,
        "uri": output_index.output_index_uri(destination),
        "session_id": "session",
        "camera_key": "front",
        "alignment_timestamps_ns": timestamps,
        "source_timestamps_ns": timestamps,
        "split_contract_digest": "contract",
        "storage_profile": "default",
    }


@pytest.mark.parametrize("conflicting", [False, True])
def test_overlapping_output_index_publications_keep_one_receipt(
    tmp_path: Path,
    output_candidate: tuple[Path, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    conflicting: bool,
) -> None:
    """Matching attempts converge; different receipts cannot append or replace the winner."""
    local, fields = output_candidate
    before_commit = threading.Barrier(2)
    commit = lance.LanceDataset.commit

    def overlapping_commit(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- synchronize native commit attempts
        before_commit.wait(timeout=10)
        return commit(*args, **kwargs)

    monkeypatch.setattr(lance.LanceDataset, "commit", staticmethod(overlapping_commit))

    def publish(index: int) -> dict[str, Any]:
        encoded = tmp_path / f"attempt-{index}/front.mp4"
        encoded.parent.mkdir()
        shutil.copyfile(local, encoded)
        overrides = {"split_contract_digest": "different-contract"} if conflicting and index else {}
        return _publish(encoded, **(fields | overrides))

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(publish, index) for index in range(2)]
        results = []
        errors = []
        for future in futures:
            try:
                results.append(future.result(timeout=30))
            except ValueError as error:
                errors.append(str(error))
    dataset = lance.dataset(fields["uri"])
    assert dataset.count_rows() == 1
    assert dataset.version == 1
    assert len(results) == (1 if conflicting else 2), errors
    if conflicting:
        assert len(errors) == 1
        assert "conflicts" in errors[0]
    else:
        assert errors == []
        assert results[0] == results[1]
    assert (
        output_index.find_output_index(fields["destination"], uri=fields["uri"], storage_profile="default") is not None
    )


def test_empty_index_from_the_old_writer_fails_without_overwriting(
    output_candidate: tuple[Path, dict[str, Any]],
) -> None:
    """A legacy empty manifest is rejected explicitly rather than overwritten during a race."""
    local, fields = output_candidate
    open_or_create_manifest_table(uri=fields["uri"], storage_profile="default", schema=output_index.OUTPUT_INDEX_SCHEMA)
    with pytest.raises(ValueError, match=r"empty.*fresh output"):
        _publish(local, **fields)
    dataset = lance.dataset(fields["uri"])
    assert dataset.count_rows() == 0
    assert dataset.version == 1


def test_lost_index_commit_response_reuses_the_complete_receipt(
    output_candidate: tuple[Path, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful create followed by an I/O error is confirmed from the committed row."""
    local, fields = output_candidate
    commit = lance.LanceDataset.commit

    def lost_response(*args: object, **kwargs: object) -> None:
        commit(*args, **kwargs)
        msg = "lost commit response"
        raise OSError(msg)

    monkeypatch.setattr(lance.LanceDataset, "commit", staticmethod(lost_response))
    descriptor = _publish(local, **fields)
    dataset = lance.dataset(fields["uri"])
    assert dataset.count_rows() == 1
    assert dataset.version == 1
    assert descriptor == output_index.index_descriptor(dataset.to_table(), uri=fields["uri"])
