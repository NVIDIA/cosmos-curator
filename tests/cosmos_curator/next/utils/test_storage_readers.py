# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configured byte streams, range responses, and listings across storage backends."""

import io
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from cosmos_curator.core.utils.storage.s3_client import S3Client, S3Prefix
from cosmos_curator.next.utils import storage as storage_module


@pytest.mark.parametrize("fault", [None, "wrong_range", "wrong_length"])
def test_byte_range_source_validates_s3_responses_and_reuses_client(
    fault: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Range bodies are opened lazily with exact bounds and invalid responses close."""
    client = Mock(spec=S3Client)
    client.s3 = Mock()
    client.stat.return_value.size_bytes = 100
    body = io.BytesIO(b"0123456789")
    client.s3.get_object.return_value = {
        "Body": body,
        "ContentRange": "bytes 0-99/100" if fault == "wrong_range" else "bytes 20-29/100",
        "ContentLength": 100 if fault == "wrong_length" else 10,
    }
    monkeypatch.setattr(storage_module, "get_storage_client", lambda *_a, **_k: pytest.fail("created another client"))
    size, open_range = storage_module.byte_range_source("s3://bucket/camera.mp4", client=client)
    assert size == 100
    client.s3.get_object.assert_not_called()
    client.stat.assert_called_once_with(S3Prefix("s3://bucket/camera.mp4"))
    if fault is not None:
        with pytest.raises(ValueError, match="Range response"):
            open_range(20, 30)
    else:
        with open_range(20, 30) as source:
            assert source.read(10) == b"0123456789"
    client.s3.get_object.assert_called_once_with(Bucket="bucket", Key="camera.mp4", Range="bytes=20-29")
    assert body.closed


@pytest.mark.parametrize("file_uri", [False, True])
def test_byte_range_source_opens_local_files_at_the_requested_offset(tmp_path: Path, *, file_uri: bool) -> None:
    """Bare paths and file URIs supply the same size and seeked local stream."""
    path = tmp_path / "camera.mp4"
    data = bytes(range(100))
    path.write_bytes(data)
    location = path.as_uri() if file_uri else str(path)
    size, open_range = storage_module.byte_range_source(location, client=None)
    assert size == len(data)
    with open_range(20, 30) as source:
        assert source.tell() == 20
        assert source.read(10) == data[20:30]
    assert source.closed


def test_a_remote_camera_is_opened_with_the_configured_storage_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Open streams with the selected profile and its SDK client."""
    opened: dict[str, Any] = {}

    class _FakeS3Client(S3Client):
        def __init__(self) -> None:
            """Skip the real constructor: this pins wiring, not credential loading."""
            self.s3 = "boto3-client-sentinel"

    def fake_get_storage_client(target_path: str, *, profile_name: str, **_kwargs: object) -> object | None:
        opened["target_path"] = target_path
        opened["profile_name"] = profile_name
        return _FakeS3Client()

    def fake_open(uri: str, mode: str, *, transport_params: dict[str, Any]) -> io.BytesIO:
        opened["uri"] = uri
        opened["mode"] = mode
        opened["transport_params"] = transport_params
        return io.BytesIO(b"")

    monkeypatch.setattr(storage_module, "get_storage_client", fake_get_storage_client)
    monkeypatch.setattr(storage_module.smart_open, "open", fake_open)

    with storage_module.open_reader("s3://bucket/session-000/camera/front.mp4", storage_profile="custom-profile"):
        pass

    assert opened["profile_name"] == "custom-profile"
    assert opened["uri"] == "s3://bucket/session-000/camera/front.mp4"
    assert opened["mode"] == "rb"
    assert opened["transport_params"] == {"client": "boto3-client-sentinel"}


def test_camera_stream_reuses_the_supplied_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Streams close independently without rebuilding the shared client."""
    client = _FakeS3Client()
    monkeypatch.setattr(storage_module, "get_storage_client", lambda *_a, **_k: pytest.fail("created another client"))
    opened = []

    def open_stream(_uri: str, _mode: str, *, transport_params: dict[str, Any]) -> io.BytesIO:
        opened.append(transport_params)
        return io.BytesIO(b"camera")

    monkeypatch.setattr(storage_module.smart_open, "open", open_stream)
    for uri in ("s3://bucket/first.mp4", "s3://bucket/second.mp4"):
        with storage_module.open_reader(uri, client=client, read_buffer_bytes=8192) as stream:
            assert stream.read() == b"camera"
        assert stream.closed
    assert opened == [{"client": client.s3, "buffer_size": 8192}] * 2


class _FakeS3Client(S3Client):
    """A client that carries a sentinel instead of credentials.

    These tests pin which transport params reach smart_open, not how a session
    is authenticated.
    """

    def __init__(self) -> None:
        self.s3 = "boto3-client-sentinel"


def _remote_client(target_path: str, *, profile_name: str, **_kwargs: object) -> object:
    """Stand in for a URI the storage layer recognizes as remote."""
    del target_path, profile_name
    return _FakeS3Client()


def _local_path(target_path: str, *, profile_name: str, **_kwargs: object) -> object | None:
    """Stand in for a URI the storage layer recognizes as local."""
    del target_path, profile_name
    return None


@pytest.mark.parametrize("operation", ["list_child_names", "open_reader", "byte_range_source"])
@pytest.mark.parametrize("location", ["https://example.com/a", "gs://bucket/a", "file://other-host/a"])
def test_shared_read_entrypoints_reject_unsupported_locations(operation: str, location: str) -> None:
    """An unsupported URI must fail before it can be treated as a local path."""

    def read() -> None:
        if operation == "open_reader":
            with storage_module.open_reader(location):
                pytest.fail("opened an unsupported location")
        elif operation == "byte_range_source":
            storage_module.byte_range_source(location, client=None)
        else:
            getattr(storage_module, operation)(location)

    with pytest.raises(ValueError, match=r"[Uu]nsupported"):
        read()


@pytest.mark.parametrize("operation", ["list_child_names", "open_reader", "byte_range_source"])
def test_shared_read_entrypoints_preserve_bare_paths_with_colons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """A colon in a bare filename does not turn that filename into a URI scheme."""
    monkeypatch.chdir(tmp_path)
    root = Path("recordings:one")
    (root / "child").mkdir(parents=True)
    path = root / "child/data.bin"
    path.write_bytes(b"abc")
    if operation == "list_child_names":
        assert storage_module.list_child_names(str(root)) == ["child"]
    elif operation == "open_reader":
        with storage_module.open_reader(str(path)) as source:
            assert source.seek(1) == 1
            assert source.read(2) == b"bc"
        assert source.closed
    else:
        size, open_range = storage_module.byte_range_source(str(path), client=None)
        assert size == 3
        with open_range(1, 3) as source:
            assert source.read(2) == b"bc"


@pytest.mark.parametrize("file_uri", [False, True])
def test_local_stream_closes_on_error(tmp_path: Path, *, file_uri: bool) -> None:
    """Local paths and file URIs close when the caller raises."""
    path = tmp_path / "camera:front %20.mp4"
    path.write_bytes(b"camera")
    location = path.as_uri() if file_uri else str(path)
    error = RuntimeError("caller failed")
    with pytest.raises(RuntimeError, match="caller failed"), storage_module.open_reader(location) as source:
        raise error
    assert source.closed


def test_a_read_buffer_reaches_s3_and_never_a_local_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``buffer_size`` is an S3 transport param, and the builtin open rejects it.

    A local path goes through the builtin ``open``, which buffers by block and
    takes no such argument, so passing it there is a TypeError at the first read
    rather than a slower one.
    """
    seen: list[dict[str, Any]] = []

    def fake_open(uri: str, mode: str, *, transport_params: dict[str, Any]) -> io.BytesIO:
        del uri, mode
        seen.append(transport_params)
        return io.BytesIO(b"")

    monkeypatch.setattr(storage_module.smart_open, "open", fake_open)

    monkeypatch.setattr(storage_module, "get_storage_client", _remote_client)
    with storage_module.open_reader("s3://bucket/front.mp4", read_buffer_bytes=1 << 22):
        pass

    local_path = tmp_path / "front.mp4"
    local_path.write_bytes(b"camera")
    monkeypatch.setattr(storage_module, "get_storage_client", _local_path)
    with storage_module.open_reader(str(local_path), read_buffer_bytes=1 << 22) as source:
        assert source.read() == b"camera"
    assert source.closed

    assert seen == [{"client": "boto3-client-sentinel", "buffer_size": 1 << 22}]


def test_an_unset_read_buffer_leaves_smart_open_its_own_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset means unset: 128 KiB is smart_open's choice, not one this recipe restates."""
    seen: list[dict[str, Any]] = []

    def fake_open(uri: str, mode: str, *, transport_params: dict[str, Any]) -> io.BytesIO:
        del uri, mode
        seen.append(transport_params)
        return io.BytesIO(b"")

    monkeypatch.setattr(storage_module, "get_storage_client", _remote_client)
    monkeypatch.setattr(storage_module.smart_open, "open", fake_open)

    with storage_module.open_reader("s3://bucket/front.mp4"):
        pass

    assert "buffer_size" not in seen[0]


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (ConnectionRefusedError("offline"), True),
        (TimeoutError("read timed out"), True),
        (ClientError({"ResponseMetadata": {"HTTPStatusCode": 503}}, "PutObject"), True),
        (ClientError({"ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject"), False),
        (FileNotFoundError("missing"), False),
        (OSError("LanceError(IO): Generic S3 error: HTTP error: error sending request"), True),
        (OSError("LanceError(IO): Generic S3 error: AccessDenied"), False),
        (ValueError("conflicting receipt"), False),
    ],
)
def test_only_transient_storage_errors_are_retried(error: Exception, *, transient: bool) -> None:
    """Transport outages are retryable; missing files, permissions, and contract violations are not."""
    assert storage_module.is_transient_storage_error(error) is transient
