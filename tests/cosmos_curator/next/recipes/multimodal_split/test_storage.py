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

"""Tests for reading a ``multimodal-split`` session's artifacts."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest

from cosmos_curator.core.utils.storage.s3_client import S3Client, S3Prefix
from cosmos_curator.next.recipes.multimodal_split import storage as storage_module

_S = 1_000_000_000
_SOURCE_FPS = 30
# A camera's timeline starts wherever the recording did, not at zero.
_EPOCH = 1_700_000_000 * _S


@pytest.mark.parametrize(
    "location",
    [
        "s3://bucket/sessions/session-000",
        "s3://bucket/a%2Fb//session-000",
        "s3://bucket/sessions/session-000///",
    ],
)
def test_file_listing_preserves_prefix_boundaries_and_credentials(
    monkeypatch: pytest.MonkeyPatch, location: str
) -> None:
    """Recursive listings use the selected profile and return session-relative names."""
    prefix = location.rstrip("/") + "/"
    client = Mock(spec=S3Client)
    client.list_recursive_directory.return_value = [
        S3Prefix(f"{prefix}{name}") for name in ("camera/front.mp4", "camera/left.mp4")
    ] + [S3Prefix(f"{location.rstrip('/')}1/camera/other.mp4")]
    factory = Mock(return_value=client)
    monkeypatch.setattr("cosmos_curator.core.utils.storage.s3_client.create_s3_client", factory)

    assert storage_module.list_relative_files(location, profile_name="selected") == [
        "camera/front.mp4",
        "camera/left.mp4",
    ]
    factory.assert_called_once_with(location, "selected", can_overwrite=False, can_delete=False)
    client.list_recursive_directory.assert_called_once_with(S3Prefix(prefix), 0)


@pytest.mark.parametrize("location_kind", ["absolute", "relative", "file_uri", "symlink", "symlink_uri"])
def test_file_listing_preserves_local_names_and_relative_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location_kind: str
) -> None:
    """Path preparation preserves literal names and produces the same relative file list."""
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "recordings:one %20"
    (root / "camera").mkdir(parents=True)
    (root / "camera/front.mp4").write_bytes(b"video")
    (root / "imu.mcap").write_bytes(b"sensor")
    link = tmp_path / "worker-mount"
    link.symlink_to(root, target_is_directory=True)
    locations = {
        "absolute": str(root),
        "relative": root.name,
        "file_uri": root.as_uri(),
        "symlink": str(link),
        "symlink_uri": link.as_uri(),
    }

    assert storage_module.list_relative_files(locations[location_kind]) == ["camera/front.mp4", "imu.mcap"]


@pytest.mark.parametrize("location", ["/", "file:///", "file://localhost/"])
def test_file_listing_preserves_the_filesystem_root(monkeypatch: pytest.MonkeyPatch, location: str) -> None:
    """Preparing a root location must not turn it into the worker's current directory."""
    listing = Mock(return_value=[])
    monkeypatch.setattr(storage_module, "get_files_relative", listing)

    assert storage_module.list_relative_files(location) == []
    listing.assert_called_once_with("/", client=None)


@pytest.mark.parametrize(
    ("location", "config_factory"),
    [
        ("s3://bucket/session-000", "cosmos_curator.core.utils.storage.s3_client.get_s3_client_config"),
        ("az://container/session-000", "cosmos_curator.core.utils.storage.azure_client.get_azure_client_config"),
    ],
)
def test_remote_profile_failure_propagates_without_local_fallback(
    monkeypatch: pytest.MonkeyPatch, location: str, config_factory: str
) -> None:
    """The real client factory raises when profile configuration cannot be resolved."""
    error = ValueError("Profile selected not found")
    monkeypatch.setattr(config_factory, Mock(side_effect=error))

    with pytest.raises(ValueError, match="Profile selected not found") as caught:
        storage_module.list_relative_files(location, profile_name="selected")
    assert caught.value is error


@pytest.mark.parametrize("authority", ["", "localhost"])
def test_file_uri_error_reports_are_listed(tmp_path: Path, authority: str) -> None:
    """Verify failure reports are listed through supported local file URIs."""
    output_path = tmp_path / "media"
    report_path = output_path / "errors" / "session-000" / "span_planner.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text("{}", encoding="utf-8")
    location = output_path.as_uri() if not authority else f"file://{authority}{output_path}"

    reports = storage_module.list_error_reports(location)

    assert reports == [f"{location}/errors/session-000/span_planner.json"]


@pytest.mark.parametrize(
    ("path", "pattern", "expected"),
    [
        ("recorder-00/camera_front.mp4", "*/camera_front.mp4", True),
        # The divergence this exists to stop: fnmatch's ``*`` spans separators,
        # so this matched on S3 and not on a local copy of the same session.
        ("recorder-00/sub/camera_front.mp4", "*/camera_front.mp4", False),
        ("camera_front.mp4", "*/camera_front.mp4", False),
        ("recorder-00/camera_rear.mp4", "*/camera_front.mp4", False),
        ("recorder-00/sub/camera_front.mp4", "*/*/camera_front.mp4", True),
        ("camera/front.mp4", "camera/front.mp4", True),
    ],
)
def test_a_wildcard_spans_one_path_segment_on_either_backend(path: str, pattern: str, *, expected: bool) -> None:
    """``*`` is a whole segment, and S3 and a local path must agree on that.

    The local branch globs, where ``*`` never crosses a separator. The S3 branch
    matches strings, where by default it does -- so the same config would find a
    nested camera remotely and report it missing locally.
    """
    assert storage_module._matches_by_segment(path, pattern) is expected

    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).touch()
        globbed = [str(found.relative_to(root)) for found in root.glob(pattern) if found.is_file()]

    assert (path in globbed) is expected
