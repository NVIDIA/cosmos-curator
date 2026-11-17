# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recipe artifacts retain the root and literal spelling of their storage location."""

from pathlib import Path

import pytest

from cosmos_curator.next.recipes.multimodal_split.config import MultimodalSplitInputConfig, MultimodalSplitOutputConfig
from cosmos_curator.next.recipes.multimodal_split.uris import clip_dir_uri, clip_media_uri, resolve_sensor_uri


@pytest.mark.parametrize("session_id", ["run#1", "run?1", "run\t1", "run\n1", "run\r1"])
def test_sensor_uri_preserves_discovered_s3_names(session_id: str) -> None:
    """Sensor lookup appends to the exact session key returned by discovery."""
    session_uri = f"s3://example-bucket/{session_id}"
    assert resolve_sensor_uri(session_uri, "camera.mp4") == f"{session_uri}/camera.mp4"


@pytest.mark.parametrize(
    ("root", "prefix"),
    [
        ("/", "/"),
        ("file:///", "file:///"),
        ("file://localhost/", "file://localhost/"),
        ("s3://example-bucket", "s3://example-bucket/"),
        ("s3://example-bucket//prefix", "s3://example-bucket//prefix/"),
        ("s3://example-bucket/a%2Fb//prefix/", "s3://example-bucket/a%2Fb//prefix/"),
        ("relative/a%2Fb//prefix/", "relative/a%2Fb//prefix/"),
    ],
)
def test_recipe_locations_preserve_roots_and_literal_names(root: str, prefix: str) -> None:
    """File roots remain absolute URIs, and S3 escapes and interior slashes remain literal."""
    assert resolve_sensor_uri(root, "camera%2Fview//front.mp4") == f"{prefix}camera%2Fview//front.mp4"
    clip_dir = clip_dir_uri(root, "session-000", "clip-abc")
    assert clip_dir == f"{prefix}sessions/session-000/clip-abc"
    assert clip_media_uri(clip_dir, "front") == f"{prefix}sessions/session-000/clip-abc/front.mp4"
    assert MultimodalSplitOutputConfig(path=root).episodes_lance_uri == f"{prefix}episodes.lance"


@pytest.mark.parametrize("file_uri", [False, True])
def test_config_and_artifact_locations_preserve_local_symlink_names(tmp_path: Path, *, file_uri: bool) -> None:
    """Validation and joining must retain the mount name that workers can access."""
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "worker-mount"
    link.symlink_to(target, target_is_directory=True)
    location = link.as_uri() if file_uri else str(link)

    source = MultimodalSplitInputConfig(input_path_prefix=location, mp4_index_uri="/index.lance")
    output = MultimodalSplitOutputConfig(path=location)

    assert source.input_path_prefix == location
    assert output.path == location
    assert output.episodes_lance_uri == f"{location}/episodes.lance"
    assert clip_dir_uri(output.path, "session-000", "clip-abc") == f"{location}/sessions/session-000/clip-abc"
