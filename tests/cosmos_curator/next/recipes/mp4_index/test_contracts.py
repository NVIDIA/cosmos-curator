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
"""Direct tests for the (session, camera) naming key and the artifact-backed manifest schema."""

import attrs
import pytest

from cosmos_curator.next.recipes.mp4_index import contracts
from cosmos_curator.next.recipes.mp4_index.contracts import (
    SessionPath,
    UnresolvableMediaLocationError,
    derive_session_and_camera,
    make_session_camera_id,
    split_session_path,
)
from cosmos_curator.sensors.containers.mp4.index import Mp4Metadata
from cosmos_curator.sensors.containers.mp4.index_artifact import VIDEO_METADATA_SCHEMA


def test_make_session_camera_id_is_deterministic() -> None:
    """The same (session, camera) always produces the same id."""
    first = make_session_camera_id("session-a", "camera_front")
    second = make_session_camera_id("session-a", "camera_front")

    assert first == second


def test_make_session_camera_id_differs_by_session_or_camera() -> None:
    """A different session or camera produces a different id -- no accidental collisions."""
    base = make_session_camera_id("session-a", "camera_front")

    assert make_session_camera_id("session-b", "camera_front") != base
    assert make_session_camera_id("session-a", "camera_rear") != base


def test_derive_session_and_camera_reads_depth_from_the_end() -> None:
    """source_session_id is the path component depth directories up from the file.

    camera_key is everything after that -- the remaining directory component(s) plus the
    filename stem -- not just the stem alone.
    """
    session, camera = derive_session_and_camera(
        "s3://bucket/session-a/unit-00/camera_front.mp4", session_id_path_depth=2
    )

    assert session == "session-a"
    assert camera == "unit-00/camera_front"


def test_derive_session_and_camera_supports_a_deeper_layout() -> None:
    """A deeper {session}/unit-NN/subdir/camera.mp4 layout works at depth=3."""
    session, camera = derive_session_and_camera(
        "s3://bucket/session-a/unit-10/extra/camera_front.mp4", session_id_path_depth=3
    )

    assert session == "session-a"
    assert camera == "unit-10/extra/camera_front"


def test_derive_session_and_camera_works_for_a_local_path() -> None:
    """A location with no URI scheme is handled the same way as an s3:// one."""
    session, camera = derive_session_and_camera("/data/session-a/unit-00/camera_front.mp4", session_id_path_depth=2)

    assert session == "session-a"
    assert camera == "unit-00/camera_front"


def test_derive_session_and_camera_does_not_collide_across_sibling_directories() -> None:
    """Two videos sharing a session and filename stem, differing only by the directory between them.

    Real, reproduced collision this test guards against: session_id_path_depth=2 previously
    discarded the unit-NN component entirely (neither part of source_session_id nor
    camera_key), so sess-a/unit-00/camera.mp4 and sess-a/unit-01/camera.mp4 -- two
    real, independently discovered videos -- derived the identical sidecar key and would
    silently overwrite one another's sidecars.
    """
    first = derive_session_and_camera("s3://bucket/sess-a/unit-00/camera.mp4", session_id_path_depth=2)
    second = derive_session_and_camera("s3://bucket/sess-a/unit-01/camera.mp4", session_id_path_depth=2)

    assert first != second
    assert make_session_camera_id(*first) != make_session_camera_id(*second)


def test_derive_session_and_camera_raises_when_depth_exceeds_available_components() -> None:
    """A location with fewer directories than session_id_path_depth requires fails obviously."""
    with pytest.raises(UnresolvableMediaLocationError, match="has only"):
        derive_session_and_camera("s3://bucket/camera_front.mp4", session_id_path_depth=2)


def test_derive_session_and_camera_raises_on_no_path_components() -> None:
    """A location with nothing to derive a filename from is refused, not silently mishandled."""
    with pytest.raises(UnresolvableMediaLocationError, match="no path components"):
        derive_session_and_camera("s3://bucket/", session_id_path_depth=1)


@pytest.mark.parametrize(
    ("media_location", "expected"),
    [
        (
            "s3://bucket/raw/session-a/unit-00/camera.mp4",
            SessionPath("s3://bucket/raw", "session-a", ("unit-00", "camera.mp4")),
        ),
        (
            "s3://bucket/session-a/unit-00/camera.mp4",
            SessionPath("s3://bucket", "session-a", ("unit-00", "camera.mp4")),
        ),
        ("/data/session-a/unit-00/camera.mp4", SessionPath("/data", "session-a", ("unit-00", "camera.mp4"))),
    ],
)
def test_split_session_path_keeps_the_source_root_verbatim(media_location: str, expected: SessionPath) -> None:
    """The root ahead of the session keeps a URI's scheme and authority; the rest names the camera."""
    assert split_session_path(media_location, session_id_path_depth=2) == expected


def test_manifest_carries_summaries_and_an_artifact_location_not_the_index() -> None:
    """Frames and metadata live in the artifact; the manifest's row size does not grow with duration."""
    manifest_fields = set(contracts.VIDEO_MANIFEST_SCHEMA.names)

    assert {field.name for field in attrs.fields(Mp4Metadata)} == set(VIDEO_METADATA_SCHEMA.names)
    assert manifest_fields.isdisjoint(VIDEO_METADATA_SCHEMA.names)
    assert {"metadata", "frames", "moov_location", "moof_table_location"}.isdisjoint(manifest_fields)
    assert not contracts.VIDEO_MANIFEST_SCHEMA.field("index_location").nullable
