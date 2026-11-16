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
"""Source-to-artifact path mapping."""

import pytest

from cosmos_curator.next.recipes.mp4_index.contracts import UnresolvableMediaLocationError
from cosmos_curator.next.recipes.mp4_index.placement import index_artifact_location

_S3_DEPTH_1 = "s3://bucket/clips/0024-uuid/camera_front.mp4"
_S3_DEPTH_2 = "s3://bucket/clips/0024-uuid/recorder-00/camera_front.mp4"
_LOCAL_DEPTH_2 = "/data/clips/0024-uuid/recorder-00/camera_front.mp4"


@pytest.mark.parametrize(
    ("media_location", "depth", "root", "optional_path", "expected"),
    [
        (_S3_DEPTH_1, 1, None, None, f"{_S3_DEPTH_1}.index.arrow"),
        (
            _S3_DEPTH_1,
            1,
            None,
            "derived/mp4-index",
            "s3://bucket/clips/0024-uuid/derived/mp4-index/camera_front.mp4.index.arrow",
        ),
        (_S3_DEPTH_2, 2, None, None, f"{_S3_DEPTH_2}.index.arrow"),
        (
            _S3_DEPTH_2,
            2,
            None,
            "derived",
            "s3://bucket/clips/0024-uuid/derived/recorder-00/camera_front.mp4.index.arrow",
        ),
        (_S3_DEPTH_1, 1, "s3://index/mp4-index", None, "s3://index/mp4-index/0024-uuid/camera_front.mp4.index.arrow"),
        (
            _S3_DEPTH_2,
            2,
            "s3://index/mp4-index/",
            "v2",
            "s3://index/mp4-index/0024-uuid/v2/recorder-00/camera_front.mp4.index.arrow",
        ),
        (_LOCAL_DEPTH_2, 2, None, None, f"{_LOCAL_DEPTH_2}.index.arrow"),
        (_LOCAL_DEPTH_2, 2, "/out/index", None, "/out/index/0024-uuid/recorder-00/camera_front.mp4.index.arrow"),
        (
            _LOCAL_DEPTH_2,
            1,
            "/out/index",
            "derived",
            "/out/index/recorder-00/derived/camera_front.mp4.index.arrow",
        ),
    ],
)
def test_artifact_location_mirrors_the_source_below_its_session(
    media_location: str, depth: int, root: str | None, optional_path: str | None, expected: str
) -> None:
    """Separate roots drop the source prefix; beside-source keeps it; optional_path sits below the session."""
    assert (
        index_artifact_location(media_location, root=root, optional_path=optional_path, session_id_path_depth=depth)
        == expected
    )


def test_artifact_location_refuses_a_path_too_shallow_for_the_session_depth() -> None:
    """The split shares derive_session_and_camera's rule, including its refusal."""
    with pytest.raises(UnresolvableMediaLocationError, match="session_id_path_depth=3"):
        index_artifact_location(_S3_DEPTH_1, root=None, optional_path=None, session_id_path_depth=3)
