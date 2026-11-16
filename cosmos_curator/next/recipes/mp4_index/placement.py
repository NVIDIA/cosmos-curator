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

"""Map a source video to its index artifact's location; no IO.

```text
src: {src_root}/{session_id}/{source_dir_struct}/{name}.mp4
dst: {dst_root}/{session_id}/{optional_path}/{source_dir_struct}/{name}.mp4.index.arrow
```

The session split is :func:`~.contracts.split_session_path`'s. A separate ``dst_root`` drops
``src_root``, so session IDs must be unique under it; beside the source, ``dst_root`` is ``src_root``.
"""

from cosmos_curator.next.recipes.mp4_index.contracts import split_session_path

INDEX_ARTIFACT_SUFFIX = ".index.arrow"


def index_artifact_location(
    media_location: str, *, root: str | None, optional_path: str | None, session_id_path_depth: int
) -> str:
    """Return the artifact location for *media_location*.

    Args:
        media_location: The source video's location.
        root: ``dst_root`` for a separate root, or ``None`` to place the artifact beside the source.
        optional_path: Relative path inserted below the session directory, or ``None``.
        session_id_path_depth: How many directories above the filename the session directory sits.

    Raises:
        UnresolvableMediaLocationError: *media_location* has too few directories for the depth.

    """
    split = split_session_path(media_location, session_id_path_depth=session_id_path_depth)
    dst_root = split.source_root if root is None else root.rstrip("/")
    segments = [dst_root, split.source_session_id, *([optional_path] if optional_path else []), *split.below_session]
    return "/".join(segments) + INDEX_ARTIFACT_SUFFIX
