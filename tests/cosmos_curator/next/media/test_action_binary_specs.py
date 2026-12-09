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

"""Check published ACT2 layout contracts."""

from typing import Final

from cosmos_curator.next.media.action_binary import (
    ACTION_BINARY_SPECS,
    _build_header,
)

_SYNTHETIC_DATASET: Final = "synthetic_video_human_pose"
_VIDEO_HUMAN_POSE_FRAME_LAYOUT: Final = (
    ("hand_left_cam", (63,)),
    ("hand_right_cam", (63,)),
    ("hand_left_cam_rotation", (84,)),
    ("hand_right_cam_rotation", (84,)),
    ("head_cam", (3,)),
    ("head_cam_rotation", (4,)),
    ("body_joint_positions_cam", (234,)),
    ("body_joint_rotations_cam", (312,)),
    ("camera_position", (3,)),
    ("camera_rotation", (4,)),
)


def test_video_human_pose_layout_matches_published_contract() -> None:
    """Pin the published layout against a literal."""
    spec = ACTION_BINARY_SPECS["video_human_pose"]

    assert tuple((field.name, field.shape) for field in spec.per_frame_fields) == _VIDEO_HUMAN_POSE_FRAME_LAYOUT
    assert tuple((field.name, field.shape) for field in spec.per_clip_fields) == (("intrinsics", (8,)),)
    assert spec.frame_record_size_bytes == 3416
    assert spec.per_clip_size_bytes == 32


def test_video_human_pose_header_fits_at_large_frame_counts() -> None:
    """Check that the header fits at 10**9 frames for a dataset name as long as the synthetic one."""
    _build_header("video_human_pose", ACTION_BINARY_SPECS["video_human_pose"], _SYNTHETIC_DATASET, 10**9)
