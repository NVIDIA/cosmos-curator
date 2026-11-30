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

"""Validation tests for native static geometry."""

import numpy as np
import pytest
from ncore.impl.common.transformations import PoseGraphInterpolator

from cosmos_curator.sensors.calibration.pose import validate_static_edge


@pytest.mark.parametrize(
    ("row", "column", "value"), [(0, 0, -1), (0, 0, 2), (0, 3, np.nan)], ids=["reflection", "scale", "nan"]
)
def test_nonrigid_edges_fail(row: int, column: int, value: float) -> None:
    """Native edge shape assertions alone cannot establish SE(3)."""
    matrix = np.eye(4)
    matrix[row, column] = value
    with pytest.raises(ValueError, match="rigid transforms"):
        validate_static_edge(PoseGraphInterpolator.Edge("source", "target", matrix, timestamps_us=None))


def test_static_mounting_rejects_dynamic_edge() -> None:
    """A trajectory relationship cannot be attached as a static mounting."""
    dynamic = PoseGraphInterpolator.Edge(
        "source", "target", np.stack([np.eye(4)] * 2), np.array([0, 1], dtype=np.uint64)
    )
    with pytest.raises(ValueError, match="static"):
        validate_static_edge(dynamic)


def test_float32_edge_keeps_its_matrix() -> None:
    """Validation accepts float32 rotation precision and keeps the native matrix."""
    matrix = np.eye(4, dtype=np.float32)
    angle = np.float32(0.7)
    matrix[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    edge = PoseGraphInterpolator.Edge("source", "target", matrix, timestamps_us=None)
    assert validate_static_edge(edge) is edge
    assert edge.T_source_target is matrix


@pytest.mark.parametrize("column", [0, 1, 2, 3])
def test_nonaffine_bottom_rows_are_rejected(column: int) -> None:
    """Rotation tolerance must not admit projective terms in mountings."""
    matrix = np.eye(4)
    matrix[3, column] += 9e-6
    with pytest.raises(ValueError, match="rigid transforms"):
        validate_static_edge(PoseGraphInterpolator.Edge("source", "target", matrix, timestamps_us=None))


@pytest.mark.parametrize("target", ["", "source"])
def test_native_edge_requires_distinct_named_frames(target: str) -> None:
    """A native edge still needs two distinct, nonempty endpoints."""
    edge = PoseGraphInterpolator.Edge("source", target, np.eye(4), timestamps_us=None)
    with pytest.raises(ValueError, match="two distinct, named frames"):
        validate_static_edge(edge)
