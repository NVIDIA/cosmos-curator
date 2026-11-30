# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validation and comparison of native NCore static edges."""

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from ncore.impl.common.transformations import PoseGraphInterpolator


# Runtime annotation inspection can resolve the alias without importing NCore.
type NCoreEdge = PoseGraphInterpolator.Edge


_MATRIX_SHAPE = (4, 4)
_RIGID_TOLERANCE = 1e-5  # Native archives may store rotations at float32 precision.


def validated_static_matrix(source: str, target: str, matrix: object) -> npt.NDArray[np.float64]:
    """Validate a named rigid transform and return its matrix in float64 precision."""
    if (
        not isinstance(source, str)
        or not isinstance(target, str)
        or not source.strip()
        or not target.strip()
        or source == target
    ):
        msg = "A static pose requires two distinct, named frames"
        raise ValueError(msg)
    if not isinstance(matrix, np.ndarray) or matrix.dtype.type not in (np.float32, np.float64):
        msg = "Rigid matrices must be float32 or float64 arrays"
        raise ValueError(msg)
    if matrix.shape != _MATRIX_SHAPE:
        msg = "Static calibration requires one (4, 4) matrix"
        raise ValueError(msg)
    matrix_f64 = np.asarray(matrix, dtype=np.float64)
    rotation = matrix_f64[:3, :3]
    if (
        not np.isfinite(matrix_f64).all()
        or not np.array_equal(matrix_f64[3], [0, 0, 0, 1])
        or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=_RIGID_TOLERANCE)
        or not np.isclose(np.linalg.det(rotation), 1, rtol=0, atol=_RIGID_TOLERANCE)
    ):
        msg = "Matrices must be finite rigid transforms with proper rotations"
        raise ValueError(msg)
    return matrix_f64


def validate_static_edge(value: object) -> NCoreEdge | None:
    """Validate optional calibration and retain the caller's native edge."""
    if value is None:
        return None
    from ncore.impl.common.transformations import PoseGraphInterpolator  # noqa: PLC0415 -- optional runtime

    if not isinstance(value, PoseGraphInterpolator.Edge):
        msg = "extrinsics must be a native NCore pose-graph edge"
        raise TypeError(msg)
    if value.timestamps_us is not None:
        msg = "Calibration edges must be static"
        raise ValueError(msg)
    validated_static_matrix(value.source_node, value.target_node, value.T_source_target)
    return value


def same_static_mounting(left: NCoreEdge | None, right: NCoreEdge | None) -> bool:
    """Compare endpoints and exact matrix values, including equivalent signed zeros."""
    return left is right or (
        left is not None
        and right is not None
        and left.source_node == right.source_node
        and left.target_node == right.target_node
        and np.array_equal(left.T_source_target, right.T_source_target)
    )
