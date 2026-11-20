# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only NumPy array views."""

from typing import Any

import numpy.typing as npt


def as_readonly_view(array: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Return a read-only view without mutating the caller-owned array."""
    readonly_view = array.view()
    readonly_view.flags.writeable = False
    return readonly_view


def as_optional_readonly_view(array: npt.NDArray[Any] | None) -> npt.NDArray[Any] | None:
    """Return a read-only view while preserving an absent optional array."""
    if array is None:
        return None
    return as_readonly_view(array)


def as_readonly_view_tuple(
    arrays: tuple[npt.NDArray[Any], ...] | list[npt.NDArray[Any]],
) -> tuple[npt.NDArray[Any], ...]:
    """Return a tuple of read-only views without mutating the caller-owned arrays."""
    return tuple(as_readonly_view(array) for array in arrays)
