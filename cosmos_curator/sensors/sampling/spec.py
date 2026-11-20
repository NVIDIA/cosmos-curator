# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sampling grids and output alignment specifications."""

import attrs

from cosmos_curator.sensors.sampling.grid import SamplingGrid


@attrs.define(frozen=True, hash=False)
class SamplingSpec:
    """Timestamp sampling specification.

    The spec owns the shared request timeline only. Concrete sampling policies
    are supplied explicitly at each sampling call boundary.
    """

    __hash__ = None  # type: ignore[assignment]
    grid: SamplingGrid
