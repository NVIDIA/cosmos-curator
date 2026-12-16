# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Foundation shared by every filter configuration in this package.

Each filter keeps its configuration beside its runtime plugin, in ``<filter>/config.py``.
Those modules build on the types here, and ``config.FilterBlockConfig`` combines them,
so this module imports no filter. Like every configuration module in this package it
stays dependency-light: a host validates settings on the driver before media or model
dependencies load.
"""

import math
from enum import StrEnum
from fractions import Fraction
from typing import ClassVar, Literal

from pydantic import Field

from cosmos_curator.next.core.config import ConfigSection

type FilterDevice = Literal["cpu", "gpu"]

# Identifies how a rate-sampled filter's grid is derived from sample_fps and
# min_samples. Every rate-sampled filter contract carries it, so changing the
# sampling rule invalidates the output bound to the earlier one.
SAMPLING_RULE = "closest-frame-grid-v2"


class FrameSideData(StrEnum):
    """Per-frame data a filter needs the decoder to export beside the pixels."""

    # Each value is the FFmpeg export_side_data flag that requests the kind; avcodec_open2
    # rejects an unknown flag, so a wrong value fails when the codec opens. Read the data by
    # PyAV's side-data name, as in SideDataContainer(frame).get("MOTION_VECTORS"), not by the member:
    # .get() returns None for a name PyAV does not know, so a member key reads as absent.
    MOTION_VECTORS = "mvs"


class FrozenConfig(ConfigSection):
    """Base for immutable, strict settings that reject unknown keys."""


def list_to_tuple(value: object) -> object:
    """Turn a list into a tuple before validation.

    Strict mode refuses a list for a tuple field, and YAML and JSON loaders produce lists.
    """
    return tuple(value) if isinstance(value, list) else value


class FilterConfigBase(FrozenConfig):
    """Define the identity, placement, and per-frame decoder data shared by every filter.

    Each member of the ``FrameFilterConfig`` union also defines ``deciding`` and ``contract``.
    ``max_prepared_bytes`` defaults to zero. ``RateSampledFilterConfig`` adds ``sample_rate_hz``;
    the collector plans every display frame for other configs.
    """

    device: ClassVar[FilterDevice]
    # Decoder side data the plugin reads from each frame; a host enables it before
    # the codec opens.
    side_data: ClassVar[frozenset[FrameSideData]] = frozenset()

    name: str = Field(
        pattern=r"^[a-z][a-z0-9_]*$",
        description=(
            "Unique name for this filter within its block. Labels each persisted result entry and "
            "filter:<name> rejection reasons."
        ),
    )

    def max_prepared_bytes(self, max_duration_ns: int) -> int:  # noqa: ARG002
        """Return zero: prepared values stay in the decode process."""
        return 0


class RateSampledFilterConfig(FilterConfigBase):
    """Define the uniform-rate sampling settings of a filter that scores a frame grid."""

    # Bytes one prepared sample adds to the host's transported frame payload.
    # A CPU filter whose prepared values stay in the decode process declares zero.
    max_prepared_bytes_per_sample: ClassVar[int]

    # A step of at least 2 ns keeps every base-rate grid small enough to allocate
    # resolvable to distinct nanoseconds; a step just above 1 ns does not. Only
    # a min_samples floor can require a finer grid.
    sample_fps: float = Field(
        gt=0,
        le=500_000_000,
        allow_inf_nan=False,
        description=(
            "Base uniform sample rate in frames per second, at most 500 MHz (one sample per 2 ns). "
            "min_samples can raise the effective rate for a media item."
        ),
    )
    min_samples: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional floor on the number of grid samples across the frames' display span. "
            "Unset, or a zero span, keeps sample_fps."
        ),
    )

    def sample_rate_hz(self, sampling_span_ns: float) -> float:
        """Return the grid rate for a media item whose frames span ``sampling_span_ns``."""
        # A zero span has no duration-derived rate, so retain the base rate.
        if self.min_samples is None or sampling_span_ns == 0:
            return self.sample_fps
        return max(self.sample_fps, self.min_samples * 1_000_000_000 / sampling_span_ns)

    def max_prepared_bytes(self, max_duration_ns: int) -> int:
        """Return the transported prepared-frame bytes bound, on ``distinct_frame_ceiling``'s domain."""
        return self.distinct_frame_ceiling(max_duration_ns) * self.max_prepared_bytes_per_sample

    def distinct_frame_ceiling(self, max_duration_ns: int) -> int:
        """Return the maximum number of distinct frames this filter can plan.

        The bound applies to a media item with a non-empty display timeline whose
        first-to-last display span is at most its probed duration, including
        equality, and whose probed duration is at most ``max_duration_ns``.
        """
        rate_grid_points = math.ceil(Fraction(max_duration_ns) * Fraction(self.sample_fps) / 1_000_000_000)
        return max(rate_grid_points, self.min_samples or 0) + 1

    def _sampling_contract(self) -> dict[str, object]:
        """Return the identity and sampling entries every rate-sampled filter contract carries."""
        return {
            "name": self.name,
            "sample_fps": self.sample_fps,
            "min_samples": self.min_samples,
            "sampling": SAMPLING_RULE,
        }
