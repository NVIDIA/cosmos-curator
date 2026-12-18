# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dependency-light settings for the motion frame filter."""

from typing import ClassVar, Literal

from pydantic import Field

from cosmos_curator.next.filters.config_base import FilterConfigBase, FilterDevice, FrameSideData


class MotionFilterConfig(FilterConfigBase):
    """Score mean motion from the decoder's motion vectors and optionally apply a threshold.

    Every display frame is read, with no RGB conversion. A frame's score is the mean per-pixel motion length its
    vectors describe, divided by the frame's width plus height. The item score averages eligible frames with
    vectors, excluding the first frame and any frame whose preceding timestamp step differs from the median step
    by at least half that median. It is null for an unsupported stream or when no frame qualifies. A score holds
    for one encoder and frame rate, because both decide which vectors a frame carries. The filter passes at or
    above ``min_score``; with ``min_score`` unset it records the score without deciding. It runs on the CPU inside
    the host's decode pass.
    """

    device: ClassVar[FilterDevice] = "cpu"
    side_data: ClassVar[frozenset[FrameSideData]] = frozenset({FrameSideData.MOTION_VECTORS})
    # Bump when the same stream and settings could receive a different score, null or decision: a change to the
    # domain (codecs, picture types, interlacing), frame selection or eligibility, the
    # per-frame metric or its normalization, the null rule, the threshold comparison, what FFmpeg reports for the
    # vectors, picture types, interlacing or frame size, or the display timestamps the packet index derives.
    CONTRACT_VERSION: ClassVar[int] = 1

    kind: Literal["motion"] = Field(description="Selects the motion frame-filter plugin.")
    min_score: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description=(
            "A score at or above this value passes the filter; a lower or null score fails it. "
            "Whether the item is rejected depends on the host's decision mode. "
            "Unset records the score without deciding."
        ),
    )

    @property
    def deciding(self) -> bool:
        """Return whether this filter can reject a source."""
        return self.min_score is not None

    @property
    def contract(self) -> dict[str, object]:
        """Return every setting that defines motion results."""
        return {
            "kind": self.kind,
            "name": self.name,
            "version": self.CONTRACT_VERSION,
            "min_score": self.min_score,
            "sampling": "every-display-frame-v1",
            "reduction": "frame-mean-block-area-v1",
        }
