# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provide filter configs and probes shared by host decode tests."""

from typing import ClassVar

from cosmos_curator.next.filters.base import FilterFrame
from cosmos_curator.next.filters.config_base import FilterDevice, FrameSideData, RateSampledFilterConfig


class PlainConfig(RateSampledFilterConfig):
    """Select frames without declaring decoder side data."""

    device: ClassVar[FilterDevice] = "cpu"
    max_prepared_bytes_per_sample: ClassVar[int] = 0


class VectorConfig(PlainConfig):
    """Declare motion vectors as the decoder side data the plugin reads."""

    side_data: ClassVar[frozenset[FrameSideData]] = frozenset({FrameSideData.MOTION_VECTORS})


class SideDataProbe:
    """Record whether each offered frame carries motion vectors."""

    def __init__(self, config: PlainConfig) -> None:
        """Start recording frames with the given sampling config."""
        self.config = config
        self.seen: list[bool] = []

    def prepare(self, frame: FilterFrame) -> None:
        """Record whether this frame exports motion vectors."""
        self.seen.append(frame.video_frame.side_data.get("MOTION_VECTORS") is not None)
