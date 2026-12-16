# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build runtime frame-filter plugins from import-light configurations."""

from typing import Any, assert_never

from cosmos_curator.next.filters.aesthetic.config import AestheticFilterConfig
from cosmos_curator.next.filters.base import FrameFilter
from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.config import FrameFilterConfig
from cosmos_curator.next.filters.motion.config import MotionFilterConfig
from cosmos_curator.next.filters.object_presence.config import ObjectPresenceFilterConfig


def build_filter(config: FrameFilterConfig) -> FrameFilter[Any]:
    """Build the runtime plugin selected by a validated filter configuration."""
    # Each case imports its own plugin, so importing this module loads no plugin runtime
    # and a process loads only the plugins it builds.
    match config:
        case BlockinessFilterConfig():
            from cosmos_curator.next.filters.blockiness.plugin import BlockinessFilter  # noqa: PLC0415

            return BlockinessFilter(config)
        case AestheticFilterConfig():
            from cosmos_curator.next.filters.aesthetic.plugin import AestheticFilter  # noqa: PLC0415

            return AestheticFilter(config)
        case MotionFilterConfig():
            from cosmos_curator.next.filters.motion.plugin import MotionFilter  # noqa: PLC0415

            return MotionFilter(config)
        case ObjectPresenceFilterConfig():
            from cosmos_curator.next.filters.object_presence.plugin import ObjectPresenceFilter  # noqa: PLC0415

            return ObjectPresenceFilter(config)
        case _:
            assert_never(config)
