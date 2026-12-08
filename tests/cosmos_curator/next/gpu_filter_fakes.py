# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise GPU frame-filter hosts without a GPU plugin or model."""

from typing import ClassVar
from unittest.mock import Mock

from cosmos_curator.next.filters.base import FrameFilter
from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.config_base import FilterDevice


class FakeGpuFilterConfig(BlockinessFilterConfig):
    """Use an existing discriminator to validate GPU settings from model instances.

    Pass the instance into the host config: serializing it loses the
    test-only device override.
    """

    device: ClassVar[FilterDevice] = "gpu"
    max_prepared_bytes_per_sample: ClassVar[int] = 4 * 4 * 3


def stub_gpu_filter(config: FakeGpuFilterConfig) -> Mock:
    """Return a plugin double that prepares a bounded crop of the input RGB frame."""
    plugin = Mock(spec=FrameFilter, config=config)
    plugin.prepare.side_effect = lambda frame_rgb: frame_rgb[:4, :4]
    return plugin
