# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The decoded frame a host hands to every plugin that selected it."""

from unittest.mock import Mock

import av
import numpy as np
import pytest

from cosmos_curator.next.filters.base import FilterFrame


def test_rgb_converts_once_on_first_use() -> None:
    """Conversion waits for the first ``rgb()`` call, and a later call reuses its array."""
    video_frame = Mock(spec=av.VideoFrame)
    video_frame.to_ndarray.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
    frame = FilterFrame(video_frame)
    assert video_frame.to_ndarray.call_count == 0
    frame.rgb()
    frame.rgb()
    video_frame.to_ndarray.assert_called_once_with(format="rgb24")


def test_rgb_rejects_writes() -> None:
    """Refuse writes to the shared RGB array."""
    frame = FilterFrame(av.VideoFrame(2, 2, "rgb24"))
    with pytest.raises(ValueError, match="assignment destination is read-only"):
        frame.rgb()[0, 0, 0] = 1
