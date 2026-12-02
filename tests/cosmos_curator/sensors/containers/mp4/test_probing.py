# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for PyAV video stream probing."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

from cosmos_curator.sensors.containers.mp4.errors import MissingTimeBaseError
from cosmos_curator.sensors.containers.mp4.probing import probe_open_video_stream
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod


def test_probe_open_video_stream_refuses_missing_time_base() -> None:
    """A video stream without a time base raises MissingTimeBaseError."""
    fake_stream = SimpleNamespace(index=3, time_base=None)
    fake_container = SimpleNamespace(
        streams=SimpleNamespace(video=[fake_stream]),
        demux=lambda *, video: (),  # noqa: ARG005
    )

    with pytest.raises(MissingTimeBaseError, match="Time base is None for video stream 3"):
        probe_open_video_stream(
            cast("Any", fake_container),
            0,
            VideoIndexCreationMethod.FULL_DEMUX,
        )
