# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for PyAV video stream probing."""

import io
from types import SimpleNamespace
from typing import Any, cast

import av
import pytest

from cosmos_curator.sensors.containers.mp4.errors import MissingTimeBaseError
from cosmos_curator.sensors.containers.mp4.probing import probe_open_video_stream
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as rf


@pytest.mark.parametrize("index_method", ["full_demux", None])
def test_probe_open_video_stream_refuses_an_invalid_index_method(index_method: object) -> None:
    """Anything but a ``VideoIndexCreationMethod`` member, its string value included, is a caller fault."""
    with (
        av.open(io.BytesIO(rf.CLIP.read_bytes())) as container,
        pytest.raises(ValueError, match="unsupported index_method"),
    ):
        probe_open_video_stream(container, 0, cast("VideoIndexCreationMethod", index_method))


@pytest.mark.parametrize("time_base", [None, av.AVRational(0, 1)])
def test_probe_open_video_stream_refuses_missing_time_base(time_base: object) -> None:
    """A video stream without a time base raises MissingTimeBaseError."""
    fake_stream = SimpleNamespace(index=3, time_base=time_base)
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
