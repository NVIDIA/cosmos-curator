# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Video helpers borrow binary streams and preserve ownership through errors and retries."""

import io
from collections.abc import Callable
from typing import Any, BinaryIO, cast

import av
import numpy as np
import pytest

from cosmos_curator.sensors.containers import video
from cosmos_curator.sensors.containers.mp4 import probing
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.containers.mp4.probing import HeaderIndexUnavailableError
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as fixtures

_OPERATIONS = [
    index_video,
    video.make_index_and_metadata,
    video.video_probe,
    video.resolve_auto_index_method_for_source,
]


class _BinaryStream:
    """A file-like implementation that does not inherit from a standard-library IO class."""

    def __init__(self, data: bytes) -> None:
        self._stream = io.BytesIO(data)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 -- delegate IO methods to test structural compatibility.
        return getattr(self._stream, name)


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_video_helpers_borrow_custom_streams(operation: Callable[[BinaryIO], object]) -> None:
    """Readable, seekable objects work from any initial position and stay usable after probing."""
    data = fixtures.CLIP.read_bytes()
    stream = _BinaryStream(data)
    assert not isinstance(stream, io.BufferedIOBase)
    stream.seek(123)

    operation(cast("BinaryIO", stream))

    assert not stream.closed
    stream.seek(0)
    assert stream.read(4) == data[:4]


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("capability", ["readable", "seekable"])
def test_video_helpers_reject_unusable_streams(operation: Callable[[BinaryIO], object], capability: str) -> None:
    """Invalid stream capabilities fail before parsing and leave the stream open."""
    stream = _BinaryStream(b"unused")
    setattr(stream, capability, lambda: False)

    with pytest.raises(ValueError, match="readable and seekable"):
        operation(cast("BinaryIO", stream))

    assert not stream.closed
    assert stream.tell() == 0


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_video_helpers_leave_failed_sources_open(operation: Callable[[BinaryIO], object]) -> None:
    """Malformed input does not transfer ownership of the caller's stream."""
    stream = _BinaryStream(b"not a video")

    with pytest.raises((ValueError, av.FFmpegError)):
        operation(cast("BinaryIO", stream))

    assert not stream.closed
    stream.seek(0)
    assert stream.read() == b"not a video"


@pytest.mark.parametrize("operation", [video.make_index_and_metadata, video.video_probe])
@pytest.mark.parametrize("fallback", ["composition_offset", "missing_header"])
def test_auto_fallback_rewinds_the_borrowed_stream(
    operation: Callable[..., Any], fallback: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A consumed probe or missing header retries on the same open stream without dropping packets."""
    data = fixtures.CLIP.read_bytes()
    expected = operation(io.BytesIO(data), index_method=VideoIndexCreationMethod.FULL_DEMUX)
    if fallback == "composition_offset":
        original_probe = video._has_composition_offset

        def composition_offset(container: av.container.InputContainer, stream_idx: int) -> bool:
            original_probe(container, stream_idx)
            return True

        monkeypatch.setattr(video, "_has_composition_offset", composition_offset)
    else:

        def unavailable(*_args: object) -> None:
            msg = "no header entries"
            raise HeaderIndexUnavailableError(msg)

        monkeypatch.setattr(video, "_get_video_index_from_header", unavailable)
        monkeypatch.setattr(probing, "_get_video_index_from_header", unavailable)

    stream = _BinaryStream(data)
    stream.seek(123)
    actual = operation(cast("BinaryIO", stream))
    if isinstance(expected, tuple):
        expected, actual = expected[0], actual[0]
    for field in ("offset", "size", "is_keyframe"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    assert not stream.closed
