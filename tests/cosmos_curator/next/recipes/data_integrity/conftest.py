# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared fixtures for the data-integrity recipe tests.

Synthetic sessions are built by running the *real* engine (see
``_engine_fixtures.make_result``) rather than hand-assembling measurements: half of
what the store tests assert is that a value survives the trip from the kernel through
Arrow and back, so a faked measurement would fake the thing under test.
"""

import io
import os
import pathlib
from collections.abc import Callable

import av
import numpy as np
import pytest

from cosmos_curator.next.recipes.mp4_index.config import ResolvedMp4IndexConfig
from cosmos_curator.next.recipes.mp4_index.contracts import CONTAINER_KIND_NONFRAGMENTED, make_video_id
from cosmos_curator.next.recipes.mp4_index.processing import process_one_video
from tests.cosmos_curator.next.recipes.mp4_index._record_fixtures import expanded_row, write_index_rows
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as real_mp4

HZ_100_PERIOD_NS = 10_000_000  # one sample every 10 ms at 100 Hz


@pytest.fixture
def perfect() -> Callable[..., list[int]]:
    """Build ``n`` timestamps exactly one 100 Hz period apart."""

    def _make(n: int = 10) -> list[int]:
        return [i * HZ_100_PERIOD_NS for i in range(n)]

    return _make


@pytest.fixture
def drifting() -> Callable[..., list[int]]:
    """Build ``n`` timestamps at a uniformly wrong rate, ``percent`` off 100 Hz."""

    def _make(n: int = 10, *, percent: float = 1.0) -> list[int]:
        period = int(HZ_100_PERIOD_NS * (1.0 + percent / 100.0))
        return [i * period for i in range(n)]

    return _make


@pytest.fixture
def store_root(tmp_path: pathlib.Path) -> str:
    """Point at a local store root that does not exist yet, so the first write has to create it."""
    return str(tmp_path / "di-store")


# B-frame test files are NOT encoded on the fly. The ffmpeg we ship is the LGPL
# build, whose only H.264 encoder is openh264 -- and openh264 CANNOT emit
# B-frames; the encoder that can, libx264, is GPL and deliberately not bundled.
# So a ``bf=N`` encode option is silently ignored and yields a B-frame-free
# stream. Instead we read a small clip pre-encoded with libx264 + B-frames and
# checked into the repo -- decoding B-frames works in any ffmpeg build; only
# *encoding* them needs libx264.
_BFRAME_CLIP = (
    pathlib.Path(__file__).resolve().parents[3] / "pipelines" / "video" / "data" / "test_clip_10s_bframes.mp4"
)


@pytest.fixture
def h264_video() -> Callable[..., bytes]:
    """Return a factory for an H.264 MP4 with (``bframes`` > 0) or without B-frames.

    A copy of the sensor tests' fixture of the same name, which is not an ancestor
    conftest for these tests. Kept as a copy rather than hoisted to a shared ancestor
    because that conftest would import ``av`` for every collection under
    ``tests/cosmos_curator``.

    For ``bframes > 0`` it returns the checked-in libx264 B-frame clip (the bundled
    openh264 encoder can't make B-frames here -- see ``_BFRAME_CLIP``); the exact count
    is not significant, only that the stream has B-frames. For ``bframes == 0`` it
    encodes a tiny clip live (any H.264 encoder handles that).

    ``frames`` sets how long that live clip runs, at 30 fps. It is what lets a session
    hold sensors that stopped at different times, which is the only way a session-grain
    measurement has anything to measure.
    """

    def _make(*, bframes: int = 0, frames: int = 30) -> bytes:
        if bframes > 0:
            return _BFRAME_CLIP.read_bytes()
        buffer = io.BytesIO()
        with av.open(buffer, mode="w", format="mp4") as container:
            stream = container.add_stream("h264", rate=30)
            stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
            stream.codec_context.options = {"bf": "0", "g": "30"}
            for i in range(frames):
                frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), i, dtype=np.uint8), format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        return buffer.getvalue()

    return _make


@pytest.fixture(scope="session")
def short_header_video() -> bytes:
    """Return a DASH MP4 whose header index ends before its 600-packet stream."""
    return real_mp4.mpeg4_part2_clip("frag_keyframe+empty_moov+default_base_moof+dash", frame_count=600, gop_size=30)


#: Epoch-scale, so a sensor timeline cannot be mistaken for a container's own: PTS is
#: counted from the start of one file and starts at or near zero.
_SENSOR_EPOCH_NS = 1_767_225_600_000_000_000  # 2026-01-01T00:00:00Z

#: One frame at 30 fps, matching what :func:`h264_video` encodes.
_FRAME_PERIOD_NS = 33_333_333


@pytest.fixture
def sensor_timeline() -> Callable[..., pathlib.Path]:
    """Return a factory appending a real index row with recorded EOF timestamps.

    Cross-sensor checks need indexed sensor clocks; container PTS cannot establish rig sync.
    """

    def _write(
        video: pathlib.Path,
        *,
        frames: int,
        start_ns: int = _SENSOR_EPOCH_NS,
        period_ns: int = _FRAME_PERIOD_NS,
    ) -> pathlib.Path:
        output = video.parent.parent / f"{video.parent.name}-mp4-index"
        config = ResolvedMp4IndexConfig.model_validate(
            {
                "schema_version": 1,
                "kind": "mp4-index",
                "input": {
                    "path_prefix": str(video.parent),
                    "globs": ["*.mp4"],
                    "container_kind": CONTAINER_KIND_NONFRAGMENTED,
                },
                "output": {"path": str(output)},
            }
        )
        location = str(video.resolve())
        result = process_one_video({"video_id": make_video_id(location), "media_location": location}, config=config)
        assert result["status"] == "success", result["error_message"]
        row = expanded_row(result)
        assert len(row["frames"]) == frames
        for i, frame in enumerate(row["frames"]):
            frame["eof_ns"] = start_ns + i * period_ns
        manifest = output / "manifest.lance"
        write_index_rows([row], str(manifest), mode="append" if manifest.exists() else "create")
        return manifest

    return _write


@pytest.fixture
def unreachable_video(h264_video: Callable[..., bytes]) -> Callable[[pathlib.Path], pathlib.Path]:
    """Write a real video that cannot be read, the local stand-in for an expired token.

    A mode-000 file lists like any other and then fails on open with ``PermissionError``,
    which leaves its session INCOMPLETE. That makes "the listing worked and the read did
    not" reachable without patching anything -- which matters most for the pipeline
    tests, where the read happens in a Ray worker a driver-side monkeypatch never touches.
    """
    if os.geteuid() == 0:
        pytest.skip("root reads a mode-000 file regardless, so the stream would be reachable")

    def _write(path: pathlib.Path) -> pathlib.Path:
        path.write_bytes(h264_video())
        path.chmod(0o000)
        return path

    return _write
