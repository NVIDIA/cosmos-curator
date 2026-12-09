# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The staged TransNetV2 checkpoint finds the cut in a synthetic two-scene source on a GPU."""

from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.video_cut.config import ExecutionConfig, TransNetV2Config
from cosmos_curator.next.recipes.video_cut.contracts import make_source_id
from cosmos_curator.next.recipes.video_cut.transnetv2 import TransNetV2Planner, decode_sources, validate_weights

_URI = "s3://test-bucket/two-scenes.mp4"
_FRAME_RATE = 25
_SCENE_FRAMES = 3 * _FRAME_RATE
_CUT_NS = 3_000_000_000
_BOUNDARY_TOLERANCE_NS = 200_000_000


@pytest.fixture
def two_scene_video(tmp_path: Path) -> Path:
    """Encode two static 3 s scenes at 25 fps that differ in both texture and palette."""
    height, width = 96, 128
    rows, columns = np.indices((height, width))
    checkerboard = ((rows // 16 + columns // 16) % 2).astype(bool)[..., None]
    stripes = ((columns // 8) % 2).astype(bool)[..., None]
    # Unrelated textures in disjoint colors make the cut unambiguous, and static scenes
    # leave nothing inside either scene to mistake for a cut.
    scenes = (
        np.where(checkerboard, [20, 30, 120], [240, 230, 140]).astype(np.uint8),
        np.where(stripes, [200, 40, 40], [40, 200, 80]).astype(np.uint8),
    )
    path = tmp_path / "two-scenes.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=_FRAME_RATE)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for index in range(2 * _SCENE_FRAMES):
            frame = av.VideoFrame.from_ndarray(scenes[index // _SCENE_FRAMES], format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, _FRAME_RATE)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


@pytest.mark.env("default")
def test_staged_checkpoint_cuts_between_two_scenes(two_scene_video: Path) -> None:
    """Real GPU inference splits the source into scenes whose boundary lies within 0.2 s of the cut."""
    validate_weights()
    execution = ExecutionConfig()
    # Use the CPU decode stage so this GPU-only test consumes the complete production schema.
    source = {
        "source_id": make_source_id(_URI),
        "source_uri": _URI,
        "listed_size_bytes": two_scene_video.stat().st_size,
        "media_bytes": two_scene_video.read_bytes(),
        "media_error": None,
    }
    decoded = decode_sources(pa.Table.from_pylist([source]), execution=execution, gates=None, block=None)
    planner = TransNetV2Planner(
        split=TransNetV2Config(threshold=0.4, min_duration_s=1.0, max_duration_s=60.0), execution=execution
    )

    (result,) = planner(decoded).to_pylist()

    assert result["error_stage"] is None, result["error_message"]
    spans = result["spans"]
    assert len(spans) >= 2, spans
    boundaries = [edge for left, right in pairwise(spans) for edge in (left["end_ns"], right["start_ns"])]
    assert any(abs(edge - _CUT_NS) <= _BOUNDARY_TOLERANCE_NS for edge in boundaries), spans
