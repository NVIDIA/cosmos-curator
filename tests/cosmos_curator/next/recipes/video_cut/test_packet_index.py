# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packet-index measurements used by video cutting."""

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cosmos_curator.next.media.failures import InvalidMediaError
from cosmos_curator.next.media.spans import last_frame_end_ns, round_pts_to_ns
from cosmos_curator.next.recipes.video_cut import packet_index
from cosmos_curator.sensors.containers.mp4.errors import UnindexableVideoError
from cosmos_curator.sensors.containers.video import make_index_and_metadata
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from cosmos_curator.sensors.data.video import VideoIndex


def test_multiframe_index_preserves_a_zero_bit_rate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A measured multi-frame zero remains available to minimum-rate gates."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"indexed")
    timestamps = np.array([0, 1], dtype=np.int64)
    index = VideoIndex(
        offset=timestamps,
        size=np.ones(2, dtype=np.int64),
        pts_ns=timestamps,
        pts_stream=timestamps,
        is_keyframe=np.array([True, False]),
        is_discard=np.zeros(2, dtype=np.bool_),
        kf_pts_ns=timestamps[:1],
        kf_pts_stream=timestamps[:1],
        time_base=Fraction(1, 1),
    )
    monkeypatch.setattr(
        packet_index,
        "make_index_and_metadata",
        Mock(return_value=(index, SimpleNamespace(bit_rate_bps=0))),
    )

    _actual_index, bit_rate_bps = packet_index.filter_index(path)

    assert bit_rate_bps == 0


def test_unindexable_video_refusal_becomes_invalid_media_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unindexable-video refusal from sensors becomes terminal invalid media."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"indexed")
    error = UnindexableVideoError("video cannot be indexed")
    monkeypatch.setattr(packet_index, "make_index_and_metadata", Mock(side_effect=error))

    with pytest.raises(InvalidMediaError, match="Source cannot be packet-indexed"):
        packet_index.filter_index(path)


def test_plain_value_error_propagates_unwrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Plain ValueError from indexing propagates as ValueError instead of becoming InvalidMediaError."""
    path = tmp_path / "source.mp4"
    path.write_bytes(b"indexed")
    monkeypatch.setattr(
        packet_index,
        "make_index_and_metadata",
        Mock(side_effect=ValueError("unsupported index_method: 'bogus'")),
    )

    with pytest.raises(ValueError, match="unsupported index_method"):
        packet_index.filter_index(path)


@pytest.fixture
def hybrid_sidx_mp4(tmp_path: Path) -> Path:
    """Write a valid 20 s 30 fps hybrid MP4 whose moov+sidx header path stops at the first fragment."""
    output = tmp_path / "hybrid_sidx.mp4"
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None, "ffmpeg must be available on PATH"
    subprocess.run(  # noqa: S603
        [
            ffmpeg_bin,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=30",
            "-t",
            "20",
            "-c:v",
            "libopenh264",
            "-bf",
            "0",
            "-g",
            "360",
            "-b:v",
            "200k",
            "-movflags",
            "+frag_keyframe+global_sidx+default_base_moof",
            str(output),
        ],
        check=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
    )
    with output.open("rb") as stream:
        # FULL_DEMUX must reach every frame even when the MP4 header describes
        # only an initial fragment of the stream.
        full_index, _ = make_index_and_metadata(stream, index_method=VideoIndexCreationMethod.FULL_DEMUX)
    assert len(full_index) == 600, "fixture must contain all 600 frames"
    return output


@pytest.mark.integration
def test_filter_index_reads_all_frames_from_hybrid_sidx_mp4(hybrid_sidx_mp4: Path) -> None:
    """Full-demux packet indexing reaches every fragment of a hybrid MP4 carrying a sidx."""
    index, _bit_rate_bps = packet_index.filter_index(hybrid_sidx_mp4)

    assert len(index) == 600
    assert len(index.display_pts_ns) == 600
    first_ns = round_pts_to_ns(int(index.display_pts_stream[0]), index.time_base)
    timestamps_ns = np.array(
        [round_pts_to_ns(int(pts), index.time_base) - first_ns for pts in index.display_pts_stream],
        dtype=np.int64,
    )
    extent_ns = last_frame_end_ns(timestamps_ns, duration_ns=20_000_000_000, source_frame_rate=30.0)
    assert extent_ns == 20_000_000_000
