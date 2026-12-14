# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test shared packet indexing for video cutting and clip scoring."""

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest

from cosmos_curator.next.media import packet_index
from cosmos_curator.next.media.failures import InvalidMediaError
from cosmos_curator.next.media.spans import last_frame_end_ns, round_pts_to_ns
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


def test_invalid_data_refusal_becomes_invalid_media_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An invalid-data error during indexing becomes terminal invalid media."""
    error = av.error.InvalidDataError(0, "invalid data")
    monkeypatch.setattr(packet_index, "make_index_and_metadata", Mock(side_effect=error))
    source = tmp_path / "source.mp4"
    source.write_bytes(b"")
    with pytest.raises(InvalidMediaError, match="cannot be packet-indexed"):
        packet_index.filter_index(source, 1_000_000_000)


def test_filter_index_refuses_index_with_no_displayable_frames(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A source whose packets are all flagged discard is refused as invalid media for filter sampling."""
    count = 2
    pts_ns = np.array([0, 1_000_000_000], dtype=np.int64)
    is_keyframe = np.zeros(count, dtype=bool)
    is_keyframe[0] = True
    is_discard = np.ones(count, dtype=bool)
    index = VideoIndex(
        offset=np.arange(count, dtype=np.int64),
        size=np.ones(count, dtype=np.int64),
        pts_ns=pts_ns,
        pts_stream=np.arange(count, dtype=np.int64),
        is_keyframe=is_keyframe,
        is_discard=is_discard,
        kf_pts_ns=pts_ns[:1],
        kf_pts_stream=np.array([0], dtype=np.int64),
        time_base=Fraction(1, 1_000_000_000),
    )
    metadata = SimpleNamespace(bit_rate_bps=2000)
    monkeypatch.setattr(packet_index, "make_index_and_metadata", Mock(return_value=(index, metadata)))
    source = tmp_path / "source.mp4"
    source.write_bytes(b"")
    with pytest.raises(InvalidMediaError, match="no displayable frames in its packet index"):
        packet_index.filter_index(source, 1_000_000_000)


def test_filter_index_refuses_last_frame_past_probed_duration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Apply the duration bound for the fixed-stride call form, and accept equality there."""
    count = 3
    pts_ns = np.array([0, 1_000_000_000, 2_000_000_000], dtype=np.int64)
    is_keyframe = np.zeros(count, dtype=bool)
    is_keyframe[0] = True
    index = VideoIndex(
        offset=np.arange(count, dtype=np.int64),
        size=np.ones(count, dtype=np.int64),
        pts_ns=pts_ns,
        pts_stream=np.arange(count, dtype=np.int64),
        is_keyframe=is_keyframe,
        is_discard=np.zeros(count, dtype=bool),
        kf_pts_ns=pts_ns[:1],
        kf_pts_stream=np.array([0], dtype=np.int64),
        time_base=Fraction(1, 1_000_000_000),
    )
    metadata = SimpleNamespace(bit_rate_bps=2000)
    monkeypatch.setattr(packet_index, "make_index_and_metadata", Mock(return_value=(index, metadata)))
    source = tmp_path / "source.mp4"
    source.write_bytes(b"")
    unbounded_index, unbounded_bit_rate_bps = packet_index.filter_index(source)
    assert unbounded_index is index
    assert unbounded_bit_rate_bps == 2000
    actual_index, bit_rate_bps = packet_index.filter_index(source, 2_000_000_000)
    assert actual_index is index
    assert bit_rate_bps == 2000
    with pytest.raises(InvalidMediaError, match="past the probed duration"):
        packet_index.filter_index(source, 1_999_999_999)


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
