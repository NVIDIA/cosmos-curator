# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test shared packet indexing for video cutting, clip scoring, and transcoding."""

import io
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO
from unittest.mock import Mock

import attrs
import av
import numpy as np
import pytest

from cosmos_curator.next.media import packet_index
from cosmos_curator.next.media.failures import InvalidMediaError
from cosmos_curator.next.media.spans import last_frame_end_ns, round_pts_to_ns
from cosmos_curator.sensors.containers.mp4 import box_probe
from cosmos_curator.sensors.containers.mp4.box_probe import BoxIndex
from cosmos_curator.sensors.containers.mp4.errors import UnindexableVideoError
from cosmos_curator.sensors.containers.mp4.indexing import read_box_index
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.containers.mp4.probing import IncompletePacketError
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as rf


def _write(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "source.mp4"
    path.write_bytes(data)
    return path


def _patch_probe(monkeypatch: pytest.MonkeyPatch, edit: Callable[[VideoProbe], VideoProbe]) -> None:
    """Make the indexer's probe return its probe changed by *edit*."""

    def edited_index(stream: BinaryIO, **kwargs: bool) -> BoxIndex:
        box_index = read_box_index(stream, **kwargs)
        return attrs.evolve(box_index, probe=edit(box_index.probe))

    monkeypatch.setattr(packet_index, "read_box_index", edited_index)


def _decoded_pts(path: Path) -> list[int]:
    with av.open(str(path)) as container:
        return [frame.pts for frame in container.decode(container.streams.video[0])]


@pytest.mark.parametrize(
    ("build", "bit_rate_bps"),
    [(rf.CLIP.read_bytes, 1_408_144), (rf.lead_in_clip, 1_739_475)],
    ids=["ordinary", "trimmed-between-keyframes"],
)
def test_bit_rate_counts_every_packet_over_its_presentation_span(
    tmp_path: Path, build: Callable[[], bytes], bit_rate_bps: int
) -> None:
    """Every packet's bits over first-to-last start plus the last spacing, discarded packets included."""
    assert packet_index.index_packets(_write(tmp_path, build())).bit_rate_bps == bit_rate_bps


def test_multiframe_index_preserves_a_zero_bit_rate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A measured multi-frame zero remains available to minimum-rate gates."""
    _patch_probe(monkeypatch, lambda probe: attrs.evolve(probe, size=np.zeros(len(probe), dtype=np.int64)))

    assert packet_index.index_packets(_write(tmp_path, rf.CLIP.read_bytes())).bit_rate_bps == 0


def test_single_frame_index_has_no_bit_rate(tmp_path: Path) -> None:
    """A single-frame index has no presentation span over which to measure a rate."""
    index = packet_index.index_packets(_write(tmp_path, rf.mpeg4_part2_clip(frame_count=1)))

    assert len(index.display_pts_stream) == 1
    assert index.bit_rate_bps is None


@pytest.mark.parametrize(
    "build",
    [
        rf.BFRAME_CLIP.read_bytes,
        rf.lead_in_clip,
        lambda: rf.with_edit(rf.lead_in_clip(), segment_duration=646),
        lambda: rf.with_edit(rf.lead_in_clip(), segment_duration=100_000, media_time=12 * rf.CLIP_FRAME_TICKS + 200),
        rf.empty_edit_clip,
        rf.gop_fragmented_clip,
        rf.sidx_moov_and_fragments_clip,
        lambda: rf.mpeg4_part2_clip(max_b_frames=2),
        rf.audio_then_two_video_tracks_clip,
    ],
    ids=[
        "bframes",
        "trimmed-between-keyframes",
        "segment-ends-early",
        "edit-mid-frame",
        "empty-edit",
        "fragmented",
        "moov-and-fragments-global-sidx",
        "mpeg4-part2-bframes",
        "audio-track-first",
    ],
)
def test_display_pts_are_the_decoders_timestamps(tmp_path: Path, build: Callable[[], bytes]) -> None:
    """The index presents exactly the frames, at exactly the timestamps, a sequential PyAV decode reports."""
    path = _write(tmp_path, build())

    index = packet_index.index_packets(path)

    assert index.display_pts_stream.tolist() == _decoded_pts(path)
    assert index.display_pts_ns.tolist() == [
        ticks * 1_000_000_000 * index.time_base.numerator // index.time_base.denominator
        for ticks in index.display_pts_stream.tolist()
    ]
    assert not any(array.flags.writeable for array in (index.display_pts_stream, index.display_pts_ns))
    assert not index.keyframe_ticks.flags.writeable


def test_trimmed_video_keeps_its_lead_in_keyframe(tmp_path: Path) -> None:
    """A trim between keyframes presents 31 of 43 frames; decoding still starts at the lead-in keyframe."""
    index = packet_index.index_packets(_write(tmp_path, rf.lead_in_clip()))

    assert len(index.display_pts_stream) == 31
    assert index.keyframe_ticks.tolist() == [-12 * rf.CLIP_FRAME_TICKS]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda probe: attrs.evolve(probe, is_keyframe=np.zeros(len(probe), dtype=np.bool_)), "contains no keyframes"),
        (
            lambda probe: attrs.evolve(probe, dts=np.concatenate([probe.dts[:1], probe.dts[:-1]])),
            "has 1 packet repeating a PTS",
        ),
        (lambda probe: attrs.evolve(probe, height=0), "has invalid dimensions"),
    ],
    ids=["no-keyframe", "duplicate-pts", "invalid-dimensions"],
)
def test_index_refusals_become_invalid_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: Callable[[VideoProbe], VideoProbe], message: str
) -> None:
    """A stream without a keyframe, with a repeated presentation time, or without dimensions is invalid media."""
    _patch_probe(monkeypatch, edit)

    with pytest.raises(InvalidMediaError, match=f"Source cannot be packet-indexed: video stream 0 {message}"):
        packet_index.index_packets(_write(tmp_path, rf.CLIP.read_bytes()))


@pytest.mark.parametrize(
    ("module", "name", "refusal"),
    [
        (packet_index, "read_box_index", UnindexableVideoError("video cannot be indexed")),
        (box_probe, "probe_open_video_stream", av.error.InvalidDataError(0, "invalid data")),
        (box_probe, "probe_open_video_stream", IncompletePacketError("packet 0 has pos=None")),
    ],
    ids=["sensor-refusal", "pyav-invalid-data", "incomplete-packet"],
)
def test_media_refusals_become_invalid_media_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: object, name: str, refusal: Exception
) -> None:
    """Typed sensor refusals, PyAV invalid-data errors, and incomplete packets become terminal invalid media."""
    monkeypatch.setattr(module, name, Mock(side_effect=refusal))

    with pytest.raises(InvalidMediaError, match="Source cannot be packet-indexed"):
        packet_index.index_packets(_write(tmp_path, rf.CLIP.read_bytes()))


def test_source_that_is_not_mp4_is_invalid_media(tmp_path: Path) -> None:
    """A Matroska source has no MP4 boxes to index."""
    buffer = io.BytesIO()
    with av.open(str(rf.CLIP)) as source, av.open(buffer, mode="w", format="matroska") as sink:
        output = sink.add_stream_from_template(source.streams.video[0])
        for packet in source.demux(source.streams.video[0]):
            if packet.dts is not None:
                packet.stream = output
                sink.mux(packet)

    with pytest.raises(InvalidMediaError, match="Source cannot be packet-indexed"):
        packet_index.index_packets(_write(tmp_path, buffer.getvalue()))


def test_source_without_video_is_invalid_media(tmp_path: Path) -> None:
    """An audio-only source has no video stream to index."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("aac", rate=48000)
        stream.layout = "mono"
        silence = av.AudioFrame.from_ndarray(np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono")
        silence.sample_rate = 48000
        container.mux(stream.encode(silence))
        container.mux(stream.encode(None))

    with pytest.raises(
        InvalidMediaError, match="Source cannot be packet-indexed: video stream index 0 is out of range"
    ):
        packet_index.index_packets(_write(tmp_path, buffer.getvalue()))


def test_index_refuses_an_index_with_no_presented_frame_for_an_extent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source whose packets are all discarded is refused as invalid media for an extent consumer."""
    _patch_probe(monkeypatch, lambda probe: attrs.evolve(probe, is_discard=np.ones(len(probe), dtype=np.bool_)))
    path = _write(tmp_path, rf.CLIP.read_bytes())

    assert not len(packet_index.index_packets(path).display_pts_stream)
    with pytest.raises(InvalidMediaError, match="no displayable frames in its packet index"):
        packet_index.index_packets(path, 1_000_000_000)


def test_index_refuses_last_frame_past_probed_duration(tmp_path: Path) -> None:
    """Apply the duration bound for the fixed-stride call form, and accept equality there."""
    path = _write(tmp_path, rf.CLIP.read_bytes())
    span_ns = 239 * rf.CLIP_FRAME_TICKS * 1_000_000_000 // rf.CLIP_TIMESCALE

    assert len(packet_index.index_packets(path).display_pts_ns) == 240
    assert packet_index.index_packets(path, span_ns).display_pts_ns[-1] == span_ns
    with pytest.raises(InvalidMediaError, match="past the probed duration"):
        packet_index.index_packets(path, span_ns - 1)


def test_plain_value_error_propagates_unwrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Plain ValueError from indexing propagates as ValueError instead of becoming InvalidMediaError."""
    monkeypatch.setattr(
        packet_index, "read_box_index", Mock(side_effect=ValueError("unsupported index_method: 'bogus'"))
    )

    with pytest.raises(ValueError, match="unsupported index_method"):
        packet_index.index_packets(_write(tmp_path, rf.CLIP.read_bytes()))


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
    return output


@pytest.mark.integration
def test_index_reads_all_frames_from_hybrid_sidx_mp4(hybrid_sidx_mp4: Path) -> None:
    """Packet indexing reaches every fragment of a hybrid MP4 carrying a sidx."""
    index = packet_index.index_packets(hybrid_sidx_mp4)

    assert len(index.display_pts_stream) == 600
    first_ns = round_pts_to_ns(int(index.display_pts_stream[0]), index.time_base)
    timestamps_ns = np.array(
        [round_pts_to_ns(int(ticks), index.time_base) - first_ns for ticks in index.display_pts_stream],
        dtype=np.int64,
    )
    extent_ns = last_frame_end_ns(timestamps_ns, duration_ns=20_000_000_000, source_frame_rate=30.0)
    assert extent_ns == 20_000_000_000
