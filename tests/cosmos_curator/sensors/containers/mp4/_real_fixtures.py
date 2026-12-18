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
"""Real MP4 clips, and the box walker's reading of them, for tests comparing it against PyAV.

Unlike ``_box_fixtures.py``'s hand-packed boxes, these carry decodable media, so PyAV opens them.
"""

import functools
import io
import itertools
import pathlib
import struct
import tempfile
from fractions import Fraction

import av
import numpy as np

from cosmos_curator.sensors.containers.mp4 import box_locate
from cosmos_curator.sensors.containers.mp4.box_primitives import find_box, read_box_header
from cosmos_curator.sensors.containers.mp4.fragment_table import parse_fragment_table
from cosmos_curator.sensors.containers.mp4.moof_walk import walk_moofs
from cosmos_curator.sensors.containers.mp4.moov import parse_video_track
from cosmos_curator.sensors.containers.mp4.moov_track import VideoTrack
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.containers.mp4.probing import probe_open_video_stream
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod

REAL_CLIP_DIR = pathlib.Path(__file__).resolve().parents[3] / "pipelines" / "video" / "data"
CLIP = REAL_CLIP_DIR / "test_clip_10s.mp4"
#: Carries B-frames, a ``ctts``, and an edit list that FFmpeg applies to dts unless told not to.
BFRAME_CLIP = REAL_CLIP_DIR / "test_clip_10s_bframes.mp4"
REAL_CLIPS = (CLIP, BFRAME_CLIP, REAL_CLIP_DIR / "test_video_30s.mp4")


@functools.cache
def fragmented_clip() -> bytes:
    """Remux :data:`CLIP` into one ``moof``/``mdat`` per frame, the one layout ``fragment_table.py`` accepts."""
    return _remux(CLIP, "frag_every_frame+empty_moov+default_base_moof")


@functools.cache
def gop_fragmented_clip() -> bytes:
    """Remux :data:`BFRAME_CLIP` into one ``moof`` per keyframe interval, whose ``trun`` carries many samples.

    ``fragment_table.py`` refuses its B-frame composition offsets; libav reads them.
    """
    return _remux(BFRAME_CLIP, "frag_keyframe+empty_moov+default_base_moof")


@functools.cache
def moov_and_fragments_clip() -> bytes:
    """Remux :data:`BFRAME_CLIP` with its first second in ``moov`` and each later second in a fragment.

    ``fragment_table.py`` refuses initial ``moov`` samples beside fragments; libav reads both.
    """
    return _remux(BFRAME_CLIP, "default_base_moof", frag_duration="1000000")


@functools.cache
def sidx_moov_and_fragments_clip() -> bytes:
    """Remux :data:`BFRAME_CLIP` like :func:`moov_and_fragments_clip`, with a global ``sidx`` indexing the fragments."""
    # The muxer reopens its output to write the global sidx, so it needs a file rather than a buffer.
    with tempfile.TemporaryDirectory() as directory:
        return _remux(
            BFRAME_CLIP,
            "global_sidx+default_base_moof",
            output_path=pathlib.Path(directory) / "clip.mp4",
            frag_duration="1000000",
        )


@functools.cache
def empty_edit_clip() -> bytes:
    """Encode four MPEG-4 Part 2 frames from tick 100 at 1/25 s; the muxer writes an empty edit ahead of the media."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for offset in (0, 1, 3, 6):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), offset * 30, dtype=np.uint8), format="rgb24")
            frame.pts = 100 + offset
            frame.time_base = Fraction(1, 25)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return buffer.getvalue()


def lower_fragment_composition_offsets(data: bytes, by: int) -> bytes:
    """Return fragmented *data* with each ``trun``'s composition offsets lowered by *by*, as signed version 1.

    Every ``moof`` must hold one ``traf`` with one ``trun`` storing composition offsets.
    """
    patched = bytearray(data)
    for moof_start, moof_bytes in moof_rows(data):
        trun_start = moof_start + find_box(moof_bytes, ("moof", "traf", "trun"), 0, len(moof_bytes))[0]
        flags = int.from_bytes(patched[trun_start + 1 : trun_start + 4], "big")
        sample_count = struct.unpack_from(">I", patched, trun_start + 4)[0]
        field_count = sum(bool(flags & field) for field in (0x100, 0x200, 0x400, 0x800))
        entry = trun_start + 8 + 4 * sum(bool(flags & field) for field in (0x1, 0x4)) + 4 * (field_count - 1)
        for _ in range(sample_count):
            struct.pack_into(">i", patched, entry, struct.unpack_from(">i", patched, entry)[0] - by)
            entry += 4 * field_count
        patched[trun_start] = 1
    return bytes(patched)


@functools.cache
def mjpeg_then_h264_clip() -> bytes:
    """Mux an MJPEG track ahead of :data:`CLIP`'s H.264 track, so libav lists the MJPEG stream first.

    The box walker selects the H.264 track, the only one it can index.
    """
    buffer = io.BytesIO()
    with av.open(str(CLIP)) as source, av.open(buffer, mode="w", format="mp4") as sink:
        h264_source = source.streams.video[0]
        mjpeg = sink.add_stream("mjpeg", rate=30)
        mjpeg.width, mjpeg.height, mjpeg.pix_fmt = 64, 48, "yuvj420p"
        h264 = sink.add_stream_from_template(h264_source)
        black = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), dtype=np.uint8), format="rgb24")
        for index in range(30):
            frame = black.reformat(format="yuvj420p")
            frame.pts = index
            sink.mux(mjpeg.encode(frame))
        sink.mux(mjpeg.encode(None))
        for packet in source.demux(h264_source):
            if packet.dts is None:
                continue
            packet.stream = h264
            sink.mux(packet)
    return buffer.getvalue()


@functools.cache
def audio_then_two_video_tracks_clip() -> bytes:
    """Mux audio before MJPEG and a preferred H.264 track, separating track IDs from stream positions."""
    buffer = io.BytesIO()
    with av.open(io.BytesIO(mjpeg_then_h264_clip())) as source, av.open(buffer, mode="w", format="mp4") as sink:
        audio = sink.add_stream("aac", rate=48000)
        audio.layout = "mono"
        targets = {}
        for stream in source.streams.video:
            target = sink.add_stream_from_template(stream)
            target.disposition = int(stream.codec_context.name == "h264")
            targets[stream.index] = target
        silence = av.AudioFrame.from_ndarray(np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono")
        silence.sample_rate = 48000
        silence.pts = 0
        sink.mux(audio.encode(silence))
        sink.mux(audio.encode(None))
        for packet in source.demux():
            if packet.dts is not None:
                packet.stream = targets[packet.stream.index]
                sink.mux(packet)
    return buffer.getvalue()


@functools.cache
def mpeg4_part2_clip(
    movflags: str = "",
    *,
    frame_count: int = 24,
    gop_size: int = 8,
    rate: Fraction = Fraction(24),
    max_b_frames: int = 0,
    track_timescale: int | None = None,
) -> bytes:
    """Encode *frame_count* black 64x48 frames as MPEG-4 Part 2 (``mp4v``), muxed with *movflags*.

    A keyframe starts every *gop_size* frames, with up to *max_b_frames* reordered between
    references. *track_timescale* overrides the muxer's choice of ``mdhd`` timescale. libav
    learns an ``mp4v`` frame size only from frame data.
    """
    options = {"movflags": movflags} if movflags else {}
    if track_timescale is not None:
        options["video_track_timescale"] = str(track_timescale)
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4", options=options) as sink:
        stream = sink.add_stream("mpeg4", rate=rate)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.gop_size = gop_size
        stream.codec_context.max_b_frames = max_b_frames
        black = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), dtype=np.uint8), format="rgb24")
        for index in range(frame_count):
            frame = black.reformat(format="yuv420p")
            frame.pts = index
            sink.mux(stream.encode(frame))
        sink.mux(stream.encode(None))
    return buffer.getvalue()


@functools.cache
def edited_moov_and_fragments_clip() -> bytes:
    """Remux :data:`BFRAME_CLIP` like :func:`moov_and_fragments_clip`, with the muxer's edit list forced on."""
    return _remux(BFRAME_CLIP, "default_base_moof", frag_duration="1000000", use_editlist="1")


#: :data:`CLIP`'s track timescale and frame duration in it (24 fps).
CLIP_TIMESCALE = 12288
CLIP_FRAME_TICKS = 512
#: Movie (``mvhd``) timescale of the lead-in remuxes, so an edit's ``segment_duration`` is milliseconds.
#: FFmpeg 9 otherwise writes the track timescale there; earlier releases wrote 1000.
MOVIE_TIMESCALE = 1000


@functools.cache
def lead_in_clip(movflags: str = "", *, frame_count: int = 43, lead_in_frames: int = 12) -> bytes:
    """Remux :data:`CLIP`'s first *frame_count* frames, timed to start *lead_in_frames* before zero.

    :data:`CLIP` has one keyframe, so the lead-in frames are decode prerequisites. Unfragmented, the
    muxer writes an edit list skipping them, as a stream-copy trim between keyframes does; fragmented,
    it writes none. The track keeps :data:`CLIP_TIMESCALE` and the movie :data:`MOVIE_TIMESCALE`.
    """
    return _remux(
        CLIP,
        movflags,
        frame_count=frame_count,
        lead_in_ticks=lead_in_frames * CLIP_FRAME_TICKS,
        video_track_timescale=str(CLIP_TIMESCALE),
        movie_timescale=str(MOVIE_TIMESCALE),
    )


@functools.cache
def mvex_without_fragments_clip() -> bytes:
    """Remux like :func:`lead_in_clip`, fragmenting at keyframes, with the muxer's edit list forced on.

    The one keyframe leaves every sample in ``moov`` beside an ``mvex``, with no ``moof``. The edit skips
    the lead-in; its ``segment_duration`` is the muxer's placeholder.
    """
    return _remux(
        CLIP,
        "frag_keyframe+default_base_moof",
        frame_count=43,
        lead_in_ticks=12 * CLIP_FRAME_TICKS,
        video_track_timescale=str(CLIP_TIMESCALE),
        movie_timescale=str(MOVIE_TIMESCALE),
        use_editlist="1",
    )


def with_edit(data: bytes, *, segment_duration: int, media_time: int | None = None) -> bytes:
    """Return single-track *data* whose edit list is one normal-rate entry.

    A version-0 single-entry ``elst`` is replaced in place, keeping its ``media_time`` unless one is
    given. Otherwise an ``edts`` is inserted after ``tkhd``; that shifts every later byte, so the
    ``moov`` must list no samples and fragments must use ``default_base_moof``.
    """
    elst = data.find(b"elst")
    if elst >= 0:
        assert data[elst + 4] == 0
        assert struct.unpack_from(">I", data, elst + 8)[0] == 1
        kept_media_time = struct.unpack_from(">i", data, elst + 16)[0] if media_time is None else media_time
        return data[: elst + 12] + struct.pack(">Iihh", segment_duration, kept_media_time, 1, 0) + data[elst + 24 :]
    assert media_time is not None
    edts = struct.pack(">I4sI4s4xIIihh", 36, b"edts", 28, b"elst", 1, segment_duration, media_time, 1, 0)
    moov_start = data.index(b"moov") - 4
    _, moov_size, header_len = read_box_header(data, moov_start, len(data))
    trak_start, trak_end = find_box(data, ("trak",), moov_start + header_len, moov_start + moov_size)
    _, tkhd_end = find_box(data, ("tkhd",), trak_start, trak_end)
    patched = bytearray(data[:tkhd_end] + edts + data[tkhd_end:])
    for box_start in (moov_start, trak_start - 8):
        struct.pack_into(">I", patched, box_start, struct.unpack_from(">I", data, box_start)[0] + len(edts))
    return bytes(patched)


def without_stsz(data: bytes) -> bytes:
    """Return single-track *data* with its ``stsz`` removed, leaving ``moov`` no sample-size table.

    Removing the box shifts every later byte, so the ``moov`` must list no samples and fragments must use
    ``default_base_moof``.
    """
    moov_start = data.index(b"moov") - 4
    _, moov_size, header_len = read_box_header(data, moov_start, len(data))
    box_starts = [moov_start]
    start, end = moov_start + header_len, moov_start + moov_size
    for name in ("trak", "mdia", "minf", "stbl"):
        start, end = find_box(data, (name,), start, end)
        box_starts.append(start - 8)
    stsz_start, stsz_end = find_box(data, ("stsz",), start, end)
    stsz_size = stsz_end - stsz_start + 8
    patched = bytearray(data[: stsz_start - 8] + data[stsz_end:])
    for box_start in box_starts:
        struct.pack_into(">I", patched, box_start, struct.unpack_from(">I", data, box_start)[0] - stsz_size)
    return bytes(patched)


def _remux(
    clip: pathlib.Path,
    movflags: str,
    *,
    frame_count: int | None = None,
    lead_in_ticks: int = 0,
    output_path: pathlib.Path | None = None,
    **muxer_options: str,
) -> bytes:
    buffer = io.BytesIO()
    # libav rejects an empty movflags value.
    options = {"movflags": movflags, **muxer_options} if movflags else muxer_options
    target = buffer if output_path is None else str(output_path)
    with av.open(str(clip)) as source, av.open(target, mode="w", format="mp4", options=options) as sink:
        stream = source.streams.video[0]
        output = sink.add_stream_from_template(stream)
        packets = (packet for packet in source.demux(stream) if packet.dts is not None)
        for packet in itertools.islice(packets, frame_count):
            if lead_in_ticks:
                packet.dts -= lead_in_ticks
                packet.pts -= lead_in_ticks
            packet.stream = output
            sink.mux(packet)
    return buffer.getvalue() if output_path is None else output_path.read_bytes()


def source_probe(
    data: bytes,
    *,
    index_method: VideoIndexCreationMethod = VideoIndexCreationMethod.FULL_DEMUX,
    stream_idx: int = 0,
) -> VideoProbe:
    """Return libav's reading of the whole of *data*, with stored timestamps, as an oracle for box-only indexing."""
    with av.open(io.BytesIO(data), options={"ignore_editlist": "1"}) as container:
        return probe_open_video_stream(container, stream_idx, index_method, require_complete_header=False)


def moov_box(data: bytes) -> bytes:
    """Return *data*'s whole ``moov`` box, header included."""
    return box_locate.get_moov_auto(
        len(data), lambda offset, length: data[offset : offset + length], source_name="fixture"
    )


def moof_rows(data: bytes) -> list[tuple[int, bytes]]:
    """Return *data*'s ``(moof_start, moof_bytes)`` pairs, in file order; empty if nonfragmented."""
    return list(walk_moofs(len(data), io.BytesIO(data), chunk_bytes=1 << 20))


def walker_track(data: bytes) -> VideoTrack:
    """Parse *data* with the box walker, as fragmented exactly when it carries a ``moof``."""
    rows = moof_rows(data)
    return (
        parse_fragment_table(moov_box(data), rows, file_size=len(data))
        if rows
        else parse_video_track(moov_box(data), file_size=len(data))
    )
