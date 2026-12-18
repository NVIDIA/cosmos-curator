# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the packet path with independent FFmpeg CLI indexing and decoding."""

import io
import json
import subprocess
import sys
import tempfile
from contextlib import closing
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from shutil import which
from typing import BinaryIO

import av
import numpy as np
import pytest

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.errors import UnindexableVideoError
from cosmos_curator.sensors.containers.mp4.ffmpeg import FfmpegMp4Decoder, FfprobeVideoIndex
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.sampling.camera import read_camera_windows
from cosmos_curator.sensors.sampling.grid import SamplingGrid
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as real_mp4

_AXIS = TimeAxis("pts_ns", "mp4_media")
pytestmark = pytest.mark.usefixtures("ffmpeg_binaries")


@pytest.fixture
def ffmpeg_binaries() -> tuple[str, str]:
    """Locate the FFmpeg executables provided by the dev environment."""
    ffmpeg, ffprobe = which("ffmpeg"), which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        pytest.skip("ffmpeg and ffprobe executables are required")
    return ffmpeg, ffprobe


@pytest.fixture(params=["h264", "reordered", "reordered-fragmented"])
def video(request: pytest.FixtureRequest, tmp_path: Path, ffmpeg_binaries: tuple[str, str]) -> bytes:
    """Provide H.264 and variable-rate MP4s with actual PTS reordering."""
    if request.param == "h264":
        return real_mp4.BFRAME_CLIP.read_bytes()
    ffmpeg, _ = ffmpeg_binaries
    output = tmp_path / "reordered.mp4"
    movflags = ["-movflags", "+frag_keyframe+empty_moov+default_base_moof"] if "fragmented" in request.param else []
    subprocess.run(  # noqa: S603 -- generate test media using the local FFmpeg executable.
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=24",
            "-vf",
            "setpts=PTS+floor(N/5)",
            "-frames:v",
            "48",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "mpeg4",
            "-bf",
            "2",
            "-g",
            "8",
            *movflags,
            str(output),
        ],
        check=True,
        capture_output=True,
    )
    return output.read_bytes()


def _assert_packet_index(index: Mp4Index, probe: FfprobeVideoIndex) -> None:
    metadata, frames = index.video.metadata, index.video.frame_index
    packets, stream = probe.packets, probe.decoder_config
    assert (stream.track_id, stream.codec_name, stream.width, stream.height) == (
        metadata.track_id,
        metadata.codec_name,
        metadata.width,
        metadata.height,
    )
    assert stream.time_base.as_integer_ratio() == (frames.time_base_num, frames.time_base_den)
    pts_ticks = [packet.pts_ticks for packet in packets]
    if stream.codec_name == "mpeg4":
        assert np.any(np.diff(pts_ticks) < 0)
        assert len(np.unique(np.diff(probe.timestamps_ns(_AXIS)))) > 2
    composition = 0 if frames.composition_offset_ticks is None else frames.composition_offset_ticks
    np.testing.assert_array_equal(frames.dts_ticks + composition, pts_ticks)
    np.testing.assert_array_equal(frames.dts_ticks, [packet.dts_ticks for packet in packets])
    np.testing.assert_array_equal(frames.offset, [packet.offset for packet in packets])
    np.testing.assert_array_equal(frames.size, [packet.size for packet in packets])
    np.testing.assert_array_equal(frames.is_keyframe, [packet.is_keyframe for packet in packets])
    np.testing.assert_array_equal(index.observation_ids, probe.observation_ids)
    np.testing.assert_array_equal(index.timestamps_ns(_AXIS), probe.timestamps_ns(_AXIS))


def test_independent_packet_index_and_pixels(video: bytes) -> None:
    """Compare raw MP4 timing and exact RGB for full and sparse reads."""
    with (
        Mp4Container(io.BytesIO(video), time_axes=[_AXIS]) as mp4,
        FfmpegMp4Decoder(io.BytesIO(video), time_axes=[_AXIS]) as ffmpeg,
    ):
        index, probe = mp4.index, ffmpeg.index
        _assert_packet_index(index, probe)
        packets, stream = probe.packets, probe.decoder_config
        producer = mp4.packets(track_id=stream.track_id)
        scanned = list(producer.scan())
        pts_ns_by_id = dict(zip(probe.observation_ids, probe.timestamps_ns(_AXIS), strict=True))
        for packet_id, (packet, reference) in enumerate(zip(scanned, packets, strict=True)):
            assert packet.sequence == packet.identity == packet_id
            assert (packet.metadata.stream_id, packet.metadata.encoding) == (stream.track_id, stream.codec_name)
            assert packet.data == video[reference.offset : reference.offset + reference.size]
            assert packet.timestamps_ns == {"pts_ns": pts_ns_by_id[packet_id]}
            timing = packet.video_timing
            assert timing is not None
            assert timing.time_base == stream.time_base
            assert timing.dts_ticks == reference.dts_ticks
            assert timing.pts_ticks == reference.pts_ticks
            assert timing.is_keyframe == reference.is_keyframe

        sparse = np.array([16, 16, 32], dtype=np.int64)
        preceding_id = 0
        if stream.codec_name == "mpeg4":
            preceding_id, start_id = probe.observation_ids[sparse[0] - 1 : sparse[0] + 1]
            assert preceding_id < start_id
            assert packets[preceding_id].is_keyframe
            assert not packets[start_id].is_keyframe

        cpu = CpuVideoDecoder()
        for positions, first_id in ((np.arange(len(packets), dtype=np.int64), 0), (sparse, preceding_id)):
            stop_id = int(probe.observation_ids[positions].max()) + 1
            selected = list(producer.read(positions))
            assert selected == scanned[first_id:stop_id]
            source_ns = probe.timestamps_ns(_AXIS)[positions]
            references_ns = source_ns + np.arange(len(positions), dtype=np.int64)
            expected = ffmpeg.decode_positions(positions, time_axis=_AXIS, reference_timestamps_ns=references_ns.copy())
            actual = cpu.decode_indexed(
                iter(selected),
                index=index,
                positions=positions,
                time_axis=_AXIS,
                reference_timestamps_ns=references_ns.copy(),
            )
            for batch in (actual, expected):
                assert batch.clock == _AXIS.clock
                np.testing.assert_array_equal(batch.align_timestamps_ns, references_ns)
                np.testing.assert_array_equal(batch.sensor_timestamps_ns, source_ns)
            with closing(expected.frames()) as expected_frames, closing(actual.frames()) as actual_frames:
                for left, right, reference_ns, timestamp_ns in zip(
                    actual_frames, expected_frames, references_ns, source_ns, strict=True
                ):
                    assert left[:2] == right[:2] == (reference_ns, timestamp_ns)
                    np.testing.assert_array_equal(left[2], right[2])


def test_decode_preserves_closely_spaced_pts() -> None:
    """The RGB muxer would round 33 ms and 34 ms to the same tick at 1/60 s."""
    edges_ms = (0, 33, 34, 66, 100, 133)
    video = io.BytesIO()
    with (
        av.open(str(real_mp4.CLIP)) as source,
        av.open(video, "w", format="mp4", options={"video_track_timescale": "1000"}) as sink,
    ):
        stream = source.streams.video[0]
        target = sink.add_stream_from_template(stream)
        for (start, end), packet in zip(pairwise(edges_ms), source.demux(stream), strict=False):
            packet.stream = target
            packet.time_base = Fraction(1, 1000)
            packet.pts = packet.dts = start
            packet.duration = end - start
            sink.mux(packet)

    with FfmpegMp4Decoder(video, time_axes=[_AXIS]) as decoder:
        positions = np.arange(len(edges_ms) - 1, dtype=np.int64)
        batch = decoder.decode_positions(positions, time_axis=_AXIS)
        assert [pts_ns for _, pts_ns, _ in batch.frames()] == [ms * 1_000_000 for ms in edges_ms[:-1]]


def test_edited_pts_with_separate_probe(ffmpeg_binaries: tuple[str, str]) -> None:
    """Check the supported MP4 edit shift against ffprobe's playback timestamps."""
    _, ffprobe = ffmpeg_binaries
    edited = subprocess.run(  # noqa: S603 -- read a checked-in test clip with the local executable.
        [
            ffprobe,
            "-v",
            "error",
            "-ignore_editlist",
            "0",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts,pos",
            "-of",
            "json",
            str(real_mp4.BFRAME_CLIP),
        ],
        check=True,
        capture_output=True,
    )
    edited_by_offset = {int(row["pos"]): int(row["pts"]) for row in json.loads(edited.stdout)["packets"]}
    with (
        real_mp4.BFRAME_CLIP.open("rb") as original,
        real_mp4.BFRAME_CLIP.open("rb") as reference,
        Mp4Container(original, time_axes=[_AXIS]) as mp4,
        FfmpegMp4Decoder(reference, time_axes=[_AXIS]) as decoder,
    ):
        nanos_per_tick = decoder.index.decoder_config.time_base * 1_000_000_000
        edited_ns = [
            (edited_by_offset[decoder.index.packets[int(index)].offset] * nanos_per_tick) // 1
            for index in decoder.index.observation_ids
        ]
        assert np.all(decoder.index.timestamps_ns(_AXIS) > edited_ns)
        frames = mp4.index.video.frame_index
        np.testing.assert_array_equal(frames.edited_pts_ns[mp4.index.observation_ids], edited_ns)


@pytest.mark.parametrize("track_id", [2, 3])
def test_maps_native_track_to_ffmpeg_stream(track_id: int) -> None:
    """Verify both executables honor the chosen track when audio precedes two video tracks."""
    source = io.BytesIO(real_mp4.audio_then_two_video_tracks_clip())
    with FfmpegMp4Decoder(source, time_axes=[_AXIS], track_id=track_id) as decoder:
        stream = decoder.index.decoder_config
        assert (stream.track_id, stream.stream_index) == (track_id, track_id - 1)
        assert stream.codec_name == ("mjpeg" if track_id == 2 else "h264")
        batch = decoder.decode_positions(np.array([0], dtype=np.int64), time_axis=_AXIS)
        ((_, _, pixels),) = batch.frames()
        assert pixels.shape == (stream.height, stream.width, 3)


def test_sensor_requires_packets_only_for_packet_decoders() -> None:
    """A bound decoder already has its source, while CPU decoding requires a producer."""
    with pytest.raises(TypeError, match="packets are required"):
        Sensor[None, CameraData](decoder=CpuVideoDecoder(), time_axis=_AXIS)  # type: ignore[call-overload]
    with (
        real_mp4.CLIP.open("rb") as source,
        FfmpegMp4Decoder(source, time_axes=[_AXIS]) as decoder,
        Mp4Container(source, time_axes=[_AXIS]) as mp4,
    ):
        packets = mp4.packets(track_id=decoder.index.decoder_config.track_id)
        with pytest.raises(TypeError, match="provides its own source"):
            Sensor[None, CameraData](  # type: ignore[call-overload]
                decoder=decoder, packets=packets, time_axis=_AXIS
            )


def test_sensor_reads_full_or_sparse_reference_batches(video: bytes) -> None:
    """Decode half-open intervals and sequential batches via a bound decoder."""
    with FfmpegMp4Decoder(io.BytesIO(video), time_axes=[_AXIS]) as decoder:
        camera = Sensor[None, CameraData](decoder=decoder, time_axis=_AXIS)
        times = decoder.index.timestamps_ns(_AXIS)
        assert camera.index is decoder.index
        for start, stop in ((0, len(times)), (15, 33)):
            (batch,) = camera.read(int(times[start]), int(times[stop - 1]) + 1)
            expected = decoder.decode_positions(np.arange(start, stop, dtype=np.int64), time_axis=_AXIS)
            assert batch.clock == _AXIS.clock
            np.testing.assert_array_equal(batch.sensor_timestamps_ns, times[start:stop])
            with closing(batch.frames()) as actual, closing(expected.frames()) as reference:
                for left, right in zip(actual, reference, strict=True):
                    assert left[:2] == right[:2]
                    np.testing.assert_array_equal(left[2], right[2])
        with closing(camera.iter_batches(16)) as batches:
            first, second = next(batches), next(batches)
            np.testing.assert_array_equal(first.sensor_timestamps_ns, times[:16])
            np.testing.assert_array_equal(second.sensor_timestamps_ns, times[16:32])
            with closing(second.frames()) as frames:
                assert next(frames)[1] == times[16]


@pytest.mark.parametrize("mapped", [False, True])
def test_sensor_samples_reference_positions(*, mapped: bool) -> None:
    """Check nearest selection independently in the native and explicitly mapped clock."""
    with real_mp4.CLIP.open("rb") as source, FfmpegMp4Decoder(source, time_axes=[_AXIS]) as decoder:
        native = decoder.index.timestamps_ns(_AXIS)
        offset_ns = 1_000_000_000 if mapped else 0
        source_support = native[[10, 40]]
        mapping = (
            ClockMap(_AXIS.clock, "test_reference", source_support, source_support + offset_ns) if mapped else None
        )
        camera = Sensor[None, CameraData](
            decoder=decoder,
            time_axis=_AXIS,
            sampler=NearestTimestampSampler(),
            clock_mapping=mapping,
            coverage="supported_interval",
        )
        references = native[[15, 15, 32]] + offset_ns + np.array([0, 1, -1], dtype=np.int64)
        start, end = int(references[0]), int(references[-1]) + 1
        spec = SamplingSpec(SamplingGrid(start, end, references, stride_ns=end - start, duration_ns=end - start))
        supported_positions = range(10, 41) if mapped else range(len(native))
        positions = np.array(
            [
                min(supported_positions, key=lambda position: abs(int(native[position]) + offset_ns - int(request)))
                for request in references
            ],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(positions, [15, 15, 32])
        expected = decoder.decode_positions(positions, time_axis=_AXIS)
        (actual,) = camera.sample(spec, policy=NearestTimestampPolicy(max_delta_ns=1))
        assert actual.clock == ("test_reference" if mapped else _AXIS.clock)
        np.testing.assert_array_equal(actual.align_timestamps_ns, references)
        np.testing.assert_array_equal(actual.sensor_timestamps_ns, native[positions] + offset_ns)
        assert camera.omitted_observations == (len(native) - len(supported_positions))
        with closing(actual.frames()) as actual_rows, closing(expected.frames()) as reference_rows:
            for request, row, reference in zip(references, actual_rows, reference_rows, strict=True):
                assert row[:2] == (request, reference[1] + offset_ns)
                np.testing.assert_array_equal(row[2], reference[2])


@pytest.fixture
def staging_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate the staged MP4 so tests can inspect it without exposing a decoder path."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def test_rgb_decode_is_lazy_and_reaped_on_close(monkeypatch: pytest.MonkeyPatch, staging_dir: Path) -> None:
    """Close an active decode and remove staged media while retaining the borrowed input."""
    source = io.BytesIO(real_mp4.CLIP.read_bytes())
    source.seek(100)
    processes: list[subprocess.Popen[bytes]] = []
    popen = subprocess.Popen

    def track(command: list[str], *, stdin: int, stdout: int, stderr: BinaryIO) -> subprocess.Popen[bytes]:
        assert stdin == subprocess.DEVNULL
        process = popen(command, stdin=stdin, stdout=stdout, stderr=stderr)
        processes.append(process)
        return process

    with FfmpegMp4Decoder(source, time_axes=[_AXIS]) as decoder:
        (staged,) = staging_dir.rglob("*.mp4")
        monkeypatch.setattr(subprocess, "Popen", track)
        empty = decoder.decode_positions(np.empty(0, dtype=np.int64), time_axis=_AXIS)
        camera = Sensor[None, CameraData](decoder=decoder, time_axis=_AXIS)
        start_ns, end_ns = camera.start_ns, camera.end_ns
        assert list(camera.read(start_ns, start_ns)) == []
        (batch,) = camera.read(start_ns, end_ns + 1)
        assert empty.clock == _AXIS.clock
        assert list(empty.frames()) == []
        assert processes == []
        with closing(batch.frames()) as frames:
            next(frames)
            (process,) = processes
            assert process.poll() is None
        assert process.returncode is not None
    assert not staged.exists()
    assert not source.closed


def test_closed_decoder_rejects_index_access() -> None:
    """Closing the decoder prevents new queries while a previously retrieved index remains usable."""
    with real_mp4.CLIP.open("rb") as source, FfmpegMp4Decoder(source, time_axes=[_AXIS]) as decoder:
        index = decoder.index
        camera = Sensor[None, CameraData](decoder=decoder, time_axis=_AXIS)
        start_ns = camera.start_ns

    assert index.timestamps_ns(_AXIS).min() == start_ns
    with pytest.raises(ValueError, match="decoder is closed"):
        _ = decoder.index
    with pytest.raises(ValueError, match="decoder is closed"):
        _ = camera.start_ns
    with pytest.raises(ValueError, match="decoder is closed"):
        decoder.decode_positions(np.empty(0, dtype=np.int64), time_axis=_AXIS)


@pytest.mark.parametrize(
    ("script", "message"),
    [
        ("import sys; sys.stdout.buffer.write(b'x')", "complete RGB24 frame at position 0"),
        ("import sys; sys.stderr.write('decode failed'); sys.exit(2)", "exit 2.*decode failed"),
    ],
)
def test_reports_decode_errors(
    script: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinguish partial frame data from a nonzero decoder exit."""
    popen = subprocess.Popen

    def fail(_command: list[str], *, stdin: int, stdout: int, stderr: BinaryIO) -> subprocess.Popen[bytes]:
        return popen([sys.executable, "-c", script], stdin=stdin, stdout=stdout, stderr=stderr)

    with real_mp4.CLIP.open("rb") as source, FfmpegMp4Decoder(source, time_axes=[_AXIS]) as decoder:
        monkeypatch.setattr(subprocess, "Popen", fail)
        batch = decoder.decode_positions(np.array([0], dtype=np.int64), time_axis=_AXIS)
        with pytest.raises(ValueError, match=message):
            next(batch.frames())


def test_reports_probe_failure(staging_dir: Path) -> None:
    """A failed probe reports its diagnostic and keeps the source open."""
    source = io.BytesIO(b"invalid MP4")
    with pytest.raises(UnindexableVideoError, match=r"(?s)ffprobe failed.*moov atom not found"):
        FfmpegMp4Decoder(source, time_axes=[_AXIS])
    assert not any(staging_dir.iterdir())
    assert not source.closed


def test_probe_reports_partial_file() -> None:
    """A missing fragment payload can leave ffprobe with a usable prefix and exit status zero."""
    video = real_mp4.fragmented_clip()
    offset, moof = real_mp4.moof_rows(video)[3]
    source = io.BytesIO(video[: offset + len(moof)])
    with pytest.raises(UnindexableVideoError, match=r"(?s)ffprobe failed.*partial file"):
        FfmpegMp4Decoder(source, time_axes=[_AXIS])


def test_decode_reports_partial_file(staging_dir: Path) -> None:
    """FFmpeg can report a missing fragment even after providing every requested frame."""
    video = real_mp4.fragmented_clip()
    offset, moof = real_mp4.moof_rows(video)[3]
    with FfmpegMp4Decoder(io.BytesIO(video[:offset]), time_axes=[_AXIS]) as decoder:
        # Add the incomplete fragment after indexing so only the decoder encounters it.
        (staged,) = staging_dir.rglob("*.mp4")
        staged.write_bytes(video[: offset + len(moof)])
        batch = decoder.decode_positions(np.arange(3, dtype=np.int64), time_axis=_AXIS)
        with pytest.raises(ValueError, match=r"(?s)FFmpeg failed.*partial file"):
            list(batch.frames())

        camera = Sensor[object, CameraData](decoder=decoder, time_axis=_AXIS)
        with closing(read_camera_windows(camera, [(camera.start_ns, camera.end_ns + 1)])) as windows:
            frames = next(windows).frames()
            next(frames)
            next(frames)
            with pytest.raises(ValueError, match=r"(?s)FFmpeg failed.*partial file"):
                next(frames)
