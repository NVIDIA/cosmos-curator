# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference MP4 indexing and RGB decoding with the ffprobe and FFmpeg executables.

FFmpeg defines the reference behavior. Before changing the oracle, ask
whether the change would still be needed if Mp4Container and CpuVideoDecoder
did not exist.

Probe and decode the original media independently of Curator's packet
selection and decoding logic. Preserve presentation timing, surface errors
reported by either executable, and validate the assumptions needed for an
unambiguous index. Preserve cases where FFmpeg accepts media that Curator
rejects. Do not add MP4 validity checks to reconcile the two.

Investigate discrepancies before treating them as defects in the optimized
path. The oracle decodes every frame to establish presentation order.
Requiring the same check in production could force a second pass over
every video. Document intentional differences and their trade-offs.
"""

import json
import subprocess
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory, TemporaryFile
from types import MappingProxyType
from typing import Any, BinaryIO, Self

import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.containers.mp4.errors import UnindexableVideoError
from cosmos_curator.sensors.contracts import TimeAxis, _time_axis_clocks
from cosmos_curator.sensors.data._validation import require_1d
from cosmos_curator.sensors.data.camera import CameraData, CameraFrame


@dataclass(frozen=True)
class FfprobeVideoStream:
    """Selected MP4 track and the stream index used by the FFmpeg CLI."""

    track_id: int
    stream_index: int
    codec_name: str
    width: int
    height: int
    time_base: Fraction


@dataclass(frozen=True)
class FfprobeVideoPacket:
    """Stored packet data range and timing in the MP4 track's time base."""

    offset: int
    size: int
    dts_ticks: int
    pts_ticks: int
    is_keyframe: bool


@dataclass(frozen=True)
class FfprobeVideoIndex:
    """Packets in decode order and packet IDs in ffprobe's decoded presentation order."""

    decoder_config: FfprobeVideoStream
    packets: tuple[FfprobeVideoPacket, ...]
    observation_ids: npt.NDArray[np.int64]
    time_axes: Mapping[str, str]
    _pts_ns: npt.NDArray[np.int64]

    def timestamps_ns(self, time_axis: TimeAxis) -> npt.NDArray[np.int64]:
        """Return MP4 media-clock PTS in decoded presentation order."""
        if self.time_axes.get(time_axis.field) != time_axis.clock:
            msg = f"ffprobe index does not declare time axis {time_axis}"
            raise ValueError(msg)
        return self._pts_ns


def _presentation_ids(
    packets: tuple[FfprobeVideoPacket, ...],
    frames: list[dict[str, Any]],
    stream: FfprobeVideoStream,
) -> npt.NDArray[np.int64]:
    # shortcut: require one frame per packet, extend the identity model for other layouts.
    packet_by_offset = {packet.offset: index for index, packet in enumerate(packets)}
    frame_ids = [packet_by_offset[int(frame["pkt_pos"])] for frame in frames]
    if not packets or len(frame_ids) != len(packets) or len(set(frame_ids)) != len(packets):
        msg = "ffprobe requires one decoded frame for each distinct MP4 packet"
        raise UnindexableVideoError(msg)
    for frame, packet_id in zip(frames, frame_ids, strict=True):
        if (int(frame["width"]), int(frame["height"])) != (stream.width, stream.height):
            msg = "ffprobe found a frame size that differs from the stream dimensions"
            raise UnindexableVideoError(msg)
        if int(frame["pts"]) != packets[packet_id].pts_ticks:
            msg = "ffprobe frame PTS differs from its MP4 packet PTS"
            raise UnindexableVideoError(msg)
    return np.array(frame_ids, dtype=np.int64)


def _index_from_probe(payload: dict[str, Any], time_axes: Mapping[str, str], media_size: int) -> FfprobeVideoIndex:
    (track,) = payload["streams"]
    stream = FfprobeVideoStream(
        track_id=int(track["id"], 0),
        stream_index=int(track["index"]),
        codec_name=str(track["codec_name"]),
        width=int(track["width"]),
        height=int(track["height"]),
        time_base=Fraction(track["time_base"]),
    )
    if stream.width <= 0 or stream.height <= 0 or stream.time_base <= 0:
        msg = "ffprobe returned invalid MP4 stream dimensions or time base"
        raise UnindexableVideoError(msg)
    records = payload["packets_and_frames"]
    packets = tuple(
        FfprobeVideoPacket(int(row["pos"]), int(row["size"]), int(row["dts"]), int(row["pts"]), "K" in row["flags"])
        for row in records
        if row["type"] == "packet"
    )
    if any(packet.offset < 0 or packet.size <= 0 or packet.offset + packet.size > media_size for packet in packets):
        msg = "ffprobe packet byte range exceeds the staged MP4"
        raise UnindexableVideoError(msg)
    ids = _presentation_ids(packets, [row for row in records if row["type"] == "frame"], stream)
    ns_per_tick = stream.time_base * 1_000_000_000
    pts_ns = np.array([(packets[int(index)].pts_ticks * ns_per_tick) // 1 for index in ids], dtype=np.int64)
    ids.flags.writeable = pts_ns.flags.writeable = False
    return FfprobeVideoIndex(stream, packets, ids, MappingProxyType(time_axes), pts_ns)


def _ffmpeg_error(status: int, stderr: bytes) -> str | None:
    """Recognize errors tagged by -v level+error even on exit zero, ignoring untagged library startup messages."""
    if status or any(tag in stderr for tag in (b"[error]", b"[fatal]", b"[panic]")):
        return f"(exit {status}): {stderr.decode(errors='replace').strip()}"
    return None


def _probe(path: Path, track_id: int | None, time_axes: Mapping[str, str], media_size: int) -> FfprobeVideoIndex:
    result = subprocess.run(  # noqa: S603 -- invoke ffprobe on a private local MP4.
        [  # noqa: S607 -- find the ffprobe executable on PATH.
            "ffprobe",
            "-v",
            "level+error",
            "-f",
            "mov",
            "-ignore_editlist",
            "1",
            "-select_streams",
            "v:0" if track_id is None else f"v:i:{track_id}",
            "-show_entries",
            "stream=index,id,codec_name,width,height,time_base:"
            "packet=pts,dts,pos,size,flags:frame=pts,pkt_pos,width,height",
            "-of",
            "json",
            str(path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
    )
    if error := _ffmpeg_error(result.returncode, result.stderr):
        msg = f"ffprobe failed for MP4 {error}"
        raise UnindexableVideoError(msg)
    try:
        return _index_from_probe(json.loads(result.stdout), time_axes, media_size)
    except UnindexableVideoError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        msg = f"ffprobe did not return a complete MP4 packet and frame index: {exc}"
        raise UnindexableVideoError(msg) from exc


class FfmpegMp4Decoder:
    """Index a borrowed, seekable MP4 with ffprobe and decode selected frames with FFmpeg.

    Construction stages the MP4 and decodes every frame of the selected track
    with ffprobe to establish presentation order. FFmpeg produces RGB frames
    on demand. The caller owns the source and the decoder owns the staged MP4.
    """

    def __init__(self, source: BinaryIO, *, time_axes: Sequence[TimeAxis], track_id: int | None = None) -> None:
        """Index the first video stream or the video stream with the given native track ID."""
        if not source.readable() or not source.seekable():
            msg = "MP4 source must be readable and seekable"
            raise ValueError(msg)
        axes = _time_axis_clocks(time_axes)
        if axes.keys() != {"pts_ns"}:
            msg = "ffprobe requires a declared pts_ns axis on the MP4 media clock"
            raise ValueError(msg)
        self._directory = TemporaryDirectory(prefix="ffmpeg-mp4-")
        self._path: Path | None = Path(self._directory.name) / "input.mp4"
        try:
            source.seek(0)
            with self._path.open("wb") as staged:
                copyfileobj(source, staged)
                media_size = staged.tell()
            self._index = _probe(self._path, track_id, axes, media_size)
        except BaseException:
            self.close()
            raise

    @property
    def index(self) -> FfprobeVideoIndex:
        """Return the packet and frame index of the selected video track."""
        self._require_open()
        return self._index

    def decode_positions(
        self,
        positions: npt.NDArray[np.int64],
        *,
        time_axis: TimeAxis,
        reference_timestamps_ns: npt.NDArray[np.int64] | None = None,
    ) -> CameraData:
        """Expose timestamps immediately and start FFmpeg when the batch's frames are consumed.

        Source PTS and reference timestamps use the selected MP4 media clock.
        Consume or close the frame iterator while the decoder is open.
        """
        require_1d("positions", positions, np.int64)
        if np.any(positions < 0) or np.any(positions >= len(self.index.observation_ids)):
            msg = "requested frame position is outside the index"
            raise ValueError(msg)
        if np.any(positions[1:] < positions[:-1]):
            msg = "camera frame positions must follow presentation order"
            raise ValueError(msg)
        source_ns = self.index.timestamps_ns(time_axis)[positions]
        references = source_ns if reference_timestamps_ns is None else reference_timestamps_ns
        require_1d("reference_timestamps_ns", references, np.int64)
        if len(references) != len(positions):
            msg = "reference timestamps must match requested frame positions"
            raise ValueError(msg)
        return CameraData(
            clock=time_axis.clock,
            align_timestamps_ns=references,
            sensor_timestamps_ns=source_ns,
            walk=self._frames(positions.copy(), references, source_ns),
        )

    def _frames(
        self,
        positions: npt.NDArray[np.int64],
        references: npt.NDArray[np.int64],
        source_ns: npt.NDArray[np.int64],
    ) -> Generator[CameraFrame]:
        if not len(positions):
            return
        stream = self.index.decoder_config
        frame_bytes = stream.height * stream.width * 3
        frame_count = int(positions[-1]) + 1
        command = [
            "ffmpeg",
            "-v",
            "level+error",
            "-nostdin",
            "-xerror",
            "-copyts",
            "-noautorotate",
            "-ignore_editlist",
            "1",
            "-threads:v",
            "1",
            "-f",
            "mov",
            "-i",
            str(self._require_open()),
            "-map",
            f"0:{stream.stream_index}",
            "-fps_mode",
            "passthrough",
            # A frame-rate time base can round distinct MP4 presentation times to the same output tick.
            "-enc_time_base:v",
            "demux",
            "-c:v",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-threads:v",
            "1",
        ]
        # shortcut: decode from the beginning, add seeking if reference reads need lower latency.
        if frame_count < len(self.index.observation_ids):
            command.extend(("-frames:v", str(frame_count)))
        command.extend(("-f", "rawvideo", "pipe:1"))
        with (
            TemporaryFile() as errors,
            subprocess.Popen(  # noqa: S603 -- decode one private local MP4.
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors
            ) as process,
        ):
            assert process.stdout is not None
            target = 0
            try:
                for position in range(frame_count):
                    data = process.stdout.read(frame_bytes)
                    if len(data) != frame_bytes:
                        _check_exit(process, errors)
                        msg = f"FFmpeg ended before returning a complete RGB24 frame at position {position}"
                        raise ValueError(msg)
                    if position != positions[target]:
                        continue
                    # Camera windows can close the iterator immediately after the last requested frame.
                    if position == frame_count - 1:
                        if process.stdout.read(1):
                            msg = "FFmpeg returned more RGB24 data than expected from the frame index"
                            raise ValueError(msg)
                        _check_exit(process, errors)
                    pixels = np.frombuffer(data, dtype=np.uint8).reshape(stream.height, stream.width, 3)
                    while target < len(positions) and position == positions[target]:
                        yield int(references[target]), int(source_ns[target]), pixels
                        target += 1
            finally:
                if process.poll() is None:
                    process.kill()

    def _require_open(self) -> Path:
        if self._path is None:
            msg = "FFmpeg MP4 decoder is closed"
            raise ValueError(msg)
        return self._path

    def close(self) -> None:
        """Release the staged MP4, retaining caller ownership of the source."""
        self._path = None
        self._directory.cleanup()

    def __enter__(self) -> Self:
        """Enter while the staged MP4 is available."""
        self._require_open()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Release the staged MP4."""
        self.close()


def _check_exit(process: subprocess.Popen[bytes], errors: BinaryIO) -> None:
    status = process.wait()
    errors.seek(0)
    if error := _ffmpeg_error(status, errors.read()):
        msg = f"FFmpeg failed to decode MP4 {error}"
        raise ValueError(msg)
