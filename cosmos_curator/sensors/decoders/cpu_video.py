# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lazy CPU decoding of indexed video packets."""

from collections.abc import Generator, Iterator
from contextlib import ExitStack
from typing import cast

import attrs
import av
import numpy as np
import numpy.typing as npt
from av.video.codeccontext import VideoCodecContext

from cosmos_curator.sensors.contracts import Packet, StreamIndex, TimeAxis, VideoCodecSetup
from cosmos_curator.sensors.data._validation import require_1d
from cosmos_curator.sensors.data.camera import CameraData, CameraFrame

_VALID_THREAD_TYPES = {"NONE", "FRAME", "SLICE", "AUTO"}


_CPU_OUTPUT_FORMATS: dict[str, tuple[np.dtype[np.uint8], int]] = {
    "rgb24": (np.dtype(np.uint8), 3),
}


@attrs.define(frozen=True)
class VideoDecodeConfig:
    """Base class for video decoder backend configuration."""


@attrs.define(frozen=True)
class CpuVideoDecodeConfig(VideoDecodeConfig):
    """Configuration for the CPU video decoder backend."""

    thread_type: str = "AUTO"
    thread_count: int = 4
    dest_format: str = "rgb24"
    export_mvs: bool = False

    def __attrs_post_init__(self) -> None:
        """Validate CPU decoder threading parameters."""
        if self.thread_type not in _VALID_THREAD_TYPES:
            msg = f"thread_type must be one of {sorted(_VALID_THREAD_TYPES)}, got {self.thread_type!r}"
            raise ValueError(msg)
        if self.thread_count < 0:
            msg = f"thread_count must be non-negative, got {self.thread_count}"
            raise ValueError(msg)
        if self.dest_format not in _CPU_OUTPUT_FORMATS:
            msg = f"unsupported dest_format {self.dest_format!r}"
            raise ValueError(msg)

    @property
    def dest_dtype(self) -> np.dtype[np.uint8]:
        """Return the NumPy dtype for ``dest_format``."""
        return _CPU_OUTPUT_FORMATS[self.dest_format][0]

    @property
    def channels(self) -> int:
        """Return the number of output channels for ``dest_format``."""
        return _CPU_OUTPUT_FORMATS[self.dest_format][1]


DEFAULT_VIDEO_DECODE_CONFIG = CpuVideoDecodeConfig()


class _FrameIdentity(int):
    """A packet-specific opaque identity that avoids CPython's shared small integers."""


class MissingVideoFrameError(ValueError):
    """Video decoding ended before producing a requested indexed frame."""


class CpuVideoDecoder:
    """Decode selected indexed frames lazily, retaining codec buffers and one RGB frame."""

    def __init__(self, config: CpuVideoDecodeConfig = DEFAULT_VIDEO_DECODE_CONFIG) -> None:
        """Configure threading and output pixels; codec setup comes from the stream index."""
        self._config = config

    def decode_indexed(
        self,
        packets: Iterator[Packet],
        *,
        index: StreamIndex,
        positions: npt.NDArray[np.int64],
        time_axis: TimeAxis,
        reference_timestamps_ns: npt.NDArray[np.int64] | None = None,
    ) -> CameraData:
        """Publish timestamp metadata immediately and defer packet reads until frames are consumed."""
        require_1d("positions", positions, np.int64)
        if np.any(positions < 0) or np.any(positions >= len(index.observation_ids)):
            msg = "requested frame position is outside the index"
            raise ValueError(msg)
        if np.any(positions[1:] < positions[:-1]):
            msg = "camera frame positions must follow presentation order"
            raise ValueError(msg)
        configuration = index.decoder_config
        if not isinstance(configuration, VideoCodecSetup):
            msg = "video decoding requires VideoCodecSetup in the stream index"
            raise TypeError(msg)
        source_ns = index.timestamps_ns(time_axis)[positions]
        references = source_ns if reference_timestamps_ns is None else reference_timestamps_ns
        require_1d("reference_timestamps_ns", references, np.int64)
        if len(references) != len(positions):
            msg = "reference timestamps must match requested frame positions"
            raise ValueError(msg)
        return CameraData(
            clock=time_axis.clock,
            align_timestamps_ns=references,
            sensor_timestamps_ns=source_ns,
            walk=self._frames(packets, configuration, index.observation_ids[positions], references, source_ns),
        )

    def _frames(
        self,
        packets: Iterator[Packet],
        configuration: VideoCodecSetup,
        identities: npt.NDArray[np.int64],
        references: npt.NDArray[np.int64],
        source_ns: npt.NDArray[np.int64],
    ) -> Generator[CameraFrame]:
        with ExitStack() as resources:
            if close := getattr(packets, "close", None):
                resources.callback(close)
            if not len(identities):
                return
            context = av.CodecContext.create(configuration.codec_name, "r")
            if not isinstance(context, VideoCodecContext):
                msg = f"codec {configuration.codec_name!r} does not describe video"
                raise TypeError(msg)
            context.extradata = configuration.extradata
            context.width, context.height = configuration.width, configuration.height
            context.thread_type = av.codec.context.ThreadType[self._config.thread_type]
            context.thread_count = self._config.thread_count
            context.copy_opaque = True
            if self._config.export_mvs:
                context.flags2 |= av.codec.context.Flags2.export_mvs
            decoded = self._decode(packets, context)
            resources.callback(decoded.close)
            target = 0
            for frame in decoded:
                identity = frame.opaque
                if not isinstance(identity, int):
                    msg = "decoded video frame lost its indexed source identity"
                    raise TypeError(msg)
                if identity != identities[target]:
                    continue
                pixels = cast("npt.NDArray[np.uint8]", frame.to_ndarray(format=self._config.dest_format))
                while target < len(identities) and identity == identities[target]:
                    yield int(references[target]), int(source_ns[target]), pixels
                    target += 1
                if target == len(identities):
                    return
            msg = f"video ended before requested frame identity {int(identities[target])}"
            raise MissingVideoFrameError(msg)

    @staticmethod
    def _decode(packets: Iterator[Packet], context: av.VideoCodecContext) -> Generator[av.VideoFrame]:
        try:
            for packet in packets:
                timing = packet.video_timing
                if timing is None or packet.identity is None:
                    msg = "video packets must carry codec timing and indexed identity"
                    raise ValueError(msg)
                encoded = av.Packet(len(packet.data))
                encoded.update(packet.data)
                encoded.dts = timing.dts_ticks
                encoded.pts = timing.pts_ticks
                encoded.time_base = timing.time_base
                encoded.is_keyframe = timing.is_keyframe
                encoded.opaque = _FrameIdentity(packet.identity)
                yield from context.decode(encoded)
            yield from context.decode(None)
        finally:
            if context.is_open:
                context.flush_buffers()
