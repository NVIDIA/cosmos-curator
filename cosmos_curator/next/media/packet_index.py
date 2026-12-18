# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Index a local MP4's video packets and the frames a sequential decode presents, from its boxes alone.

Video-cut (bit-rate gate, source filters, fixed-stride extent), clip-scores, and video-transcode share this
index. Changes to its frame selection, timestamps, refusals, or bit rate require reviewing those recipes'
contract versions.

The index reads only the source's ``ftyp``, ``moov``, and ``moof`` boxes, seeking past media. libav takes the
timestamps, byte range, and size of each packet a decode of the source reads from them, applying the edit list as
that decode does, and keyframes come from libav's header index of the same boxes. The recipes accept MP4 sources
by contract; any other source is refused as invalid media.
"""

from fractions import Fraction
from pathlib import Path

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.next.media.failures import InvalidMediaError
from cosmos_curator.next.media.spans import validate_display_extent
from cosmos_curator.sensors.containers.mp4.errors import (
    DuplicatePtsError,
    InvalidVideoDimensionsError,
    NoKeyframeError,
    NoValidPtsError,
    UnindexableVideoError,
)
from cosmos_curator.sensors.containers.mp4.indexing import read_box_index
from cosmos_curator.sensors.containers.mp4.probe import VideoProbe
from cosmos_curator.sensors.containers.video import pts_to_ns
from cosmos_curator.sensors.data._arrays import as_readonly_view


@attrs.define(frozen=True, eq=False)
class PacketIndex:
    """One video stream's packets and the frames a sequential decode of them presents.

    Ticks are the decoder's presentation timestamps in ``time_base`` units, after libav applies the
    container's edit list. Arrays are read-only views.

    Attributes:
        time_base: Time base of every tick array.
        display_pts_stream: Ticks of every frame the decoder presents, strictly increasing.
        display_pts_ns: ``display_pts_stream`` floored to nanoseconds.
        keyframe_ticks: Every keyframe's ticks, ascending, including keyframes the decoder reads but does not present.
        codec_name: Codec name as libavcodec reports it.
        bit_rate_bps: Every packet's bits over the time from the first packet's start to the last packet's end, the
            last packet lasting as long as the spacing before it; ``None`` for a single packet.

    """

    time_base: Fraction
    display_pts_stream: npt.NDArray[np.int64] = attrs.field(converter=as_readonly_view)
    display_pts_ns: npt.NDArray[np.int64] = attrs.field(converter=as_readonly_view)
    keyframe_ticks: npt.NDArray[np.int64] = attrs.field(converter=as_readonly_view)
    codec_name: str
    bit_rate_bps: int | None


def index_packets(path: Path, duration_ns: int | None = None) -> PacketIndex:
    """Index the first video stream of a local MP4 from its boxes, without reading or decoding media.

    Args:
        path: Local MP4 file.
        duration_ns: Probed duration. When given, the presented frames must start within this span.

    Raises:
        InvalidMediaError: The source is not an MP4 libav can index from its boxes or has no video stream, or the
            sensor library refuses it (for example, no keyframe or duplicate timestamps); or ``duration_ns`` is
            given and no frame is presented or the presented frames span past it.

    """
    try:
        with path.open("rb") as stream:
            probe = read_box_index(stream, apply_edit_list=True).probe
        packet_index = _packet_index(probe)
    except UnindexableVideoError as exc:
        # Typed sensor refusals, including libav failures reading the boxes, describe bad media;
        # plain ValueError (caller or code faults) propagates to stop the run.
        msg = f"Source cannot be packet-indexed: {exc}"
        raise InvalidMediaError(msg) from exc
    if duration_ns is not None:
        # Packet indexing floors timestamps while decoding rounds them, so validate
        # the floored extent and let equality pass before any later rounding.
        validate_display_extent(packet_index.display_pts_ns, duration_ns)
    return packet_index


def _packet_index(probe: VideoProbe) -> PacketIndex:
    """Order a full-demux probe by presentation time, refusing streams no frame can be decoded from."""
    if probe.width <= 0 or probe.height <= 0:
        msg = f"video stream 0 has invalid dimensions: width={probe.width}, height={probe.height}"
        raise InvalidVideoDimensionsError(msg)
    if not len(probe):
        msg = "video stream 0 contains no packets with valid PTS"
        raise NoValidPtsError(msg)
    if not probe.is_keyframe.any():
        msg = "video stream 0 contains no keyframes"
        raise NoKeyframeError(msg)
    pts_ticks = probe.dts if probe.composition_offset is None else probe.dts + probe.composition_offset
    pts_ns = pts_to_ns(pts_ticks, probe.time_base)
    # Decode order differs from presentation order for reordered streams.
    order = np.argsort(pts_ns, kind="stable")
    pts_ticks, pts_ns = pts_ticks[order], pts_ns[order]
    duplicate_count = int(np.count_nonzero(pts_ns[1:] == pts_ns[:-1]))
    if duplicate_count:
        noun = "packet" if duplicate_count == 1 else "packets"
        msg = f"video stream 0 has {duplicate_count} {noun} repeating a PTS"
        raise DuplicatePtsError(msg)
    bit_rate_bps = None
    if len(pts_ns) > 1:
        last_frame_spacing_ns = int(pts_ns[-1]) - int(pts_ns[-2])
        duration_ns = int(pts_ns[-1]) - int(pts_ns[0]) + last_frame_spacing_ns
        bit_rate_bps = int(int(probe.size.sum()) * 8 / (duration_ns / 1_000_000_000))
    # libav marks samples an edit list excludes as discarded: decoders read them, but no frame is presented.
    presented = ~probe.is_discard[order]
    return PacketIndex(
        time_base=probe.time_base,
        display_pts_stream=pts_ticks[presented],
        display_pts_ns=pts_ns[presented],
        keyframe_ticks=pts_ticks[probe.is_keyframe[order]],
        codec_name=probe.codec_name,
        bit_rate_bps=bit_rate_bps,
    )
