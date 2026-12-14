# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Index local video packets for bit rate and optional display-extent validation."""

from pathlib import Path

import av

from cosmos_curator.next.media.failures import InvalidMediaError
from cosmos_curator.next.media.spans import validate_display_extent
from cosmos_curator.sensors.containers.mp4.errors import UnindexableVideoError
from cosmos_curator.sensors.containers.video import make_index_and_metadata
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from cosmos_curator.sensors.data.video import VideoIndex


def filter_index(path: Path, duration_ns: int | None = None) -> tuple[VideoIndex, int | None]:
    """Index packets for video bit rate and optional first-frame-relative extent consumers.

    Demuxes every video packet to read its timestamps without decoding.

    Raises:
        InvalidMediaError: If the source has no video stream or is refused as unindexable media, or an extent
            consumer is requested and the index has no displayable frame or extends past ``duration_ns``.

    """
    with path.open("rb") as stream:
        try:
            # AUTO can refuse a short MOV/MP4 header index, and its bounded probe
            # can miss composition offsets that first appear later in the stream.
            # Every caller already has the media file locally. FULL_DEMUX reads the
            # video packets without another download or pixel decode.
            index, index_metadata = make_index_and_metadata(
                stream,
                index_method=VideoIndexCreationMethod.FULL_DEMUX,
            )
        except (UnindexableVideoError, av.error.InvalidDataError) as exc:
            # Typed sensor refusals and PyAV invalid-data errors describe bad media;
            # plain ValueError (caller or code faults) propagates to stop the run.
            msg = f"Source cannot be packet-indexed: {exc}"
            raise InvalidMediaError(msg) from exc
    # A single-frame index has no presentation span over which to measure a rate.
    # Multi-frame measurements remain valid even when integer truncation yields zero.
    video_bit_rate = None if len(index) <= 1 else index_metadata.bit_rate_bps
    if duration_ns is None:
        return index, video_bit_rate
    # Packet indexing floors timestamps while decoding rounds them, so validate
    # the floored display extent and let equality pass before any later rounding.
    validate_display_extent(index.display_pts_ns, duration_ns)
    return index, video_bit_rate
