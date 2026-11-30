# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-pass camera frames with timestamp metadata available before decoding."""

from collections.abc import Generator

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.calibration.pose import NCoreEdge, same_static_mounting, validate_static_edge

# One aligned row: the reference timestamp being served, the selected timestamp
# of the source frame chosen for it, and that frame's pixels.
type CameraFrame = tuple[int, int, npt.NDArray[np.uint8]]


@attrs.define
class CameraData:
    """One window of camera data, delivered a frame at a time.

    Pixels are decoded lazily as :meth:`frames` is iterated, without collecting
    the window's frames. Payloads from one sampling call share a forward decode
    pass and must be consumed in order.

    Attributes:
        align_timestamps_ns: the reference timestamps this window asked for.
        sensor_timestamps_ns: the source observation serving each reference.

    """

    align_timestamps_ns: npt.NDArray[np.int64] = attrs.field()
    sensor_timestamps_ns: npt.NDArray[np.int64] = attrs.field()
    _walk: Generator[CameraFrame] = attrs.field(alias="walk")
    _consumed: bool = attrs.field(init=False, default=False)

    # Caller-selected mounting metadata.
    extrinsics: NCoreEdge | None = attrs.field(
        default=None,
        converter=validate_static_edge,
        repr=False,
        eq=attrs.cmp_using(eq=same_static_mounting, require_same_type=False),
    )

    def frames(self) -> Generator[CameraFrame]:
        """Decode this window, yielding ``(align_timestamp_ns, source_timestamp_ns, frame)`` per reference.

        The frame in each row is only valid until the generator advances, and
        the same array comes back when one source frame serves several
        consecutive references. Treat it as read-only, and copy it to keep it.

        Returns:
            A generator yielding one row per reference timestamp, in ascending
            ``align_timestamp_ns`` order.

        Raises:
            RuntimeError: If this window was already decoded, or if a later
                window from the same ``sample()`` call has been. One decode is
                shared across every window and only moves forwards, so it can
                neither restart nor go back; ask the sensor for a new one.

        """
        if self._consumed:
            msg = "CameraData is single-use and has already been consumed"
            raise RuntimeError(msg)
        self._consumed = True
        return self._walk
