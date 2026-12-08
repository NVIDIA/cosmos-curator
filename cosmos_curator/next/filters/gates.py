# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source gates evaluated before decoding.

``metadata_rejection`` checks cheap probe fields first: minimum duration,
maximum duration, frame rate, then resolution. ``bit_rate_rejection`` checks
the video stream's packet-index rate only after those gates pass. Each gate is
optional and both checks are pure. The configuration and checks share this
module because they need no runtime plugin, so there is no heavy half to keep
out of a driver-side import.
"""

from typing import Annotated, Self

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.filters.config_base import FrozenConfig, list_to_tuple
from cosmos_curator.next.filters.contracts import GateReason
from cosmos_curator.next.media.ffmpeg import VideoMetadata
from cosmos_curator.next.media.spans import nearest_integer_frame_rate, seconds_to_nanoseconds


class SourceGatesConfig(FrozenConfig):
    """Gates evaluated on a source before decoding.

    Duration, frame rate, and resolution come from the cheap probe. Bit rate
    comes from the packet index built only after those gates pass. The first
    failing gate is the recorded reason.

    Every gate is optional and an unset gate is not evaluated, but at least one
    must be set. Comparisons are strict, so a value exactly at a bound passes.
    """

    min_duration_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Reject sources whose probed duration is shorter than this many seconds.",
    )
    max_duration_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Reject sources whose probed duration is longer than this many seconds.",
    )
    min_bit_rate_bps: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Reject sources whose video stream carries fewer than this many bits per second, measured as its "
            "packet bytes over its presentation span from a packet index; audio and container overhead are not "
            "counted. A one-frame index has no measurable rate and passes; an unindexable source fails before "
            "this gate. A minimum of N in the 1024 bit/s units of earlier splitters is 1024 * N here."
        ),
    )
    frame_rates: tuple[Annotated[int, Field(ge=1)], ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Accept only sources whose probed frame rate, rounded to the nearest integer with halves to even, "
            "is in this list."
        ),
    )
    min_long_side: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Reject sources whose longer side, max(width, height), is shorter than this many pixels, so landscape "
            "and portrait sources are judged alike. An earlier splitter's raw-width minimum maps here."
        ),
    )
    min_short_side: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Reject sources whose shorter side, min(width, height), is shorter than this many pixels, so landscape "
            "and portrait sources are judged alike. An earlier splitter's raw-height minimum maps here."
        ),
    )

    _frame_rates_as_tuple = field_validator("frame_rates", mode="before")(list_to_tuple)

    @field_validator("frame_rates")
    @classmethod
    def _sorted_unique(cls, value: tuple[int, ...] | None) -> tuple[int, ...] | None:
        # Sorted after element validation, so an unorderable entry is reported as a
        # validation error. Sorting keeps the contract independent of the listed order.
        if value is None:
            return None
        if len(set(value)) != len(value):
            msg = "frame_rates must not repeat a value"
            raise ValueError(msg)
        return tuple(sorted(value))

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        # An empty block decides nothing, yet it would still add itself to the host's
        # contract and rebind its output; a host omits the block to run no gates.
        if all(getattr(self, name) is None for name in type(self).model_fields):
            msg = "set at least one gate"
            raise ValueError(msg)
        # A minimum rounding to 0 ns would reject nothing, not even a 0 ns source
        # shorter than it, while still changing the contract.
        if self.min_duration_ns is not None and self.min_duration_ns < 1:
            msg = "min_duration_s must be at least 1 ns"
            raise ValueError(msg)
        if (
            self.min_duration_ns is not None
            and self.max_duration_ns is not None
            and self.min_duration_ns > self.max_duration_ns
        ):
            msg = "min_duration_s must not exceed max_duration_s"
            raise ValueError(msg)
        return self

    @property
    def min_duration_ns(self) -> int | None:
        """Return the minimum duration on the integer-nanosecond timeline the probe reports."""
        return None if self.min_duration_s is None else seconds_to_nanoseconds(self.min_duration_s)

    @property
    def max_duration_ns(self) -> int | None:
        """Return the maximum duration on the integer-nanosecond timeline the probe reports."""
        return None if self.max_duration_s is None else seconds_to_nanoseconds(self.max_duration_s)

    @property
    def contract(self) -> dict[str, object]:
        """Return the set gates only, with durations in nanoseconds, so an unset gate changes no digest."""
        values = {
            "min_duration_ns": self.min_duration_ns,
            "max_duration_ns": self.max_duration_ns,
            "min_bit_rate_bps": self.min_bit_rate_bps,
            "frame_rates": None if self.frame_rates is None else list(self.frame_rates),
            "min_long_side": self.min_long_side,
            "min_short_side": self.min_short_side,
        }
        # Owned by this package: bump it when the same source and settings could
        # receive a different decision or reason, so output bound to the old decisions
        # is never extended under the new ones. That covers a change to a comparison,
        # the rounding, or the reason order here, a change to how VideoMetadata
        # derives duration, frame rate, width, or height, and a change to how the
        # packet index measures video bit rate.
        return {"behavior_version": 2, **{key: value for key, value in values.items() if value is not None}}


def metadata_rejection(metadata: VideoMetadata, gates: SourceGatesConfig) -> GateReason | None:
    """Return the first failing cheap probe gate, or None when every set probe gate passes.

    Comparisons are strict, so a value equal to a bound passes.
    """
    # These checks follow the probe-gate subset of GateReason's declaration order.
    if gates.min_duration_ns is not None and metadata.duration_ns < gates.min_duration_ns:
        return GateReason.MIN_DURATION
    if gates.max_duration_ns is not None and metadata.duration_ns > gates.max_duration_ns:
        return GateReason.MAX_DURATION
    # Halves go to even (24.5 -> 24, 25.5 -> 26), as earlier splitters' gate did.
    if gates.frame_rates is not None and nearest_integer_frame_rate(metadata.frame_rate) not in gates.frame_rates:
        return GateReason.FRAME_RATE
    long_side, short_side = max(metadata.width, metadata.height), min(metadata.width, metadata.height)
    # Orientation-aware by decision: earlier splitters compared raw width and height,
    # so a portrait source they rejected can pass here.
    if (gates.min_long_side is not None and long_side < gates.min_long_side) or (
        gates.min_short_side is not None and short_side < gates.min_short_side
    ):
        return GateReason.MIN_RESOLUTION
    return None


def bit_rate_rejection(video_bit_rate: int | None, gates: SourceGatesConfig) -> GateReason | None:
    """Return the bit-rate rejection, or None when the measured rate passes."""
    # The rate is the video stream's packet bytes over its presentation span, from a
    # packet index. FFprobe is not used: its stream rate is a header figure that, on
    # a fragmented MP4 with a segment index, describes the indexed part rather than
    # the stream. Its container rate divides the whole file, audio included, by the
    # declared duration, so audio and an incorrect duration both move it. Either
    # figure can decide on bytes the video does not carry. Only a one-frame packet
    # index has no measured rate and passes; an unindexable source fails before this gate.
    if gates.min_bit_rate_bps is not None and video_bit_rate is not None and video_bit_rate < gates.min_bit_rate_bps:
        return GateReason.MIN_BIT_RATE
    return None
