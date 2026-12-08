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
"""Video index and metadata classes for the sensor library."""

import typing
from fractions import Fraction
from typing import ClassVar, Protocol, Self

import attrs
import numpy as np
import numpy.typing as npt

from cosmos_curator.sensors.data._arrays import as_readonly_view
from cosmos_curator.sensors.data._validation import (
    INT64_MAX,
    INT64_MIN,
    bool_array,
    int64_array,
    strictly_increasing_int64_array,
)

VIDEO_METADATA_VERSION = "2"


def validate_timestamp_offset_ns(value: object, *, name: str = "timestamp_offset_ns") -> int:
    """Validate and normalize one signed-nanosecond quantity.

    ``name`` appears in the error, so a caller validating an origin rather than an
    offset reports the argument the caller actually passed.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{name} must be an integer, got {type(value).__name__}"
        raise ValueError(msg)  # noqa: TRY004

    normalized_value = int(value)
    if not INT64_MIN <= normalized_value <= INT64_MAX:
        msg = f"{name} must fit signed int64, got {normalized_value}"
        raise ValueError(msg)
    return normalized_value


def _is_ndarray_field(attr: attrs.Attribute) -> bool:  # type: ignore[type-arg]
    """Return True iff ``attr`` is annotated as ``numpy.typing.NDArray[...]``.

    ``numpy.typing.NDArray`` is a generic alias of ``numpy.ndarray``; we use
    :func:`typing.get_origin` to extract the underlying class and compare.
    """
    return typing.get_origin(attr.type) is np.ndarray


class _HasVideoPacketFields(Protocol):
    offset: npt.NDArray[np.int64]
    size: npt.NDArray[np.int64]
    pts_ns: npt.NDArray[np.int64]
    pts_stream: npt.NDArray[np.int64]
    is_keyframe: npt.NDArray[np.bool_]


class _HasVideoKeyframeNsFields(Protocol):
    pts_ns: npt.NDArray[np.int64]
    is_keyframe: npt.NDArray[np.bool_]


class _HasVideoKeyframeStreamFields(_HasVideoKeyframeNsFields, Protocol):
    pts_stream: npt.NDArray[np.int64]
    kf_pts_ns: npt.NDArray[np.int64]


def _packet_array_lengths(
    instance: _HasVideoPacketFields,
    _attribute: object,
    value: npt.NDArray[np.bool_],
) -> None:
    """Validate shared packet-array length invariants."""
    lens = (
        len(instance.offset),
        len(instance.size),
        len(instance.pts_ns),
        len(instance.pts_stream),
        len(instance.is_keyframe),
        len(value),
    )
    if len(set(lens)) != 1:
        error_msg = (
            "All arrays must be the same length: "
            f"offset={lens[0]} size={lens[1]} pts_ns={lens[2]} pts_stream={lens[3]} "
            f"is_keyframe={lens[4]} is_discard={lens[5]}"
        )
        raise ValueError(error_msg)


def _kf_pts_ns(
    instance: _HasVideoKeyframeNsFields,
    _attribute: object,
    value: npt.NDArray[np.int64],
) -> None:
    """Validate keyframe nanosecond timestamps against the packet timeline."""
    if len(value) != int(instance.is_keyframe.sum()):
        error_msg = "kf_pts_ns length must equal number of keyframes in is_keyframe"
        raise ValueError(error_msg)

    expected_kf_pts_ns = instance.pts_ns[instance.is_keyframe]
    if not np.array_equal(value, expected_kf_pts_ns):
        error_msg = "kf_pts_ns must equal pts_ns[is_keyframe]"
        raise ValueError(error_msg)


def _kf_pts_stream(
    instance: _HasVideoKeyframeStreamFields,
    _attribute: object,
    value: npt.NDArray[np.int64],
) -> None:
    """Validate keyframe stream timestamps against the packet timeline."""
    # Keep the explicit length check for a clearer error than the generic
    # value-mismatch failure from np.array_equal(...).
    if len(instance.kf_pts_ns) != len(value):
        error_msg = f"kf_pts_ns and kf_pts_stream must have equal length: {len(instance.kf_pts_ns)} != {len(value)}"
        raise ValueError(error_msg)

    expected_kf_pts_stream = instance.pts_stream[instance.is_keyframe]
    if not np.array_equal(value, expected_kf_pts_stream):
        error_msg = "kf_pts_stream must equal pts_stream[is_keyframe]"
        raise ValueError(error_msg)


@attrs.define(hash=False, frozen=True)
class VideoIndex:
    """Structure-of-Arrays container for video packet timestamps.

    Rows form an indexed timeline in presentation timestamp (PTS) order. Decode scheduling
    and ``container.seek`` use keyframe times (``kf_pts_stream`` / ``kf_pts_ns``) with
    the full per-packet ``pts_stream`` axis (see ``make_decode_plan`` in
    ``cosmos_curator.sensors.containers.video``).

    Stores per-packet arrays alongside the stream ``time_base`` needed to
    convert between stream-native pts units and nanoseconds.  Scalar stream
    properties (codec name, resolution, etc.) live in :class:`VideoMetadata`.

    Nanosecond timestamps are ``int64``, matching MCAP ``log_time`` /
    ``publish_time``. Stream-native timestamps use ``time_base`` ticks.

    All arrays are in ascending PTS order.  For B-frame video, this differs
    from file/decode order (DTS order), so ``offset`` is not monotonically
    increasing — it is a per-packet lookup (``offset[i]`` is the byte
    position of the packet with ``pts_ns[i]``), not a sequential scan order.

    A PTS marks a frame's start. The next display PTS closes that frame; the
    last display sample's duration is optional. ``pts_to_ns`` floors fractional
    nanoseconds, so an index time can be up to 1 ns below the same instant
    converted by rounding elsewhere; a comparison between the representations
    must accept equality. ``is_discard`` comes from the demuxed packet or
    header-index entry: such packets participate in decoding but not display.
    The cached ``display_pts_*`` views exclude them, making the first display
    PTS the natural origin of a relative display timeline.

    Attributes:
        offset: byte-offset in the file for this packet (complete packet-level index;
            not used for seeks in this library).  Not monotonically increasing for
            B-frame video (arrays are in PTS order, not file order).
        size: packet size in bytes; paired with ``offset`` for the same complete index
        pts_ns: presentation timestamps in the configured nanosecond timeline,
            in ascending order.
        pts_stream: presentation timestamps in stream-native time_base units,
            in ascending order.  Use these for seeks and decode plans to avoid
            lossy ns↔stream_pts round-trips.
        is_keyframe: boolean array indicating keyframe packets (I-frames).
        is_discard: boolean array indicating discarded packets.  Discarded
            packets are part of the decode stream, but are not displayed.
        kf_pts_ns: keyframe presentation timestamps in nanoseconds, in
            ascending order.
        kf_pts_stream: keyframe presentation timestamps in stream-native
            time_base units, in ascending order.  Use these for
            ``make_decode_plan`` and ``container.seek``.
        time_base: stream time_base as a ``Fraction``
            (e.g. ``Fraction(1, 15360)``).  Satisfies
            ``pts_to_ns(pts_stream, time_base) + timestamp_offset_ns == pts_ns``
            exactly. **Do not** compute ``pts_stream`` from ``pts_ns`` via floor
            division — the round-trip is lossy for fps-rate time_bases
            (e.g. ``Fraction(1, 30)``). Always preserve ``pts_stream`` directly
            from the container index.
        timestamp_offset_ns: fixed signed-nanosecond offset applied to the
            nanosecond timestamp arrays. Stream-native PTS arrays and
            ``time_base`` remain unchanged.
        last_display_sample_duration_ticks: positive duration of the packet at
            ``display_pts_stream[-1]``, in native ``time_base`` ticks. ``None``
            when unavailable, including after a successful header-only index.

    """

    __hash__ = None  # type: ignore[assignment]

    offset: npt.NDArray[np.int64] = attrs.field(converter=as_readonly_view, validator=int64_array)
    size: npt.NDArray[np.int64] = attrs.field(converter=as_readonly_view, validator=int64_array)
    pts_ns: npt.NDArray[np.int64] = attrs.field(converter=as_readonly_view, validator=strictly_increasing_int64_array)
    pts_stream: npt.NDArray[np.int64] = attrs.field(
        converter=as_readonly_view,
        validator=strictly_increasing_int64_array,
    )
    is_keyframe: npt.NDArray[np.bool_] = attrs.field(converter=as_readonly_view, validator=bool_array)
    is_discard: npt.NDArray[np.bool_] = attrs.field(
        converter=as_readonly_view,
        validator=attrs.validators.and_(
            bool_array,
            _packet_array_lengths,
        ),
    )
    kf_pts_ns: npt.NDArray[np.int64] = attrs.field(
        converter=as_readonly_view,
        validator=attrs.validators.and_(
            strictly_increasing_int64_array,
            _kf_pts_ns,
        ),
    )
    # Attach after `kf_pts_ns` so this validator can compare both keyframe
    # arrays once attrs has set the earlier field.
    kf_pts_stream: npt.NDArray[np.int64] = attrs.field(
        converter=as_readonly_view,
        validator=attrs.validators.and_(
            strictly_increasing_int64_array,
            _kf_pts_stream,
        ),
    )
    time_base: Fraction
    timestamp_offset_ns: int = attrs.field(default=0, converter=validate_timestamp_offset_ns)
    last_display_sample_duration_ticks: int | None = None
    _display_mask: npt.NDArray[np.bool_] = attrs.field(init=False, repr=False, eq=False)
    _display_pts_ns: npt.NDArray[np.int64] = attrs.field(init=False, repr=False, eq=False)
    _display_pts_stream: npt.NDArray[np.int64] = attrs.field(init=False, repr=False, eq=False)

    def __attrs_post_init__(self) -> None:
        """Cache display-only views derived from the packet timeline."""
        display_mask = as_readonly_view(~self.is_discard)
        object.__setattr__(self, "_display_mask", display_mask)

        display_pts_ns = as_readonly_view(self.pts_ns[display_mask])
        object.__setattr__(self, "_display_pts_ns", display_pts_ns)

        display_pts_stream = as_readonly_view(self.pts_stream[display_mask])
        object.__setattr__(self, "_display_pts_stream", display_pts_stream)

    def __len__(self) -> int:
        """Return number of packets."""
        return len(self.pts_ns)

    @property
    def display_mask(self) -> npt.NDArray[np.bool_]:
        """Return a read-only mask selecting displayable packets."""
        return self._display_mask

    @property
    def display_pts_ns(self) -> npt.NDArray[np.int64]:
        """Return displayable presentation timestamps in nanoseconds."""
        return self._display_pts_ns

    @property
    def display_pts_stream(self) -> npt.NDArray[np.int64]:
        """Return displayable presentation timestamps in stream-native units."""
        return self._display_pts_stream

    def with_timestamp_offset(self, timestamp_offset_ns: int) -> Self:
        """Return a native index shifted by ``timestamp_offset_ns``.

        A nonzero offset may be applied only when the index's
        ``timestamp_offset_ns`` is zero. Applying zero is a no-op. The
        stream-native PTS arrays and ``time_base`` are preserved for decode
        scheduling and seeking. The last display sample's duration is unchanged.
        """
        timestamp_offset_ns = validate_timestamp_offset_ns(timestamp_offset_ns)
        if self.timestamp_offset_ns != 0:
            msg = "timestamp_offset_ns can only be applied to a native VideoIndex"
            raise ValueError(msg)
        if timestamp_offset_ns == 0:
            return self

        if len(self.pts_ns):
            # ``pts_ns`` is strictly increasing, so every interior value is
            # bounded by these endpoints and cannot overflow independently.
            shifted_first_ns = int(self.pts_ns[0]) + timestamp_offset_ns
            shifted_last_ns = int(self.pts_ns[-1]) + timestamp_offset_ns
            if not (INT64_MIN <= shifted_first_ns <= INT64_MAX and INT64_MIN <= shifted_last_ns <= INT64_MAX):
                msg = (
                    "timestamp_offset_ns shifts VideoIndex timestamps outside signed int64: "
                    f"offset={timestamp_offset_ns}"
                )
                raise ValueError(msg)

        return attrs.evolve(
            self,
            pts_ns=self.pts_ns + np.int64(timestamp_offset_ns),
            kf_pts_ns=self.kf_pts_ns + np.int64(timestamp_offset_ns),
            timestamp_offset_ns=timestamp_offset_ns,
        )

    def __eq__(self, other: object) -> bool:
        """Compare packet data and time axes, ignoring the optional last display duration."""
        if not isinstance(other, VideoIndex):
            return False
        if len(self) != len(other):
            return False
        if len(self.kf_pts_ns) != len(other.kf_pts_ns):
            return False
        return (
            bool(np.all(self.offset == other.offset))
            and bool(np.all(self.size == other.size))
            and bool(np.all(self.pts_ns == other.pts_ns))
            and bool(np.all(self.pts_stream == other.pts_stream))
            and bool(np.all(self.is_keyframe == other.is_keyframe))
            and bool(np.all(self.is_discard == other.is_discard))
            and bool(np.all(self.kf_pts_ns == other.kf_pts_ns))
            and bool(np.all(self.kf_pts_stream == other.kf_pts_stream))
            and self.time_base == other.time_base
            and bool(self.timestamp_offset_ns == other.timestamp_offset_ns)
        )

    # Lazily filled by :meth:`packet_array_fields` / :meth:`scalar_fields`.
    # ``ClassVar`` keeps attrs from treating these as per-instance fields; we
    # mutate them on the class object itself, so the frozen-instance contract
    # is unaffected. Per-class storage is enforced via ``cls.__dict__`` lookup
    # (not attribute access) so a subclass with its own field set doesn't
    # silently inherit the parent's cached tuple via MRO.
    _cached_packet_array_fields: ClassVar[tuple[str, ...] | None] = None
    _cached_scalar_fields: ClassVar[tuple[str, ...] | None] = None

    @classmethod
    def packet_array_fields(cls) -> tuple[str, ...]:
        """Return the names of the per-packet ``ndarray`` attributes on this class.

        Filtered by attrs metadata: init=True, not underscore-prefixed (skips
        the ``_display_*`` caches), and annotated as ``numpy.typing.NDArray[...]``.
        Result is cached per-class on first call. Useful for downstream code
        that needs to iterate per-packet arrays (e.g. the split-comparison
        audit tool) without hardcoding a list that drifts as ``VideoIndex``
        evolves.
        """
        cached: tuple[str, ...] | None = cls.__dict__.get("_cached_packet_array_fields")
        if cached is None:
            cached = tuple(
                f.name for f in attrs.fields(cls) if f.init and not f.name.startswith("_") and _is_ndarray_field(f)
            )
            cls._cached_packet_array_fields = cached
        return cached

    @classmethod
    def scalar_fields(cls) -> tuple[str, ...]:
        """Return the names of the scalar (non-array) attributes on this class.

        Complement of :meth:`packet_array_fields` over the init=True,
        non-underscore-prefixed attrs fields. Includes optional measurements
        even if they do not participate in equality. New non-array init
        fields appear automatically.
        """
        cached: tuple[str, ...] | None = cls.__dict__.get("_cached_scalar_fields")
        if cached is None:
            cached = tuple(
                f.name for f in attrs.fields(cls) if f.init and not f.name.startswith("_") and not _is_ndarray_field(f)
            )
            cls._cached_scalar_fields = cached
        return cached


def _parse_serialized_bool(value: str, *, field: str) -> bool:
    """Parse a serialized boolean, rejecting anything but ``"True"`` / ``"False"``.

    Keeps the deserialization error surface consistent with the numeric fields,
    which raise on invalid input rather than silently coercing.
    """
    if value not in ("True", "False"):
        msg = f"invalid {field} value: {value!r} (expected 'True' or 'False')"
        raise ValueError(msg)
    return value == "True"


@attrs.define(frozen=True)
class VideoMetadata:
    """Scalar properties of a video stream.

    Pairs with :class:`VideoIndex` (which holds per-packet arrays).  Together
    they represent everything extracted from the container index without
    demuxing.  Obtain both via :func:`~cosmos_curator.sensors.containers.video.make_index_and_metadata`.

    Attributes:
        codec_name: video codec name as reported by libavcodec
            (e.g., ``'h264'``, ``'hevc'``, ``'vp9'``, ``'av1'``).
        has_bframes: whether the stream's header signals B-frames (the decoder
            frame-reordering buffer is non-empty).  Set by libavcodec on decode,
            so it reliably indicates whether B-frames are present without scanning
            the stream.
        codec_profile: human-readable codec profile string as reported by
            libavcodec (e.g., ``'High'``, ``'Main'``, ``'Baseline'`` for
            H.264; ``'Main'``, ``'High'`` for HEVC).  Together with
            ``has_bframes``, indicates whether B-frames are structurally
            possible for this stream.  Empty string if not set.
        container_format: container format name as reported by libavformat
            (e.g., ``'mp4'``, ``'matroska,webm'``).
        height: frame height in pixels.
        width: frame width in pixels.
        avg_frame_rate: nominal container frame rate as a ``Fraction``
            (e.g., ``Fraction(30, 1)`` for 30 fps,
            ``Fraction(30000, 1001)`` for 29.97 fps).  Derived from the
            container header; use this to understand the encoded stream rate
            relative to your sampling rate, not the sensor's acquisition cadence.
        pix_fmt: pixel format string as reported by libavcodec
            (e.g., ``'yuv420p'``, ``'yuv420p10le'``, ``'yuvj420p'``).
            Indicates chroma subsampling and bit depth; relevant when callers
            need to reason about color precision or GPU texture formats.
        bit_rate_bps: actual video bitrate in bits per second, computed from
            total indexed packet bytes times eight, divided by the time from
            the first frame's start to the last frame's end. The last frame
            lasts as long as the spacing before it, following the stream's own
            cadence. More reliable than the header-declared bitrate, which is
            often absent or inaccurate in camera-recorder output. ``0`` if the
            stream contains fewer than two frames (duration indeterminate).

    """

    codec_name: str
    has_bframes: bool
    codec_profile: str
    container_format: str
    height: int = attrs.field(validator=attrs.validators.gt(0))
    width: int = attrs.field(validator=attrs.validators.gt(0))
    avg_frame_rate: Fraction
    pix_fmt: str
    bit_rate_bps: int

    @classmethod
    def from_string_dict(cls, data: dict[str, str]) -> Self:
        """Deserialize :class:`VideoMetadata` from a string-only mapping.

        Args:
            data: Serialized metadata values.

        Raises:
            ValueError: if required keys are missing, version mismatches, or values are invalid.

        """
        required = {
            "version",
            "codec_name",
            "has_bframes",
            "codec_profile",
            "container_format",
            "height",
            "width",
            "avg_frame_rate_numerator",
            "avg_frame_rate_denominator",
            "pix_fmt",
            "bit_rate_bps",
        }
        missing = sorted(required.difference(data))
        if missing:
            msg = f"VideoMetadata payload missing required keys: {', '.join(missing)}"
            raise ValueError(msg)

        actual_version = data["version"]
        if actual_version != VIDEO_METADATA_VERSION:
            msg = f"unsupported VideoMetadata payload version {actual_version!r}"
            raise ValueError(msg)

        try:
            avg_frame_rate = Fraction(
                int(data["avg_frame_rate_numerator"]),
                int(data["avg_frame_rate_denominator"]),
            )
            has_bframes = _parse_serialized_bool(data["has_bframes"], field="has_bframes")
            return cls(
                codec_name=data["codec_name"],
                has_bframes=has_bframes,
                codec_profile=data["codec_profile"],
                container_format=data["container_format"],
                height=int(data["height"]),
                width=int(data["width"]),
                avg_frame_rate=avg_frame_rate,
                pix_fmt=data["pix_fmt"],
                bit_rate_bps=int(data["bit_rate_bps"]),
            )
        except (ValueError, ZeroDivisionError) as e:
            msg = f"invalid VideoMetadata payload: {data!r}"
            raise ValueError(msg) from e

    def to_string_dict(self) -> dict[str, str]:
        """Serialize :class:`VideoMetadata` to a string-only mapping."""
        return {
            "version": VIDEO_METADATA_VERSION,
            "codec_name": self.codec_name,
            "has_bframes": str(self.has_bframes),
            "codec_profile": self.codec_profile,
            "container_format": self.container_format,
            "height": str(self.height),
            "width": str(self.width),
            "avg_frame_rate_numerator": str(self.avg_frame_rate.numerator),
            "avg_frame_rate_denominator": str(self.avg_frame_rate.denominator),
            "pix_fmt": self.pix_fmt,
            "bit_rate_bps": str(self.bit_rate_bps),
        }
