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
"""Test video utilities for the sensor library."""

from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.sensors.data.video import VIDEO_METADATA_VERSION, VideoIndex, VideoMetadata


@pytest.mark.parametrize("has_bframes", [False, True])
def test_video_metadata_string_dict_round_trip(has_bframes: bool) -> None:  # noqa: FBT001
    """VideoMetadata should round-trip through the string-only wire format."""
    metadata = VideoMetadata(
        codec_name="h264",
        has_bframes=has_bframes,
        codec_profile="High",
        container_format="mp4",
        height=1080,
        width=1920,
        avg_frame_rate=Fraction(30000, 1001),
        pix_fmt="yuv420p",
        bit_rate_bps=4_500_000,
    )

    payload = metadata.to_string_dict()

    assert payload["avg_frame_rate_numerator"] == "30000"
    assert payload["avg_frame_rate_denominator"] == "1001"
    assert payload["version"] == VIDEO_METADATA_VERSION
    assert payload["has_bframes"] == str(has_bframes)
    assert VideoMetadata.from_string_dict(payload) == metadata


def test_video_metadata_from_string_dict_raises_on_invalid_has_bframes() -> None:
    """A has_bframes value other than 'True'/'False' is rejected, not silently False."""
    metadata = VideoMetadata(
        codec_name="h264",
        has_bframes=True,
        codec_profile="High",
        container_format="mp4",
        height=16,
        width=16,
        avg_frame_rate=Fraction(30, 1),
        pix_fmt="yuv420p",
        bit_rate_bps=1234,
    )
    payload = metadata.to_string_dict()
    payload["has_bframes"] = "yes"

    with pytest.raises(ValueError, match="invalid VideoMetadata payload"):
        VideoMetadata.from_string_dict(payload)


def test_video_metadata_from_string_dict_raises_on_missing_keys() -> None:
    """VideoMetadata deserialization should fail if required keys are absent."""
    with pytest.raises(ValueError, match="missing required keys"):
        VideoMetadata.from_string_dict({"version": VIDEO_METADATA_VERSION, "codec_name": "h264"})


def test_video_metadata_from_string_dict_raises_on_version_mismatch() -> None:
    """VideoMetadata deserialization should reject unsupported payload versions."""
    metadata = VideoMetadata(
        codec_name="h264",
        has_bframes=False,
        codec_profile="Main",
        container_format="mp4",
        height=16,
        width=16,
        avg_frame_rate=Fraction(30, 1),
        pix_fmt="yuv420p",
        bit_rate_bps=1234,
    )

    payload = metadata.to_string_dict()
    payload["version"] = "999"

    with pytest.raises(ValueError, match="unsupported VideoMetadata payload version"):
        VideoMetadata.from_string_dict(payload)


def test_video_metadata_from_string_dict_raises_on_invalid_fraction() -> None:
    """VideoMetadata deserialization should reject invalid frame-rate fractions."""
    metadata = VideoMetadata(
        codec_name="h264",
        has_bframes=False,
        codec_profile="Main",
        container_format="mp4",
        height=16,
        width=16,
        avg_frame_rate=Fraction(30, 1),
        pix_fmt="yuv420p",
        bit_rate_bps=1234,
    )
    payload = metadata.to_string_dict()
    payload["avg_frame_rate_denominator"] = "0"

    with pytest.raises(ValueError, match="invalid VideoMetadata payload"):
        VideoMetadata.from_string_dict(payload)


def test_video_index_eq_returns_false_for_different_lengths() -> None:
    """VideoIndex equality should return False, not raise, for mismatched array lengths."""
    shorter = VideoIndex(
        offset=np.array([0, 10], dtype=np.int64),
        size=np.array([100, 100], dtype=np.int64),
        pts_ns=np.array([0, 1], dtype=np.int64),
        pts_stream=np.array([0, 1], dtype=np.int64),
        is_keyframe=np.array([True, False], dtype=np.bool_),
        is_discard=np.array([False, False], dtype=np.bool_),
        kf_pts_ns=np.array([0], dtype=np.int64),
        kf_pts_stream=np.array([0], dtype=np.int64),
        time_base=Fraction(1, 30),
    )
    longer = VideoIndex(
        offset=np.array([0, 10, 20], dtype=np.int64),
        size=np.array([100, 100, 100], dtype=np.int64),
        pts_ns=np.array([0, 1, 2], dtype=np.int64),
        pts_stream=np.array([0, 1, 2], dtype=np.int64),
        is_keyframe=np.array([True, False, False], dtype=np.bool_),
        is_discard=np.array([False, False, False], dtype=np.bool_),
        kf_pts_ns=np.array([0], dtype=np.int64),
        kf_pts_stream=np.array([0], dtype=np.int64),
        time_base=Fraction(1, 30),
    )

    assert (shorter == longer) is False


def test_video_index_eq_returns_false_for_non_video_index() -> None:
    """VideoIndex equality should return False for unrelated objects."""
    index = VideoIndex(
        offset=np.array([0, 10], dtype=np.int64),
        size=np.array([100, 100], dtype=np.int64),
        pts_ns=np.array([0, 1], dtype=np.int64),
        pts_stream=np.array([0, 1], dtype=np.int64),
        is_keyframe=np.array([True, False], dtype=np.bool_),
        is_discard=np.array([False, False], dtype=np.bool_),
        kf_pts_ns=np.array([0], dtype=np.int64),
        kf_pts_stream=np.array([0], dtype=np.int64),
        time_base=Fraction(1, 30),
    )

    assert (index == object()) is False


def test_video_index_eq_returns_true_for_identical_indexes() -> None:
    """VideoIndex equality should return True when all stored fields match exactly."""
    lhs = VideoIndex(
        offset=np.array([0, 10], dtype=np.int64),
        size=np.array([100, 100], dtype=np.int64),
        pts_ns=np.array([0, 1], dtype=np.int64),
        pts_stream=np.array([0, 1], dtype=np.int64),
        is_keyframe=np.array([True, False], dtype=np.bool_),
        is_discard=np.array([False, False], dtype=np.bool_),
        kf_pts_ns=np.array([0], dtype=np.int64),
        kf_pts_stream=np.array([0], dtype=np.int64),
        time_base=Fraction(1, 30),
    )
    rhs = VideoIndex(
        offset=np.array([0, 10], dtype=np.int64),
        size=np.array([100, 100], dtype=np.int64),
        pts_ns=np.array([0, 1], dtype=np.int64),
        pts_stream=np.array([0, 1], dtype=np.int64),
        is_keyframe=np.array([True, False], dtype=np.bool_),
        is_discard=np.array([False, False], dtype=np.bool_),
        kf_pts_ns=np.array([0], dtype=np.int64),
        kf_pts_stream=np.array([0], dtype=np.int64),
        time_base=Fraction(1, 30),
    )

    assert (lhs == rhs) is True


def test_video_index_eq_returns_false_for_different_keyframe_lengths() -> None:
    """VideoIndex equality should return False when packet arrays match but keyframe arrays differ in length."""
    one_keyframe = VideoIndex(
        offset=np.array([0, 10, 20], dtype=np.int64),
        size=np.array([100, 100, 100], dtype=np.int64),
        pts_ns=np.array([0, 1, 2], dtype=np.int64),
        pts_stream=np.array([0, 1, 2], dtype=np.int64),
        is_keyframe=np.array([True, False, False], dtype=np.bool_),
        is_discard=np.array([False, False, False], dtype=np.bool_),
        kf_pts_ns=np.array([0], dtype=np.int64),
        kf_pts_stream=np.array([0], dtype=np.int64),
        time_base=Fraction(1, 30),
    )
    two_keyframes = VideoIndex(
        offset=np.array([0, 10, 20], dtype=np.int64),
        size=np.array([100, 100, 100], dtype=np.int64),
        pts_ns=np.array([0, 1, 2], dtype=np.int64),
        pts_stream=np.array([0, 1, 2], dtype=np.int64),
        is_keyframe=np.array([True, False, True], dtype=np.bool_),
        is_discard=np.array([False, False, False], dtype=np.bool_),
        kf_pts_ns=np.array([0, 2], dtype=np.int64),
        kf_pts_stream=np.array([0, 2], dtype=np.int64),
        time_base=Fraction(1, 30),
    )

    assert (one_keyframe == two_keyframes) is False


def test_video_index_raises_on_mismatched_main_array_lengths() -> None:
    """VideoIndex should reject mismatched packet-array lengths before any deeper validation."""
    with pytest.raises(ValueError, match="All arrays must be the same length"):
        VideoIndex(
            offset=np.array([0, 10], dtype=np.int64),
            size=np.array([100], dtype=np.int64),
            pts_ns=np.array([0, 1], dtype=np.int64),
            pts_stream=np.array([0, 1], dtype=np.int64),
            is_keyframe=np.array([True, False], dtype=np.bool_),
            is_discard=np.array([False, False], dtype=np.bool_),
            kf_pts_ns=np.array([0], dtype=np.int64),
            kf_pts_stream=np.array([0], dtype=np.int64),
            time_base=Fraction(1, 30),
        )


def test_video_index_raises_on_mismatched_keyframe_array_lengths() -> None:
    """VideoIndex should reject kf_pts_ns / kf_pts_stream arrays with different lengths."""
    with pytest.raises(ValueError, match="kf_pts_ns and kf_pts_stream must have equal length"):
        VideoIndex(
            offset=np.array([0, 10], dtype=np.int64),
            size=np.array([100, 100], dtype=np.int64),
            pts_ns=np.array([0, 1], dtype=np.int64),
            pts_stream=np.array([0, 1], dtype=np.int64),
            is_keyframe=np.array([True, False], dtype=np.bool_),
            is_discard=np.array([False, False], dtype=np.bool_),
            kf_pts_ns=np.array([0], dtype=np.int64),
            kf_pts_stream=np.array([0, 1], dtype=np.int64),
            time_base=Fraction(1, 30),
        )


def test_video_index_raises_on_keyframe_count_mismatch() -> None:
    """VideoIndex should reject kf arrays whose length does not match is_keyframe count."""
    with pytest.raises(ValueError, match="kf_pts_ns length must equal number of keyframes in is_keyframe"):
        VideoIndex(
            offset=np.array([0, 10, 20], dtype=np.int64),
            size=np.array([100, 100, 100], dtype=np.int64),
            pts_ns=np.array([0, 1, 2], dtype=np.int64),
            pts_stream=np.array([0, 1, 2], dtype=np.int64),
            is_keyframe=np.array([True, False, False], dtype=np.bool_),
            is_discard=np.array([False, False, False], dtype=np.bool_),
            kf_pts_ns=np.array([0, 2], dtype=np.int64),
            kf_pts_stream=np.array([0, 2], dtype=np.int64),
            time_base=Fraction(1, 30),
        )


def test_video_index_raises_on_kf_pts_ns_value_mismatch() -> None:
    """VideoIndex should reject kf_pts_ns values that do not match pts_ns at keyframe positions."""
    with pytest.raises(ValueError, match=r"kf_pts_ns must equal pts_ns\[is_keyframe\]"):
        VideoIndex(
            offset=np.array([0, 10, 20], dtype=np.int64),
            size=np.array([100, 100, 100], dtype=np.int64),
            pts_ns=np.array([100, 200, 300], dtype=np.int64),
            pts_stream=np.array([10, 20, 30], dtype=np.int64),
            is_keyframe=np.array([True, False, True], dtype=np.bool_),
            is_discard=np.array([False, False, False], dtype=np.bool_),
            kf_pts_ns=np.array([101, 301], dtype=np.int64),
            kf_pts_stream=np.array([10, 30], dtype=np.int64),
            time_base=Fraction(1, 30),
        )


def test_video_index_raises_on_kf_pts_stream_value_mismatch() -> None:
    """VideoIndex should reject kf_pts_stream values that do not match pts_stream at keyframe positions."""
    with pytest.raises(ValueError, match=r"kf_pts_stream must equal pts_stream\[is_keyframe\]"):
        VideoIndex(
            offset=np.array([0, 10, 20], dtype=np.int64),
            size=np.array([100, 100, 100], dtype=np.int64),
            pts_ns=np.array([100, 200, 300], dtype=np.int64),
            pts_stream=np.array([10, 20, 30], dtype=np.int64),
            is_keyframe=np.array([True, False, True], dtype=np.bool_),
            is_discard=np.array([False, False, False], dtype=np.bool_),
            kf_pts_ns=np.array([100, 300], dtype=np.int64),
            kf_pts_stream=np.array([11, 31], dtype=np.int64),
            time_base=Fraction(1, 30),
        )


def test_video_index_raises_on_unsorted_pts_ns() -> None:
    """VideoIndex should reject non-increasing pts_ns arrays."""
    with pytest.raises(ValueError, match="pts_ns must be strictly sorted in ascending order with no duplicates"):
        VideoIndex(
            offset=np.array([0, 10, 20], dtype=np.int64),
            size=np.array([100, 100, 100], dtype=np.int64),
            pts_ns=np.array([0, 2, 1], dtype=np.int64),
            pts_stream=np.array([0, 1, 2], dtype=np.int64),
            is_keyframe=np.array([True, False, False], dtype=np.bool_),
            is_discard=np.array([False, False, False], dtype=np.bool_),
            kf_pts_ns=np.array([0], dtype=np.int64),
            kf_pts_stream=np.array([0], dtype=np.int64),
            time_base=Fraction(1, 30),
        )


def test_video_index_raises_on_unsorted_pts_stream() -> None:
    """VideoIndex should reject non-increasing pts_stream arrays."""
    with pytest.raises(ValueError, match="pts_stream must be strictly sorted in ascending order with no duplicates"):
        VideoIndex(
            offset=np.array([0, 10, 20], dtype=np.int64),
            size=np.array([100, 100, 100], dtype=np.int64),
            pts_ns=np.array([0, 1, 2], dtype=np.int64),
            pts_stream=np.array([0, 2, 1], dtype=np.int64),
            is_keyframe=np.array([True, False, False], dtype=np.bool_),
            is_discard=np.array([False, False, False], dtype=np.bool_),
            kf_pts_ns=np.array([0], dtype=np.int64),
            kf_pts_stream=np.array([0], dtype=np.int64),
            time_base=Fraction(1, 30),
        )


def test_video_index_raises_on_unsorted_keyframe_timestamps() -> None:
    """VideoIndex should reject non-increasing keyframe timestamp arrays."""
    with pytest.raises(ValueError, match="kf_pts_ns must be strictly sorted in ascending order with no duplicates"):
        VideoIndex(
            offset=np.array([0, 10, 20], dtype=np.int64),
            size=np.array([100, 100, 100], dtype=np.int64),
            pts_ns=np.array([0, 1, 2], dtype=np.int64),
            pts_stream=np.array([0, 1, 2], dtype=np.int64),
            is_keyframe=np.array([True, False, True], dtype=np.bool_),
            is_discard=np.array([False, False, False], dtype=np.bool_),
            kf_pts_ns=np.array([2, 0], dtype=np.int64),
            kf_pts_stream=np.array([0, 2], dtype=np.int64),
            time_base=Fraction(1, 30),
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("offset", np.array([[0, 10]], dtype=np.int64), r"offset must be 1-D"),
        ("pts_ns", np.array([0, 1], dtype=np.int32), r"pts_ns must have dtype int64"),
        ("pts_stream", np.array([0, 1], dtype=np.int32), r"pts_stream must have dtype int64"),
        ("is_keyframe", np.array([1, 0], dtype=np.int64), r"is_keyframe must have dtype bool"),
        ("is_discard", np.array([0, 1], dtype=np.int64), r"is_discard must have dtype bool"),
        ("pts_ns", np.array([[0, 1]], dtype=np.int64), r"pts_ns must be 1-D"),
    ],
)
def test_video_index_rejects_invalid_array_dtype_or_ndim(
    field: str,
    value: npt.NDArray[Any],
    match: str,
) -> None:
    """VideoIndex should validate array dtypes and dimensionality at the API boundary."""
    kwargs: dict[str, Any] = {
        "offset": np.array([0, 10], dtype=np.int64),
        "size": np.array([100, 100], dtype=np.int64),
        "pts_ns": np.array([0, 1], dtype=np.int64),
        "pts_stream": np.array([0, 1], dtype=np.int64),
        "is_keyframe": np.array([True, False], dtype=np.bool_),
        "is_discard": np.array([False, False], dtype=np.bool_),
        "kf_pts_ns": np.array([0], dtype=np.int64),
        "kf_pts_stream": np.array([0], dtype=np.int64),
        "time_base": Fraction(1, 30),
    }
    kwargs[field] = value

    with pytest.raises(ValueError, match=match):
        VideoIndex(**kwargs)


@pytest.mark.parametrize(
    "timestamp_offset_ns",
    [
        True,
        np.bool_(True),  # noqa: FBT003
        1.5,
        "1",
        np.iinfo(np.int64).max + 1,
        np.uint64(np.iinfo(np.int64).max + 1),
    ],
)
def test_video_index_constructor_rejects_invalid_timestamp_offset(timestamp_offset_ns: object) -> None:
    """VideoIndex constructor and shift-copy API share offset validation."""
    kwargs: dict[str, Any] = {
        "offset": np.array([0], dtype=np.int64),
        "size": np.array([100], dtype=np.int64),
        "pts_ns": np.array([0], dtype=np.int64),
        "pts_stream": np.array([0], dtype=np.int64),
        "is_keyframe": np.array([True], dtype=np.bool_),
        "is_discard": np.array([False], dtype=np.bool_),
        "kf_pts_ns": np.array([0], dtype=np.int64),
        "kf_pts_stream": np.array([0], dtype=np.int64),
        "time_base": Fraction(1, 1_000_000_000),
        "timestamp_offset_ns": timestamp_offset_ns,
    }

    with pytest.raises(ValueError, match="timestamp_offset_ns"):
        VideoIndex(**kwargs)


def test_video_index_display_view_filters_discard_packets() -> None:
    """VideoIndex should expose a reusable display-frame view."""
    index = VideoIndex(
        offset=np.array([0, 10, 20], dtype=np.int64),
        size=np.array([100, 100, 100], dtype=np.int64),
        pts_ns=np.array([100, 200, 300], dtype=np.int64),
        pts_stream=np.array([10, 20, 30], dtype=np.int64),
        is_keyframe=np.array([True, False, False], dtype=np.bool_),
        is_discard=np.array([False, True, False], dtype=np.bool_),
        kf_pts_ns=np.array([100], dtype=np.int64),
        kf_pts_stream=np.array([10], dtype=np.int64),
        time_base=Fraction(1, 30),
    )

    display_mask_0 = index.display_mask
    display_pts_ns_0 = index.display_pts_ns
    display_pts_stream_0 = index.display_pts_stream

    np.testing.assert_array_equal(display_mask_0, np.array([True, False, True], dtype=np.bool_))
    np.testing.assert_array_equal(display_pts_ns_0, np.array([100, 300], dtype=np.int64))
    np.testing.assert_array_equal(display_pts_stream_0, np.array([10, 30], dtype=np.int64))
    assert not display_mask_0.flags.writeable
    assert not display_pts_ns_0.flags.writeable
    assert not display_pts_stream_0.flags.writeable

    assert index.display_mask is display_mask_0
    assert index.display_pts_ns is display_pts_ns_0
    assert index.display_pts_stream is display_pts_stream_0


def test_video_index_with_timestamp_offset_shifts_only_nanosecond_timeline() -> None:
    """A timestamp offset must preserve the native PTS axis used for decode."""
    index = VideoIndex(
        offset=np.array([0, 10, 20], dtype=np.int64),
        size=np.array([100, 100, 100], dtype=np.int64),
        pts_ns=np.array([100, 200, 300], dtype=np.int64),
        pts_stream=np.array([10, 20, 30], dtype=np.int64),
        is_keyframe=np.array([True, False, True], dtype=np.bool_),
        is_discard=np.array([False, True, False], dtype=np.bool_),
        kf_pts_ns=np.array([100, 300], dtype=np.int64),
        kf_pts_stream=np.array([10, 30], dtype=np.int64),
        time_base=Fraction(1, 1_000_000_000),
        timestamp_offset_ns=np.int32(0),
    )

    assert index.timestamp_offset_ns == 0
    assert type(index.timestamp_offset_ns) is int

    shifted = index.with_timestamp_offset(np.int32(-50))

    assert shifted.timestamp_offset_ns == -50
    assert type(shifted.timestamp_offset_ns) is int
    np.testing.assert_array_equal(shifted.pts_ns, np.array([50, 150, 250], dtype=np.int64))
    np.testing.assert_array_equal(shifted.kf_pts_ns, np.array([50, 250], dtype=np.int64))
    np.testing.assert_array_equal(shifted.display_pts_ns, np.array([50, 250], dtype=np.int64))
    np.testing.assert_array_equal(shifted.pts_stream, index.pts_stream)
    np.testing.assert_array_equal(shifted.kf_pts_stream, index.kf_pts_stream)
    assert shifted.time_base == index.time_base

    assert index.timestamp_offset_ns == 0
    np.testing.assert_array_equal(index.pts_ns, np.array([100, 200, 300], dtype=np.int64))
    assert index.with_timestamp_offset(0) is index


def test_video_index_rejects_reapplying_timestamp_offset() -> None:
    """Only a native index may receive a timestamp offset."""
    index = VideoIndex(
        offset=np.array([0], dtype=np.int64),
        size=np.array([100], dtype=np.int64),
        pts_ns=np.array([0], dtype=np.int64),
        pts_stream=np.array([0], dtype=np.int64),
        is_keyframe=np.array([True], dtype=np.bool_),
        is_discard=np.array([False], dtype=np.bool_),
        kf_pts_ns=np.array([0], dtype=np.int64),
        kf_pts_stream=np.array([0], dtype=np.int64),
        time_base=Fraction(1, 1_000_000_000),
    )

    shifted_index = index.with_timestamp_offset(1)

    with pytest.raises(ValueError, match="only be applied to a native VideoIndex"):
        shifted_index.with_timestamp_offset(1)


@pytest.mark.parametrize(
    ("pts_ns", "timestamp_offset_ns"),
    [
        ([np.iinfo(np.int64).max - 1, np.iinfo(np.int64).max], np.int64(1)),
        ([np.iinfo(np.int64).min, np.iinfo(np.int64).min + 1], np.int64(-1)),
    ],
)
def test_video_index_with_timestamp_offset_rejects_int64_overflow(
    pts_ns: list[int],
    timestamp_offset_ns: np.int64,
) -> None:
    """Timestamp shifting must not silently wrap an int64 timeline."""
    index = VideoIndex(
        offset=np.array([0, 10], dtype=np.int64),
        size=np.array([100, 100], dtype=np.int64),
        pts_ns=np.array(pts_ns, dtype=np.int64),
        pts_stream=np.array([10, 20], dtype=np.int64),
        is_keyframe=np.array([True, False], dtype=np.bool_),
        is_discard=np.array([False, False], dtype=np.bool_),
        kf_pts_ns=np.array([pts_ns[0]], dtype=np.int64),
        kf_pts_stream=np.array([10], dtype=np.int64),
        time_base=Fraction(1, 1_000_000_000),
    )

    with pytest.raises(ValueError, match="outside signed int64"):
        index.with_timestamp_offset(timestamp_offset_ns)


def test_video_index_does_not_mutate_caller_owned_arrays() -> None:
    """VideoIndex should keep caller-owned arrays writeable while exposing read-only views."""
    offset = np.array([0, 10, 20], dtype=np.int64)
    size = np.array([100, 100, 100], dtype=np.int64)
    pts_ns = np.array([100, 200, 300], dtype=np.int64)
    pts_stream = np.array([10, 20, 30], dtype=np.int64)
    is_keyframe = np.array([True, False, False], dtype=np.bool_)
    is_discard = np.array([False, True, False], dtype=np.bool_)
    kf_pts_ns = np.array([100], dtype=np.int64)
    kf_pts_stream = np.array([10], dtype=np.int64)

    index = VideoIndex(
        offset=offset,
        size=size,
        pts_ns=pts_ns,
        pts_stream=pts_stream,
        is_keyframe=is_keyframe,
        is_discard=is_discard,
        kf_pts_ns=kf_pts_ns,
        kf_pts_stream=kf_pts_stream,
        time_base=Fraction(1, 30),
    )

    assert offset.flags.writeable is True
    assert size.flags.writeable is True
    assert pts_ns.flags.writeable is True
    assert pts_stream.flags.writeable is True
    assert is_keyframe.flags.writeable is True
    assert is_discard.flags.writeable is True
    assert kf_pts_ns.flags.writeable is True
    assert kf_pts_stream.flags.writeable is True
    assert index.offset.flags.writeable is False
    assert index.size.flags.writeable is False
    assert index.pts_ns.flags.writeable is False
    assert index.pts_stream.flags.writeable is False
    assert index.is_keyframe.flags.writeable is False
    assert index.is_discard.flags.writeable is False
    assert index.kf_pts_ns.flags.writeable is False
    assert index.kf_pts_stream.flags.writeable is False
    assert index.offset is not offset
    assert index.size is not size
    assert index.pts_ns is not pts_ns
    assert index.pts_stream is not pts_stream
    assert index.is_keyframe is not is_keyframe
    assert index.is_discard is not is_discard
    assert index.kf_pts_ns is not kf_pts_ns
    assert index.kf_pts_stream is not kf_pts_stream
    assert np.shares_memory(index.offset, offset)
    assert np.shares_memory(index.size, size)
    assert np.shares_memory(index.pts_ns, pts_ns)
    assert np.shares_memory(index.pts_stream, pts_stream)
    assert np.shares_memory(index.is_keyframe, is_keyframe)
    assert np.shares_memory(index.is_discard, is_discard)
    assert np.shares_memory(index.kf_pts_ns, kf_pts_ns)
    assert np.shares_memory(index.kf_pts_stream, kf_pts_stream)


@pytest.mark.parametrize(("height", "width"), [(0, 1), (1, 0), (-1, 1), (1, -1)])
def test_video_metadata_raises_on_non_positive_dimensions(height: int, width: int) -> None:
    """VideoMetadata should reject zero or negative frame dimensions."""
    with pytest.raises(ValueError, match="must be > 0"):
        VideoMetadata(
            codec_name="h264",
            has_bframes=False,
            codec_profile="Main",
            container_format="mp4",
            height=height,
            width=width,
            avg_frame_rate=Fraction(30, 1),
            pix_fmt="yuv420p",
            bit_rate_bps=1_000,
        )
