# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Point windows preserve per-point times and coordinate reference times."""

import attrs
import numpy as np
import pytest

from cosmos_curator.sensors.data.lidar import LidarData, LidarMetadata
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.sensors.sampling.lidar import LidarSweepSampler, select_lidar_points
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy, NoSamplingPolicy
from tests.cosmos_curator.sensors.helpers import identity_mounting


def _source(*, compensated: bool = False) -> LidarData:
    """Include an empty middle row and interleaved points from two source sweeps."""
    return LidarData(
        align_timestamps_ns=np.array([90, 250, 450], dtype=np.int64),
        sensor_timestamps_ns=np.array([80, 240, 440], dtype=np.int64),
        points_xyz=np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]], dtype=np.float32),
        points_timestamps_ns=np.array([100, 200, 300, 400, 500], dtype=np.int64),
        points_intensity=np.array([10, 20, 30, 40, 50], dtype=np.float32),
        points_ring=np.array([1, 2, 3, 4, 5], dtype=np.uint16),
        points_return_index=np.array([0, 1, 0, 1, 0], dtype=np.uint8),
        points_reflectivity=np.array([11, 22, 33, 44, 55], dtype=np.uint16),
        points_ambient=np.array([12, 24, 36, 48, 60], dtype=np.uint16),
        points_validity=np.array([True, False, True, False, True], dtype=np.bool_),
        points_radial_velocity=np.array([-1, -2, -3, -4, -5], dtype=np.float32),
        points_sweep_index=np.array([7, 8, 7, 8, 8], dtype=np.uint16),
        points_align_index=np.array([0, 2, 0, 2, 2], dtype=np.uint16),
        metadata=LidarMetadata(motion_compensated=compensated, reference_frame="lidar" if compensated else "sensor"),
        clock="test_clock",
    )


@pytest.mark.parametrize("origin", [0, -1000, 1_700_000_000_123_456_789])
def test_half_open_selection_preserves_all_point_columns_and_row_membership(origin: int) -> None:
    """A sweep reference outside the interval must not exclude its in-window points."""
    source = _source()
    source = attrs.evolve(
        source,
        align_timestamps_ns=source.align_timestamps_ns + origin,
        sensor_timestamps_ns=source.sensor_timestamps_ns + origin,
        points_timestamps_ns=source.points_timestamps_ns + origin,
    )
    selected = select_lidar_points(source, origin + 200, origin + 500)
    np.testing.assert_array_equal(selected.points_timestamps_ns, np.array([200, 300, 400]) + origin)
    np.testing.assert_array_equal(selected.points_xyz[:, 0], [2, 3, 4])
    np.testing.assert_array_equal(selected.points_intensity, [20, 30, 40])
    np.testing.assert_array_equal(selected.points_ring, [2, 3, 4])
    np.testing.assert_array_equal(selected.points_return_index, [1, 0, 1])
    np.testing.assert_array_equal(selected.points_reflectivity, [22, 33, 44])
    np.testing.assert_array_equal(selected.points_ambient, [24, 36, 48])
    np.testing.assert_array_equal(selected.points_validity, [False, True, False])
    np.testing.assert_array_equal(selected.points_radial_velocity, [-2, -3, -4])
    np.testing.assert_array_equal(selected.points_sweep_index, [8, 7, 8])
    np.testing.assert_array_equal(selected.points_align_index, [1, 0, 1])
    np.testing.assert_array_equal(selected.align_timestamps_ns, np.array([90, 450]) + origin)
    np.testing.assert_array_equal(selected.sensor_timestamps_ns, np.array([80, 440]) + origin)
    assert selected.metadata is source.metadata
    np.testing.assert_array_equal(source.points_align_index, [0, 2, 0, 2, 2])


def test_adjacent_windows_partition_points_without_redefining_sweep_identity() -> None:
    """A boundary point belongs only to the right window, and one sweep may span both."""
    source = _source()
    left = select_lidar_points(source, 100, 300)
    right = select_lidar_points(source, 300, 600)
    np.testing.assert_array_equal(left.points_timestamps_ns, [100, 200])
    np.testing.assert_array_equal(right.points_timestamps_ns, [300, 400, 500])
    np.testing.assert_array_equal(left.points_sweep_index, [7, 8])
    np.testing.assert_array_equal(right.points_sweep_index, [7, 8, 8])
    np.testing.assert_array_equal(left.align_timestamps_ns, [90, 450])
    np.testing.assert_array_equal(right.align_timestamps_ns, [90, 450])


def test_selection_and_sampling_retain_extrinsics_without_transforming_points() -> None:
    """A retained mounting describes the original points after either selection operation."""
    mounting = identity_mounting("lidar")
    source = attrs.evolve(_source(), extrinsics=mounting)
    selected = select_lidar_points(source, 100, 300)
    sampled = LidarSweepSampler().sample(source, np.array([80], dtype=np.int64), policy=NearestTimestampPolicy())
    assert selected.extrinsics is sampled.extrinsics is mounting
    np.testing.assert_array_equal(selected.points_xyz, source.points_xyz[[0, 1]])
    np.testing.assert_array_equal(sampled.points_xyz, source.points_xyz[[0, 2]])


def test_compensated_points_keep_their_original_coordinate_reference_time() -> None:
    """Clipping must not relabel compensated coordinates as a pose at the first surviving point."""
    source = _source(compensated=True)
    selected = select_lidar_points(source, 300, 400)
    np.testing.assert_array_equal(selected.align_timestamps_ns, [90])
    np.testing.assert_array_equal(selected.sensor_timestamps_ns, [80])
    np.testing.assert_array_equal(selected.points_timestamps_ns, [300])
    np.testing.assert_array_equal(selected.points_xyz, [[3, 0, 0]])
    np.testing.assert_array_equal(selected.points_align_index, [0])
    assert selected.metadata is source.metadata
    assert selected.metadata.motion_compensated is True


@pytest.mark.parametrize(("start", "end"), [(200, 200), (201, 299), (600, 700)])
def test_empty_selection_drops_rows_and_preserves_typed_optional_columns(start: int, end: int) -> None:
    """Empty windows have no source rows but keep the populated schema."""
    source = _source()
    selected = select_lidar_points(source, start, end)
    assert selected.align_timestamps_ns.shape == (0,)
    assert selected.sensor_timestamps_ns.shape == (0,)
    assert selected.points_xyz.shape == (0, 3)
    for field in attrs.fields(LidarData):
        if field.name.startswith("points_"):
            values = getattr(selected, field.name)
            assert values.shape[0] == 0
            assert values.dtype == getattr(source, field.name).dtype
            assert values.flags.writeable is False


def test_single_row_without_membership_or_optional_columns_can_be_clipped() -> None:
    """One row is unambiguous; absent optional columns stay absent."""
    source = LidarData(
        align_timestamps_ns=np.array([50], dtype=np.int64),
        sensor_timestamps_ns=np.array([40], dtype=np.int64),
        points_xyz=np.array([[1, 0, 0], [2, 0, 0]], dtype=np.float32),
        points_timestamps_ns=np.array([100, 200], dtype=np.int64),
        metadata=LidarMetadata(motion_compensated=False, reference_frame="sensor"),
        clock="test_clock",
    )
    selected = select_lidar_points(source, 150, 250)
    np.testing.assert_array_equal(selected.align_timestamps_ns, [50])
    np.testing.assert_array_equal(selected.sensor_timestamps_ns, [40])
    np.testing.assert_array_equal(selected.points_xyz, [[2, 0, 0]])
    assert selected.points_align_index is None
    assert selected.points_sweep_index is None
    assert selected.points_intensity is None
    assert selected.points_ring is None
    empty = select_lidar_points(source, 300, 400)
    assert len(empty.align_timestamps_ns) == 0
    assert empty.points_align_index is None
    assert empty.points_intensity is None


def test_multirow_batch_requires_explicit_point_membership() -> None:
    """Timestamp proximity cannot establish which reference frame owns a point."""
    source = attrs.evolve(_source(), points_align_index=None)
    with pytest.raises(ValueError, match="requires points_align_index"):
        select_lidar_points(source, 200, 500)


@pytest.mark.parametrize("include_membership", [True, False])
def test_empty_source_can_be_selected_again(*, include_membership: bool) -> None:
    """Repeated filtering of an empty batch remains well-defined."""
    source = select_lidar_points(_source(), 600, 700)
    if not include_membership:
        source = attrs.evolve(source, points_align_index=None)
    selected = select_lidar_points(source, 100, 200)
    assert len(selected.align_timestamps_ns) == len(selected.points_xyz) == 0
    assert selected.points_sweep_index is not None
    assert (selected.points_align_index is not None) is include_membership
    assert selected.metadata is source.metadata


def test_reversed_bounds_are_rejected() -> None:
    """The public selector uses the shared interval validation."""
    with pytest.raises(ValueError, match="exclusive_end_ns"):
        select_lidar_points(_source(), 500, 200)


def test_nearest_sampling_reuses_whole_sweeps_without_changing_point_times() -> None:
    """Repeated references duplicate complete point sets and retain all source columns."""
    source = _source()
    references = np.array([95, 100, 250, 440], dtype=np.int64)
    selected = LidarSweepSampler().sample(source, references, policy=NearestTimestampPolicy())
    np.testing.assert_array_equal(selected.align_timestamps_ns, references)
    np.testing.assert_array_equal(selected.sensor_timestamps_ns, [80, 80, 240, 440])
    np.testing.assert_array_equal(selected.points_timestamps_ns, [100, 100, 200, 300, 300, 400, 500])
    np.testing.assert_array_equal(selected.points_align_index, [0, 1, 3, 0, 1, 3, 3])
    np.testing.assert_array_equal(selected.points_sweep_index, [7, 7, 8, 7, 7, 8, 8])
    assert selected.metadata is source.metadata
    for output_row, source_row in enumerate([0, 0, 1, 2]):
        for field in attrs.fields(LidarData):
            if field.name.startswith("points_") and field.name != "points_align_index":
                expected = getattr(source, field.name)[source.points_align_index == source_row]
                actual = getattr(selected, field.name)[selected.points_align_index == output_row]
                np.testing.assert_array_equal(actual, expected)
                assert actual.dtype == expected.dtype
    references[0] = 94
    assert selected.align_timestamps_ns[0] == 95
    np.testing.assert_array_equal(source.points_align_index, [0, 2, 0, 2, 2])


def test_nearest_sampling_midpoint_tie_chooses_earlier_sweep_and_accepts_exact_tolerance() -> None:
    """Tolerance measures row time, without clipping the chosen cloud around the reference."""
    selected = LidarSweepSampler().sample(
        _source(), np.array([160], dtype=np.int64), policy=NearestTimestampPolicy(max_delta_ns=80)
    )
    np.testing.assert_array_equal(selected.sensor_timestamps_ns, [80])
    np.testing.assert_array_equal(selected.points_timestamps_ns, [100, 300])


def test_nearest_sampling_tolerance_failure_is_an_alignment_error() -> None:
    """An unavailable association can be attributed by SensorGroup without hiding code defects."""
    references = np.array([160], dtype=np.int64)
    with pytest.raises(AlignmentError) as caught:
        LidarSweepSampler().sample(_source(), references, policy=NearestTimestampPolicy(max_delta_ns=79))
    assert caught.value.reason == AlignmentFailureReason.TOLERANCE_EXCEEDED
    np.testing.assert_array_equal(caught.value.align_timestamps_ns, references)


def test_nearest_sampling_ignores_the_previous_alignment_grid() -> None:
    """Measurement time selects the empty middle sweep instead of the earlier point set."""
    selected = LidarSweepSampler().sample(
        _source(), np.array([165], dtype=np.int64), policy=NearestTimestampPolicy(max_delta_ns=75)
    )
    np.testing.assert_array_equal(selected.sensor_timestamps_ns, [240])
    np.testing.assert_array_equal(selected.align_timestamps_ns, [165])
    assert len(selected.points_xyz) == 0


def test_nearest_sampling_missing_source_is_an_alignment_error() -> None:
    """No sweep differs from a recorded sweep that happens to contain zero points."""
    source = select_lidar_points(_source(), 600, 700)
    with pytest.raises(AlignmentError) as caught:
        LidarSweepSampler().sample(source, np.array([100], dtype=np.int64), policy=NearestTimestampPolicy())
    assert caught.value.reason == AlignmentFailureReason.EMPTY_BATCH


def test_nearest_sampling_empty_reference_window_keeps_typed_empty_columns() -> None:
    """An empty shared-grid window requires no fabricated source sweep."""
    source = select_lidar_points(_source(), 600, 700)
    selected = LidarSweepSampler().sample(source, np.empty(0, dtype=np.int64), policy=NearestTimestampPolicy())
    assert len(selected.align_timestamps_ns) == len(selected.sensor_timestamps_ns) == 0
    assert selected.points_xyz.shape == (0, 3)
    assert selected.points_intensity.shape == (0,)
    assert selected.points_align_index.dtype == np.uint16
    assert selected.points_align_index.shape == (0,)


def test_nearest_sampling_can_expand_an_implicit_single_row() -> None:
    """An unambiguous single-row input acquires explicit output membership when reused."""
    source = attrs.evolve(
        _source(),
        align_timestamps_ns=np.array([90], dtype=np.int64),
        sensor_timestamps_ns=np.array([80], dtype=np.int64),
        points_align_index=None,
    )
    selected = LidarSweepSampler().sample(source, np.array([90, 100], dtype=np.int64), policy=NearestTimestampPolicy())
    np.testing.assert_array_equal(selected.points_xyz[:, 0], [1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    np.testing.assert_array_equal(selected.points_align_index, [0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    assert selected.points_align_index.dtype == np.uint16


def test_nearest_sampling_rejects_ambiguous_membership() -> None:
    """The sampler cannot guess which coordinate reference owns each point."""
    with pytest.raises(ValueError, match="requires points_align_index"):
        LidarSweepSampler().sample(
            attrs.evolve(_source(), points_align_index=None),
            np.array([100], dtype=np.int64),
            policy=NearestTimestampPolicy(),
        )


def test_nearest_sampling_rejects_compensated_coordinates() -> None:
    """Changing the reference label on compensated coordinates would claim a different pose."""
    with pytest.raises(ValueError, match="requires uncompensated points"):
        LidarSweepSampler().sample(
            _source(compensated=True), np.array([100], dtype=np.int64), policy=NearestTimestampPolicy()
        )


def test_nearest_sampling_checks_policy_and_reference_timeline() -> None:
    """Only explicit nearest policy and strictly increasing int64 references are supported."""
    sampler = LidarSweepSampler()
    assert sampler.supports(NearestTimestampPolicy())
    assert not sampler.supports(NoSamplingPolicy())
    with pytest.raises(TypeError, match="NearestTimestampPolicy"):
        sampler.sample(_source(), np.array([100], dtype=np.int64), policy=NoSamplingPolicy())
    with pytest.raises(ValueError, match="no duplicates"):
        sampler.sample(_source(), np.array([100, 100], dtype=np.int64), policy=NearestTimestampPolicy())


@pytest.mark.parametrize("count", [65536, 65537])
def test_nearest_sampling_checks_uint16_row_limit(count: int) -> None:
    """The final representable output row is valid; another row must never wrap."""
    source = attrs.evolve(
        select_lidar_points(_source(), 600, 700),
        align_timestamps_ns=np.array([90], dtype=np.int64),
        sensor_timestamps_ns=np.array([80], dtype=np.int64),
    )
    references = np.arange(count, dtype=np.int64)
    if count == 65537:
        with pytest.raises(ValueError, match="points_align_index is uint16"):
            LidarSweepSampler().sample(source, references, policy=NearestTimestampPolicy())
    else:
        selected = LidarSweepSampler().sample(source, references, policy=NearestTimestampPolicy())
        assert len(selected.align_timestamps_ns) == count
        assert len(selected.points_xyz) == 0
