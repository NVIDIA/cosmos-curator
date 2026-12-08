# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Clock-aware selection uses mapped metadata before sampling or lazy decoding."""

from contextlib import closing

import numpy as np
import pytest

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sampling.camera import read_camera_windows
from cosmos_curator.sensors.sampling.ego_trajectory import EgoTrajectorySampler
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.containers.mcap.test_index import _build
from tests.cosmos_curator.sensors.decoders.test_cpu_video import _CountingSource, _reference_pixels
from tests.cosmos_curator.sensors.decoders.test_cpu_video import (
    video as video,  # noqa: PLC0414 -- shared pytest fixture.
)
from tests.cosmos_curator.sensors.helpers import make_sampling_grid, one_window_spec
from tests.cosmos_curator.sensors.test_sensor import _AXIS, _EPOCH, _SENSORS, _TIME_AXES, _recording


@pytest.mark.parametrize("indexed", [False, True])
def test_pose_reads_and_streaming_use_supported_mapped_positions(*, indexed: bool) -> None:
    """Bounded mapped views preserve original MCAP positions and native pose fields."""
    source, channels = _recording(indexed=indexed)
    index = _build(source, channels) if indexed else None
    mapping = ClockMap("session", "ptp", _EPOCH + np.array([20, 30]), np.array([100, 200]))
    with source, McapContainer(source, index=index) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=ProtobufDecoder(
                _SENSORS / "examples/egotrajectory_protobuf_mapping.yaml",
                time_axes=_TIME_AXES,
                data_type=EgoTrajectory,
            ),
            time_axis=_AXIS,
            clock_mapping=mapping,
            coverage="supported_interval",
            sampler=EgoTrajectorySampler(),
        )
        assert sensor.source_time_axis == _AXIS
        assert sensor.time_axis == TimeAxis("align_timestamps_ns", "ptp")
        assert (sensor.start_ns, sensor.end_ns) == (100, 200)
        np.testing.assert_array_equal(np.concatenate(list(sensor.stream_timestamps(1))), [100, 200])
        (batch,) = sensor.read(100, 201)
        np.testing.assert_array_equal(batch.align_timestamps_ns, [100, 200])
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, [100, 200])
        assert batch.clock == "ptp"
        np.testing.assert_array_equal(batch.positions_m[:, 0], [20, 30])
        with closing(sensor.iter_batches(1)) as batches:
            rows = list(batches)
        np.testing.assert_array_equal(np.concatenate([r.align_timestamps_ns for r in rows]), [100, 200])
        with pytest.raises(ValueError, match="clock mapping support"):
            list(sensor.read(99, 150))


@pytest.mark.parametrize("indexed", [False, True])
def test_nearest_sampling_uses_destination_distances(*, indexed: bool) -> None:
    """A clock slope change can make native nearest selection choose the wrong pose."""
    source, channels = _recording(indexed=indexed)
    index = _build(source, channels) if indexed else None
    mapping = ClockMap(
        "session",
        "ptp",
        _EPOCH + np.array([10, 20, 21, 30, 40]),
        np.array([1000, 1010, 1090, 1100, 1110]),
    )
    with source, McapContainer(source, index=index) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=ProtobufDecoder(
                _SENSORS / "examples/egotrajectory_protobuf_mapping.yaml",
                time_axes=_TIME_AXES,
                data_type=EgoTrajectory,
            ),
            time_axis=_AXIS,
            clock_mapping=mapping,
            sampler=EgoTrajectorySampler(),
        )
        (batch,) = sensor.sample(one_window_spec(1080, 1081), policy=NearestTimestampPolicy(max_delta_ns=20))
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, [1100])
        np.testing.assert_array_equal(batch.align_timestamps_ns, [1080])
        assert batch.clock == "ptp"


def test_mapped_camera_selects_lazily_without_rewriting_index_pts(video: tuple[bytes, Mp4Index]) -> None:
    """Relative PTS maps to common time; repeated frames remain lazy and share pixels."""
    data, original_index = video
    axis = TimeAxis("pts_ns", "front:pts")
    index = Mp4Index(original_index.video, {axis.field: axis.clock})
    native = index.timestamps_ns(axis)
    mapping = ClockMap("front:pts", "ptp", native[[0, -1]], native[[0, -1]] + _EPOCH)
    references = native[[15, 15, 17]] + _EPOCH + np.array([0, 1, 0])
    boundary = int(references[-1]) + 1
    spec = SamplingSpec(
        make_sampling_grid(
            timestamps_ns=np.append(references, boundary),
            stride_ns=boundary - int(references[0]),
            duration_ns=boundary - int(references[0]),
        )
    )
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        camera = Sensor(
            packets=container.packets(track_id=index.video.metadata.track_id),
            decoder=CpuVideoDecoder(),
            time_axis=axis,
            clock_mapping=mapping,
            sampler=NearestTimestampSampler(),
        )
        (batch,) = camera.sample(spec, policy=NearestTimestampPolicy(max_delta_ns=1))
        assert source.reads == []
        assert batch.clock == "ptp"
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, native[[15, 15, 17]] + _EPOCH)
        np.testing.assert_array_equal(index.timestamps_ns(axis), native)
        expected = _reference_pixels(data, {15, 17})
        with closing(batch.frames()) as frames:
            first = next(frames)
            second = next(frames)
            assert first[:2] == (references[0], native[15] + _EPOCH)
            assert second[:2] == (references[1], native[15] + _EPOCH)
            assert first[2] is second[2]
            np.testing.assert_array_equal(second[2], expected[15])
        assert source.reads
        edges = native[[15, 16, 18]] + _EPOCH
        with closing(
            read_camera_windows(camera, [(int(edges[0]), int(edges[1])), (int(edges[1]), int(edges[2]))])
        ) as windows:
            for batch, positions in zip(windows, ([15], [16, 17]), strict=True):
                assert batch.clock == "ptp"
                np.testing.assert_array_equal(batch.sensor_timestamps_ns, native[positions] + _EPOCH)
                with closing(batch.frames()) as decoded:
                    rows = list(decoded)
                assert [row[0] for row in rows] == (native[positions] + _EPOCH).tolist()


@pytest.mark.parametrize("coverage", ["supported_interval", "require_full"])
@pytest.mark.parametrize("window", [(99, 201), (100, 202)])
def test_mapped_camera_windows_reject_queries_outside_support(
    video: tuple[bytes, Mp4Index], coverage: str, window: tuple[int, int]
) -> None:
    """Shared decode windows enforce the same clock bounds as ordinary reads."""
    data, original_index = video
    axis = TimeAxis("pts_ns", "front:pts")
    index = Mp4Index(original_index.video, {axis.field: axis.clock})
    native = index.timestamps_ns(axis)
    mapping = ClockMap(axis.clock, "ptp", native[[0, -1]], np.array([100, 200], dtype=np.int64))
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        camera = Sensor(
            packets=container.packets(track_id=index.video.metadata.track_id),
            decoder=CpuVideoDecoder(),
            time_axis=axis,
            clock_mapping=mapping,
            coverage=coverage,
        )
        with pytest.raises(ValueError, match="Query exceeds clock mapping support"):
            list(camera.read(*window))
        with (
            closing(read_camera_windows(camera, [window])) as windows,
            pytest.raises(ValueError, match="Query exceeds clock mapping support"),
        ):
            next(windows)
        assert not source.reads


@pytest.mark.parametrize("masked", [False, True])
def test_camera_samples_an_additional_recorded_timeline(video: tuple[bytes, Mp4Index], *, masked: bool) -> None:
    """A split index's recorded times remain independent of rewritten MP4 PTS."""
    data, original = video
    axis = TimeAxis("source_timestamps_ns", "recording")
    times = _EPOCH + np.arange(len(original.observation_ids), dtype=np.int64) * 30_000_000
    expected_times = times.copy()
    decoder_times = np.empty_like(times)
    decoder_times[original.observation_ids] = times
    if masked:
        decoder_times = np.ma.array(decoder_times, mask=False)
    index = Mp4Index(original.video, {axis.field: axis.clock}, {axis.field: decoder_times})
    decoder_times[:] = 0
    times[:] = 0
    np.testing.assert_array_equal(index.timestamps_ns(axis), expected_times)
    assert not index.timestamps_ns(axis).flags.writeable
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        camera = Sensor(
            packets=container.packets(track_id=index.video.metadata.track_id),
            decoder=CpuVideoDecoder(),
            time_axis=axis,
            sampler=NearestTimestampSampler(),
        )
        (batch,) = camera.sample(
            one_window_spec(int(expected_times[15]), int(expected_times[15]) + 1),
            policy=NearestTimestampPolicy(max_delta_ns=0),
        )
        assert not source.reads
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, expected_times[[15]])
        assert batch.clock == axis.clock
        with closing(batch.frames()) as frames:
            (frame,) = frames
        assert frame[1] == expected_times[15]
        np.testing.assert_array_equal(frame[2], _reference_pixels(data, {15})[15])


def test_additional_camera_timeline_requires_every_frame_timestamp(video: tuple[bytes, Mp4Index]) -> None:
    """An incomplete selectable timeline fails before packet reads or video decoding."""
    _, original = video
    axis = TimeAxis("source_timestamps_ns", "recording")
    times = np.ma.array(np.arange(len(original.observation_ids), dtype=np.int64), mask=False)
    times.mask[0] = True

    with pytest.raises(ValueError, match="index has no complete source_timestamps_ns timeline"):
        Mp4Index(original.video, {axis.field: axis.clock}, {axis.field: times})


def test_mapping_source_clock_is_validated() -> None:
    """Selecting a field never authorizes a map from an unrelated clock."""
    source, channels = _recording(indexed=False)
    with source, McapContainer(source) as container, pytest.raises(ValueError, match="mapping source"):
        Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=ProtobufDecoder(
                _SENSORS / "examples/egotrajectory_protobuf_mapping.yaml",
                time_axes=_TIME_AXES,
                data_type=EgoTrajectory,
            ),
            time_axis=_AXIS,
            clock_mapping=ClockMap("wrong", "ptp", np.array([0, 1]), np.array([10, 11])),
        )


def test_mapping_induced_duplicates_preserve_rows_but_prevent_nearest_sampling() -> None:
    """Mapping keeps distinct observations even when rounded times coincide."""
    source, channels = _recording(indexed=False)
    with source, McapContainer(source) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=ProtobufDecoder(
                _SENSORS / "examples/egotrajectory_protobuf_mapping.yaml",
                time_axes=_TIME_AXES,
                data_type=EgoTrajectory,
            ),
            time_axis=_AXIS,
            clock_mapping=ClockMap("session", "ptp", _EPOCH + np.array([10, 40]), np.array([0, 1])),
            sampler=EgoTrajectorySampler(),
        )
        (batch,) = sensor.read(0, 2)
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, [0, 0, 1, 1])
        np.testing.assert_array_equal(batch.positions_m[:, 0], [10, 20, 30, 40])
        with closing(sensor.iter_batches(1)) as batches:
            assert [row.positions_m[0, 0] for row in batches] == [10, 20, 30, 40]
        with pytest.raises(ValueError, match="source_timestamps_ns must be strictly sorted"):
            list(sensor.sample(one_window_spec(0, 1), policy=NearestTimestampPolicy()))


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("operation", ["read", "sample", "iter_batches"])
def test_mapping_omissions_are_counted_per_traversal(operation: str, *, indexed: bool) -> None:
    """Cached indexed positions and repeated traversals report clock-coverage omissions consistently."""
    source, channels = _recording(indexed=indexed, times=(10, 20, 30))
    index = _build(source, channels) if indexed else None
    with source, McapContainer(source, index=index) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=ProtobufDecoder(
                _SENSORS / "examples/egotrajectory_protobuf_mapping.yaml",
                time_axes=_TIME_AXES,
                data_type=EgoTrajectory,
            ),
            time_axis=_AXIS,
            clock_mapping=ClockMap("session", "ptp", _EPOCH + np.array([10, 20]), np.array([100, 110])),
            coverage="supported_interval",
            sampler=EgoTrajectorySampler(),
        )
        assert sensor.start_ns == 100
        for _ in range(2):
            if operation == "iter_batches":
                batches = list(sensor.iter_batches(1))
            elif operation == "read":
                batches = list(sensor.read(100, 111))
            else:
                batches = list(sensor.sample(one_window_spec(105, 106), policy=NearestTimestampPolicy()))
            assert sum(len(b.sensor_timestamps_ns) for b in batches) == (1 if operation == "sample" else 2)
            assert sensor.omitted_observations == 1


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("operation", ["read", "sample", "iter_batches"])
def test_unmappable_measurements_fail_by_default(operation: str, *, indexed: bool) -> None:
    """A supported request must not silently hide other measurements outside clock support."""
    source, channels = _recording(indexed=indexed, times=(10, 20, 30))
    index = _build(source, channels) if indexed else None
    with source, McapContainer(source, index=index) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=ProtobufDecoder(
                _SENSORS / "examples/egotrajectory_protobuf_mapping.yaml",
                time_axes=_TIME_AXES,
                data_type=EgoTrajectory,
            ),
            time_axis=_AXIS,
            clock_mapping=ClockMap("session", "ptp", _EPOCH + np.array([10, 20]), np.array([100, 110])),
            sampler=EgoTrajectorySampler(),
        )
        if operation == "read":
            batches = sensor.read(100, 111)
        elif operation == "sample":
            batches = sensor.sample(one_window_spec(105, 106), policy=NearestTimestampPolicy())
        else:
            batches = sensor.iter_batches(10)
        with pytest.raises(ValueError, match="require_full"):
            list(batches)
        assert sensor.omitted_observations == 0


@pytest.mark.parametrize("indexed", [False, True])
def test_extrapolation_maps_all_measurements_without_omissions(*, indexed: bool) -> None:
    """Explicit edge extrapolation lets a complete recording pass the default coverage policy."""
    source, channels = _recording(indexed=indexed, times=(10, 20, 30, 40))
    index = _build(source, channels) if indexed else None
    with source, McapContainer(source, index=index) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=ProtobufDecoder(
                _SENSORS / "examples/egotrajectory_protobuf_mapping.yaml",
                time_axes=_TIME_AXES,
                data_type=EgoTrajectory,
            ),
            time_axis=_AXIS,
            clock_mapping=ClockMap(
                "session", "ptp", _EPOCH + np.array([20, 30]), np.array([100, 110]), max_extrapolation_ns=10
            ),
            sampler=EgoTrajectorySampler(),
        )
        (batch,) = sensor.read(90, 121)
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, [90, 100, 110, 120])
        np.testing.assert_array_equal(batch.align_timestamps_ns, [90, 100, 110, 120])
        with closing(sensor.iter_batches(2)) as batches:
            np.testing.assert_array_equal(
                np.concatenate([b.sensor_timestamps_ns for b in batches]), [90, 100, 110, 120]
            )
        (sampled,) = sensor.sample(one_window_spec(90, 91), policy=NearestTimestampPolicy(max_delta_ns=0))
        np.testing.assert_array_equal(sampled.sensor_timestamps_ns, [90])
        assert sensor.omitted_observations == 0
