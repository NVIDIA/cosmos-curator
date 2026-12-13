# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real MP4 frames and synthetic LiDAR sweeps share a reference grid."""

import io
from collections.abc import Iterator, Sequence
from contextlib import closing
from pathlib import Path
from typing import ClassVar

import attrs
import numpy as np
import pytest
from mcap.writer import Writer

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.contracts import Observation, Packet, TimeAxis
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.data.lidar import LidarData, LidarMetadata
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from cosmos_curator.sensors.group import SensorGroup
from cosmos_curator.sensors.sampling.grid import SamplingGrid
from cosmos_curator.sensors.sampling.lidar import LidarSweepSampler
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sensor import Sensor

_VIDEO = Path(__file__).parents[2] / "pipelines/video/data/test_clip_10s.mp4"
_AXIS = TimeAxis("sensor_timestamp_ns", "shared")


class _SweepDecoder:
    """Use a synthetic packet's payload as its sweep time, without a device protocol."""

    time_axes: ClassVar[dict[str, str]] = {_AXIS.field: _AXIS.clock}

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[LidarData]]:
        for packet in packets:
            timestamp = int(packet.data)
            times = np.array([timestamp], dtype=np.int64)
            sweep = LidarData(
                align_timestamps_ns=times,
                sensor_timestamps_ns=times,
                points_xyz=np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32) + packet.sequence,
                points_timestamps_ns=timestamp + np.array([0, 20], dtype=np.int64),
                metadata=LidarMetadata(motion_compensated=False, reference_frame="sensor"),
                clock=_AXIS.clock,
            )
            yield Observation(sweep, {_AXIS.field: timestamp})

    def batch(self, observations: Sequence[Observation[LidarData]], *, time_axis: TimeAxis) -> LidarData:
        assert time_axis == _AXIS
        sweeps = [observation.value for observation in observations]
        return LidarData(
            align_timestamps_ns=np.concatenate([sweep.align_timestamps_ns for sweep in sweeps]),
            sensor_timestamps_ns=np.concatenate([sweep.sensor_timestamps_ns for sweep in sweeps]),
            points_xyz=np.concatenate([sweep.points_xyz for sweep in sweeps]),
            points_timestamps_ns=np.concatenate([sweep.points_timestamps_ns for sweep in sweeps]),
            points_align_index=np.repeat(np.arange(len(sweeps), dtype=np.uint16), 2),
            metadata=sweeps[0].metadata,
            clock=time_axis.clock,
        )


@pytest.fixture
def camera_lidar_group() -> Iterator[tuple[SensorGroup, SamplingSpec]]:
    """Construct two sweeps and MP4 measurements in a declared shared clock."""
    first, gap = 1_000, 100
    references = np.array([first, first + gap // 10, first + gap], dtype=np.int64)
    window_ns = gap // 2
    spec = SamplingSpec(
        SamplingGrid(
            start_ns=first,
            exclusive_end_ns=first + 3 * window_ns,
            timestamps_ns=references,
            stride_ns=window_ns,
            duration_ns=window_ns,
        )
    )
    camera_axis = TimeAxis("eof_ns", _AXIS.clock)
    with io.BytesIO(_VIDEO.read_bytes()) as video_source, io.BytesIO() as mcap_source:
        video = index_video(video_source)
        eof_ns = np.empty(len(video.frame_index), dtype=np.int64)
        eof_ns[video.frame_index.pts_sort_order] = first + np.arange(len(eof_ns), dtype=np.int64) * gap // 10
        index = Mp4Index(
            attrs.evolve(video, frame_index=attrs.evolve(video.frame_index, eof_ns=eof_ns)),
            {"eof_ns": _AXIS.clock},
        )
        writer = Writer(mcap_source)
        writer.start()
        channel = writer.register_channel("/lidar", "test_sweep", schema_id=0)
        for row in range(2):
            timestamp = first + row * gap
            writer.add_message(channel, timestamp, str(timestamp).encode(), timestamp, sequence=row)
        writer.finish()
        mcap_source.seek(0)
        with Mp4Container(video_source, index=index) as mp4, McapContainer(mcap_source) as mcap:
            camera = Sensor(
                packets=mp4.packets(track_id=video.metadata.track_id),
                decoder=CpuVideoDecoder(),
                time_axis=camera_axis,
                sampler=NearestTimestampSampler(),
            )
            lidar = Sensor(
                packets=mcap.packets(channel_id=channel),
                decoder=_SweepDecoder(),
                time_axis=_AXIS,
                sampler=LidarSweepSampler(),
            )
            yield SensorGroup({"camera": camera, "lidar": lidar}), spec
        assert not video_source.closed
        assert not mcap_source.closed


def test_camera_lidar_group_reuses_whole_sweeps_across_windows(
    camera_lidar_group: tuple[SensorGroup, SamplingSpec],
) -> None:
    """Two camera references can share a sweep; empty windows and later sweeps still align."""
    group, spec = camera_lidar_group
    policies = {"camera": NearestTimestampPolicy(max_delta_ns=0), "lidar": NearestTimestampPolicy()}
    with closing(group.sample(spec, policies=policies)) as aligned:
        window_count = 0
        for frame, expected_rows in zip(aligned, ([0, 0], [], [1]), strict=True):
            window_count += 1
            camera_data, lidar_data = frame["camera"], frame["lidar"]
            assert isinstance(camera_data, CameraData)
            assert isinstance(lidar_data, LidarData)
            assert camera_data.clock == lidar_data.clock == _AXIS.clock
            np.testing.assert_array_equal(camera_data.sensor_timestamps_ns, frame.align_timestamps_ns)
            np.testing.assert_array_equal(lidar_data.align_timestamps_ns, frame.align_timestamps_ns)
            np.testing.assert_array_equal(lidar_data.sensor_timestamps_ns, [1_000 + row * 100 for row in expected_rows])
            for row, source_row in enumerate(expected_rows):
                selected = lidar_data.points_align_index == row
                np.testing.assert_array_equal(
                    lidar_data.points_timestamps_ns[selected], 1_000 + source_row * 100 + np.array([0, 20])
                )
                np.testing.assert_array_equal(
                    lidar_data.points_xyz[selected], np.array([[1, 2, 3], [4, 5, 6]]) + source_row
                )
            decoded_count = 0
            for reference, sensor_timestamp, pixels in camera_data.frames():
                assert reference == sensor_timestamp == frame.align_timestamps_ns[decoded_count]
                assert pixels.ndim == 3
                decoded_count += 1
            assert decoded_count == len(expected_rows)
        assert window_count == 3


def test_camera_lidar_group_attributes_tolerance_failure(
    camera_lidar_group: tuple[SensorGroup, SamplingSpec],
) -> None:
    """The group's error identifies LiDAR when its sweep cannot serve a camera reference."""
    group, spec = camera_lidar_group
    policies = {"camera": NearestTimestampPolicy(max_delta_ns=0), "lidar": NearestTimestampPolicy(max_delta_ns=1)}
    with closing(group.sample(spec, policies=policies)) as aligned, pytest.raises(AlignmentError) as caught:
        next(aligned)
    assert caught.value.sensor_id == "lidar"
    assert caught.value.reason == AlignmentFailureReason.TOLERANCE_EXCEEDED
