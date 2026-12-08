# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve recorded timestamp sequences; validate order at sampling boundaries."""

import numpy as np
import pytest

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.sampling.ego_trajectory import EgoTrajectorySampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.helpers import one_window_spec
from tests.cosmos_curator.sensors.test_alignment_timestamps import _decoder
from tests.cosmos_curator.sensors.test_sensor import _AXIS, _EPOCH, _recording


@pytest.mark.parametrize(("name", "data_type"), [("gps", GpsData), ("imu", ImuData), ("egotrajectory", EgoTrajectory)])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("batch_size", [2, 10])
def test_batches_preserve_independent_timestamp_order(
    name: str, data_type: type, batch_size: int, *, indexed: bool, mapped: bool
) -> None:
    """Both fields retain duplicate and decreasing values inside and across bounded batches."""
    times, alignment = (100, 100, 50, 200), (300, 250, 250, 400)
    source, channels = _recording(indexed=indexed, times=times, log_times=alignment)
    decoder = _decoder(name, data_type)
    index = build_mcap_index(source, decoders={channels[name]: decoder}) if indexed else None
    mapping = ClockMap(_AXIS.clock, "common", _EPOCH + np.array([0, 500]), np.array([1000, 1500])) if mapped else None
    with source, McapContainer(source, index=index) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels[name]),
            decoder=decoder,
            time_axis=_AXIS,
            clock_mapping=mapping,
        )
        batches = list(sensor.iter_batches(batch_size))
        assert [len(batch.sensor_timestamps_ns) for batch in batches] == ([2, 2] if batch_size == 2 else [4])
        offset = 1000 if mapped else _EPOCH
        np.testing.assert_array_equal(
            np.concatenate([b.sensor_timestamps_ns for b in batches]), offset + np.array(times)
        )
        np.testing.assert_array_equal(
            np.concatenate([b.align_timestamps_ns for b in batches]), offset + np.array(alignment)
        )
        values = {"gps": "altitude_m", "imu": "angular_velocity_rad_s", "egotrajectory": "positions_m"}
        measurements = np.concatenate([getattr(b, values[name]) for b in batches])
        np.testing.assert_array_equal(measurements if name == "gps" else measurements[:, 0], times)
        (read,) = sensor.read(offset, offset + 501)
        np.testing.assert_array_equal(read.sensor_timestamps_ns, offset + np.array(times))
        np.testing.assert_array_equal(read.align_timestamps_ns, offset + np.array(alignment))


@pytest.mark.parametrize("indexed", [False, True])
def test_nearest_sampling_rejects_decreasing_measurement_times(*, indexed: bool) -> None:
    """A representable recording can still violate a search operation's preconditions."""
    source, channels = _recording(indexed=indexed, times=(100, 50, 200))
    decoder = _decoder("egotrajectory", EgoTrajectory)
    index = build_mcap_index(source, decoders={channels["egotrajectory"]: decoder}) if indexed else None
    with source, McapContainer(source, index=index) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=decoder,
            time_axis=_AXIS,
            sampler=EgoTrajectorySampler(),
        )
        with pytest.raises(ValueError, match="must be strictly sorted"):
            list(sensor.sample(one_window_spec(_EPOCH + 100, _EPOCH + 101), policy=NearestTimestampPolicy()))
