# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source reads preserve recorded order; samplers enforce their search preconditions."""

import numpy as np
import pytest

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from tests.cosmos_curator.sensors.containers.mcap.test_index import _build
from tests.cosmos_curator.sensors.helpers import one_window_spec
from tests.cosmos_curator.sensors.test_sensor import _EPOCH, _recording, _sensor


@pytest.mark.parametrize("modality", ["imu", "egotrajectory"])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize(
    ("times", "log_times"),
    [((10, 20, 20, 30), None), ((30, 10, 20), None), ((30, 10, 20), (200, 100, 300))],
    ids=["duplicates", "reset", "divergent-log-times"],
)
@pytest.mark.parametrize(("start", "end"), [(0, 40), (15, 30)])
def test_source_reads_preserve_duplicate_and_decreasing_times(
    modality: str,
    times: tuple[int, ...],
    log_times: tuple[int, ...] | None,
    start: int,
    end: int,
    *,
    indexed: bool,
) -> None:
    """Filtering changes membership, while row order, values and identities stay intact."""
    source, channels = _recording(indexed=indexed, times=times, log_times=log_times)
    index = _build(source, channels) if indexed else None
    selected = [i for i, time in enumerate(times) if start <= time < end]
    expected = np.array([times[i] for i in selected], dtype=np.int64)
    with source, McapContainer(source, index=index) as container:
        sensor = _sensor(container, channels, modality)
        (batch,) = sensor.read(_EPOCH + start, _EPOCH + end)
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, _EPOCH + expected)
        np.testing.assert_array_equal(batch.align_timestamps_ns, _EPOCH + expected)
        np.testing.assert_array_equal(batch.host_timestamps_ns, _EPOCH + 500 + np.array(selected))
        values = batch.angular_velocity_rad_s if modality == "imu" else batch.positions_m
        np.testing.assert_array_equal(values[:, 0], expected)


@pytest.mark.parametrize("modality", ["gps", "egotrajectory"])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("times", [(10, 20, 20, 30), (30, 10, 20)], ids=["duplicates", "reset"])
def test_nearest_sampling_rejects_unordered_support(modality: str, times: tuple[int, ...], *, indexed: bool) -> None:
    """Representing a sequence does not authorize an ambiguous nearest-timestamp search."""
    source, channels = _recording(indexed=indexed, times=times)
    index = _build(source, channels) if indexed else None
    with source, McapContainer(source, index=index) as container:
        sensor = _sensor(container, channels, modality)
        with pytest.raises(ValueError, match="must be strictly sorted"):
            list(sensor.sample(one_window_spec(_EPOCH + 15, _EPOCH + 16), policy=NearestTimestampPolicy()))
