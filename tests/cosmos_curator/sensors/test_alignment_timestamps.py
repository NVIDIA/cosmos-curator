# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve supplied alignment grids and sample on measurement times."""

from contextlib import closing

import numpy as np
import pytest
import yaml

from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.clock_mapping import map_batch_clock
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sampling.ego_trajectory import EgoTrajectorySampler
from cosmos_curator.sensors.sampling.gps import GpsSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.helpers import one_window_spec
from tests.cosmos_curator.sensors.sampling.test_ego_trajectory import _source_trajectory
from tests.cosmos_curator.sensors.test_sensor import _AXIS, _EPOCH, _SENSORS, _recording

_ALIGN_AXIS = TimeAxis("align_timestamp_ns", _AXIS.clock)


def _decoder(
    name: str, data_type: type, *, explicit_alignment: bool = True, axes: list[TimeAxis] | None = None
) -> ProtobufDecoder:
    mapping = yaml.safe_load((_SENSORS / f"examples/{name}_protobuf_mapping.yaml").read_text())
    if explicit_alignment:
        mapping["fields"]["align_timestamp_ns"] = {"from": "$mcap.logtime", "type": "timestamp", "unit": "ns"}
    return ProtobufDecoder(
        mapping,
        data_type=data_type,
        time_axes=axes if axes is not None else [_AXIS, _ALIGN_AXIS, TimeAxis("log_time_ns", _AXIS.clock)],
    )


@pytest.mark.parametrize(("name", "data_type"), [("gps", GpsData), ("imu", ImuData), ("egotrajectory", EgoTrajectory)])
@pytest.mark.parametrize("explicit_alignment", [False, True])
def test_batch_preserves_supplied_alignment_or_defaults_to_sensor(
    name: str, data_type: type, *, explicit_alignment: bool
) -> None:
    """Explicit alignment survives batching; omitted alignment defaults once in the mapper."""
    decoder = _decoder(name, data_type, explicit_alignment=explicit_alignment)
    source, channels = _recording(indexed=False, times=(100, 200))
    with (
        source,
        McapContainer(source) as container,
        closing(container.packets(channel_id=channels[name]).scan()) as packets,
    ):
        observations = list(decoder.decode(packets))
    batch = decoder.batch(observations, time_axis=_AXIS)
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, _EPOCH + np.array([100, 200]))
    np.testing.assert_array_equal(
        batch.align_timestamps_ns,
        _EPOCH + np.array([1000, 1001] if explicit_alignment else [100, 200]),
    )
    assert batch.clock == _AXIS.clock


@pytest.mark.parametrize(
    "axes",
    [[_AXIS], [_ALIGN_AXIS], [_AXIS, TimeAxis("align_timestamp_ns", "other_clock")]],
)
def test_explicit_alignment_requires_matching_clock_declarations(axes: list[TimeAxis]) -> None:
    """A batch cannot infer or combine the clocks of its timestamp fields."""
    decoder = _decoder("egotrajectory", EgoTrajectory, axes=axes)
    source, channels = _recording(indexed=False)
    with (
        source,
        McapContainer(source) as container,
        closing(container.packets(channel_id=channels["egotrajectory"]).scan()) as packets,
    ):
        observations = list(decoder.decode(packets))
    with pytest.raises(ValueError, match="clock"):
        decoder.batch(observations, time_axis=axes[0])


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
def test_reads_preserve_alignment_but_sampling_uses_sensor_times(*, indexed: bool, mapped: bool) -> None:
    """Indexing and mapping preserve the read grid without using it for nearest sampling."""
    decoder = _decoder("egotrajectory", EgoTrajectory)
    source, channels = _recording(indexed=indexed, times=(100, 200))
    index = build_mcap_index(source, decoders={channels["egotrajectory"]: decoder}) if indexed else None
    mapping = ClockMap(_AXIS.clock, "common", _EPOCH + np.array([0, 2000]), np.array([0, 4000])) if mapped else None
    with source, McapContainer(source, index=index) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=decoder,
            time_axis=_ALIGN_AXIS,
            clock_mapping=mapping,
            sampler=EgoTrajectorySampler(),
        )
        start, end = (2000, 2003) if mapped else (_EPOCH + 1000, _EPOCH + 1002)
        (read,) = sensor.read(start, end)
        np.testing.assert_array_equal(
            read.align_timestamps_ns, [2000, 2002] if mapped else _EPOCH + np.array([1000, 1001])
        )
        np.testing.assert_array_equal(
            read.sensor_timestamps_ns, [200, 400] if mapped else _EPOCH + np.array([100, 200])
        )
        requested = 380 if mapped else _EPOCH + 190
        (sampled,) = sensor.sample(
            one_window_spec(requested, requested + 1), policy=NearestTimestampPolicy(max_delta_ns=20)
        )
        np.testing.assert_array_equal(sampled.sensor_timestamps_ns, [400 if mapped else _EPOCH + 200])
        np.testing.assert_array_equal(sampled.align_timestamps_ns, [requested])
        np.testing.assert_array_equal(sampled.positions_m[:, 0], [200])


def test_clock_mapping_preserves_distinct_timestamp_fields() -> None:
    """One mapping converts both fields without erasing their distinct event times."""
    source = _source_trajectory()
    mapping = ClockMap(source.clock, "common", np.array([0, 2000]), np.array([100, 4100]))
    mapped = map_batch_clock(source, mapping, source_time_axis=TimeAxis("sensor_timestamp_ns", source.clock))
    np.testing.assert_array_equal(mapped.align_timestamps_ns, mapping.map(source.align_timestamps_ns))
    np.testing.assert_array_equal(mapped.sensor_timestamps_ns, mapping.map(source.sensor_timestamps_ns))
    assert mapped.clock == "common"
    assert np.shares_memory(mapped.positions_m, source.positions_m)


def test_indexed_sampling_uses_measurement_coverage_after_read_axis_lookup() -> None:
    """Reading axis bounds must not cache different row positions for sampling."""
    decoder = _decoder("egotrajectory", EgoTrajectory)
    source, channels = _recording(indexed=True, times=(100, 200))
    index = build_mcap_index(source, decoders={channels["egotrajectory"]: decoder})
    mapping = ClockMap(_AXIS.clock, "common", _EPOCH + np.array([150, 2000]), np.array([0, 1850]))
    with source, McapContainer(source, index=index) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=channels["egotrajectory"]),
            decoder=decoder,
            time_axis=_ALIGN_AXIS,
            clock_mapping=mapping,
            coverage="supported_interval",
            sampler=EgoTrajectorySampler(),
        )
        assert sensor.start_ns == 850
        (sampled,) = sensor.sample(one_window_spec(40, 41), policy=NearestTimestampPolicy(max_delta_ns=10))
        np.testing.assert_array_equal(sampled.sensor_timestamps_ns, [50])
        np.testing.assert_array_equal(sampled.positions_m[:, 0], [200])


@pytest.mark.parametrize(("name", "data_type"), [("gps", GpsData), ("egotrajectory", EgoTrajectory)])
@pytest.mark.parametrize("indexed", [False, True])
def test_mapped_sampling_does_not_require_previous_alignment_coverage(
    name: str, data_type: type, *, indexed: bool
) -> None:
    """Sampling replaces alignment times; reads still preserve and map both fields."""
    decoder = _decoder(name, data_type)
    source, channels = _recording(indexed=indexed, times=(150, 160))
    index = build_mcap_index(source, decoders={channels[name]: decoder}) if indexed else None
    mapping = ClockMap(_AXIS.clock, "common", _EPOCH + np.array([100, 200]), np.array([0, 100]))
    with source, McapContainer(source, index=index) as container:
        packets = container.packets(channel_id=channels[name])
        sensor = Sensor(
            packets=packets,
            decoder=decoder,
            time_axis=_AXIS,
            clock_mapping=mapping,
            sampler=GpsSampler() if name == "gps" else EgoTrajectorySampler(),
        )
        (sampled,) = sensor.sample(one_window_spec(54, 55), policy=NearestTimestampPolicy(max_delta_ns=5))
        np.testing.assert_array_equal(sampled.sensor_timestamps_ns, [50])
        np.testing.assert_array_equal(sampled.align_timestamps_ns, [54])
        assert sampled.clock == "common"
        with pytest.raises(ValueError, match="clock support"):
            list(sensor.read(50, 51))
        native = Sensor(packets=packets, decoder=decoder, time_axis=_AXIS)
        (unchanged,) = native.read(_EPOCH + 150, _EPOCH + 151)
        np.testing.assert_array_equal(unchanged.sensor_timestamps_ns, [_EPOCH + 150])
        np.testing.assert_array_equal(unchanged.align_timestamps_ns, [_EPOCH + 1000])
