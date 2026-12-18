# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the public Foxglove encoders with the existing MCAP readers."""

import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from attrs import evolve
from foxglove_schemas_protobuf.LocationFix_pb2 import LocationFix
from foxglove_schemas_protobuf.PoseInFrame_pb2 import PoseInFrame
from google.protobuf.descriptor_pb2 import FileDescriptorSet
from google.protobuf.message import Message
from mcap.writer import Writer

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.encoders.foxglove_protobuf import (
    encode_location_fix_batch,
    encode_pose_in_frame_batch,
    protobuf_schema,
)

_EXAMPLES = Path(__file__).parents[4] / "cosmos_curator" / "sensors" / "examples"
_TIMESTAMPS_NS = (1_000_000_001, -1, 1_000_000_001)
_AXIS = TimeAxis("sensor_timestamp_ns", "sensor_clock")
_GNSS_FRAME = "gnss_antenna"
_WORLD_FRAME = "map"


def test_curator_encoders_do_not_load_foxglove_bindings() -> None:
    """Curator-only users can import the encoders without registering Foxglove schemas."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys

from cosmos_curator.sensors.encoders.curator_protobuf import encode_gps_batch
from cosmos_curator.sensors.encoders.foxglove_protobuf import encode_location_fix_batch

assert callable(encode_gps_batch) and callable(encode_location_fix_batch)
assert not any(name.startswith("foxglove_schemas_protobuf") for name in sys.modules)
""",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def gps() -> GpsData:
    """Provide valid ellipsoidal coordinates and a mix of satellite count validity."""
    return GpsData(
        clock=_AXIS.clock,
        sensor_timestamps_ns=np.array(_TIMESTAMPS_NS, dtype=np.int64),
        align_timestamps_ns=np.array([10, 20, 30], dtype=np.int64),
        latitude_deg=np.array([32.0, 90.0, -90.0]),
        longitude_deg=np.array([-122.0, 180.0, -180.0]),
        altitude_m=np.array([4.5, -13.23, 0.0]),
        position_valid=np.ones((3, 3), dtype=np.bool_),
        satellites_used=np.array([12, 14, 0], dtype=np.uint32),
        satellites_used_valid=np.array([True, False, True]),
    )


@pytest.fixture
def trajectory() -> EgoTrajectory:
    """Provide poses with distinct world and body names and a nonidentity rotation."""
    return EgoTrajectory(
        clock=_AXIS.clock,
        sensor_timestamps_ns=np.array(_TIMESTAMPS_NS, dtype=np.int64),
        align_timestamps_ns=np.array([40, 50, 60], dtype=np.int64),
        positions_m=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 0.0, 0.0]]),
        orientations_xyzw=np.array([[0.5, -0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]]),
        pose_valid=np.ones(3, dtype=np.bool_),
        frame=_WORLD_FRAME,
        body_frame="vehicle",
    )


def _round_trip[DataT: (GpsData, EgoTrajectory)](
    data_type: type[DataT],
    message_type: type[Message],
    payloads: Iterator[bytes],
    mapping: str,
) -> DataT:
    decoder = ProtobufDecoder(_EXAMPLES / mapping, data_type=data_type, time_axes=[_AXIS], frame=_WORLD_FRAME)
    schema = protobuf_schema(message_type)
    name, encoding, data = schema
    assert name == message_type.DESCRIPTOR.full_name
    assert encoding == "protobuf"
    seen: set[str] = set()
    for file in FileDescriptorSet.FromString(data).file:
        assert file.name not in seen
        assert set(file.dependency) <= seen
        seen.add(file.name)
    assert "google/protobuf/timestamp.proto" in seen
    if message_type is PoseInFrame:
        assert {"foxglove/Pose.proto", "foxglove/Vector3.proto", "foxglove/Quaternion.proto"} <= seen

    with BytesIO() as stream:
        writer = Writer(stream)
        writer.start()
        schema_id = writer.register_schema(*schema)
        channel_id = writer.register_channel("sensor", "protobuf", schema_id)
        for row, payload in enumerate(payloads):
            writer.add_message(channel_id, log_time=100 + row, publish_time=90 + row, data=payload)
        writer.finish()
        stream.seek(0)
        with McapContainer(stream) as container, closing(container.packets(channel_id=channel_id).scan()) as packets:
            observations = list(decoder.decode(packets))
    assert [obs.timestamps_ns["log_time_ns"] for obs in observations] == [100, 101, 102]
    assert [obs.timestamps_ns["publish_time_ns"] for obs in observations] == [90, 91, 92]
    decoded = decoder.batch(observations, time_axis=_AXIS)
    assert decoded.clock == _AXIS.clock
    np.testing.assert_array_equal(decoded.sensor_timestamps_ns, _TIMESTAMPS_NS)
    np.testing.assert_array_equal(decoded.align_timestamps_ns, _TIMESTAMPS_NS)
    return decoded


def test_location_fix_round_trip(gps: GpsData) -> None:
    """Read all fixes in source order and preserve GPS position and sensor time."""
    payloads = list(encode_location_fix_batch(gps, frame_id=_GNSS_FRAME))
    messages = [LocationFix.FromString(payload) for payload in payloads]
    assert [m.frame_id for m in messages] == [_GNSS_FRAME] * len(_TIMESTAMPS_NS)
    assert [(m.timestamp.seconds, m.timestamp.nanos) for m in messages] == [(1, 1), (-1, 999_999_999), (1, 1)]
    assert [[(m.key, m.value) for m in fix.metadata] for fix in messages] == [
        [("satellites_used", "12")],
        [],
        [("satellites_used", "0")],
    ]
    decoded = _round_trip(GpsData, LocationFix, iter(payloads), "foxglove_location_fix_protobuf_mapping.yaml")
    np.testing.assert_array_equal(decoded.latitude_deg, gps.latitude_deg)
    np.testing.assert_array_equal(decoded.longitude_deg, gps.longitude_deg)
    np.testing.assert_array_equal(decoded.altitude_m, gps.altitude_m)
    np.testing.assert_array_equal(decoded.position_valid, gps.position_valid)
    assert decoded.altitude_reference == "wgs84_ellipsoidal"


def test_pose_in_frame_round_trip(trajectory: EgoTrajectory) -> None:
    """Serialize unchanged coordinates in the declared parent frame."""
    payloads = list(encode_pose_in_frame_batch(trajectory))
    assert [PoseInFrame.FromString(payload).frame_id for payload in payloads] == [_WORLD_FRAME] * len(_TIMESTAMPS_NS)
    decoded = _round_trip(
        EgoTrajectory, PoseInFrame, iter(payloads), "foxglove_pose_in_frame_egotrajectory_mapping.yaml"
    )
    assert decoded.frame == _WORLD_FRAME
    np.testing.assert_array_equal(decoded.positions_m, trajectory.positions_m)
    np.testing.assert_array_equal(decoded.orientations_xyzw, trajectory.orientations_xyzw)
    np.testing.assert_array_equal(decoded.pose_valid, trajectory.pose_valid)


@pytest.mark.parametrize(
    "changes",
    [
        {"position_valid": np.array([[True] * 3, [True, True, False], [True] * 3])},
        {"latitude_deg": np.array([0.0, 91.0, 0.0])},
        {"longitude_deg": np.array([0.0, -181.0, 0.0])},
        {"altitude_m": np.array([0.0, np.nan, 0.0])},
    ],
)
def test_location_fix_rejects_unusable_batch_on_call(gps: GpsData, changes: dict[str, np.ndarray]) -> None:
    """An invalid later fix fails before the caller can consume any payloads."""
    with pytest.raises(ValueError, match="requires valid finite coordinates"):
        encode_location_fix_batch(evolve(gps, **changes), frame_id=_GNSS_FRAME)


def test_location_fix_requires_ellipsoidal_height_and_sensor_frame(gps: GpsData) -> None:
    """Callers identify the GPS sensor and convert mean sea level height upstream."""
    with pytest.raises(ValueError, match="requires WGS-84 ellipsoidal altitude"):
        encode_location_fix_batch(evolve(gps, altitude_reference="mean_sea_level"), frame_id=_GNSS_FRAME)
    with pytest.raises(ValueError, match="requires a nonempty sensor frame_id"):
        encode_location_fix_batch(gps, frame_id=" ")


def test_pose_in_frame_rejects_invalid_batch_on_call(trajectory: EgoTrajectory) -> None:
    """Avoid publishing an invalid placeholder as a valid pose."""
    positions = trajectory.positions_m.copy()
    positions[1] = 0.0
    invalid = evolve(trajectory, positions_m=positions, pose_valid=np.array([True, False, True]))
    with pytest.raises(ValueError, match="requires a valid pose in every row"):
        encode_pose_in_frame_batch(invalid)


def test_empty_batches_emit_no_payloads(gps: GpsData, trajectory: EgoTrajectory) -> None:
    """Return an empty stream without inventing an observation."""
    empty_times = np.array([], dtype=np.int64)
    empty_gps = evolve(
        gps,
        sensor_timestamps_ns=empty_times,
        align_timestamps_ns=empty_times,
        latitude_deg=gps.latitude_deg[:0],
        longitude_deg=gps.longitude_deg[:0],
        altitude_m=gps.altitude_m[:0],
        position_valid=gps.position_valid[:0],
        satellites_used=None,
        satellites_used_valid=None,
    )
    empty_trajectory = evolve(
        trajectory,
        sensor_timestamps_ns=empty_times,
        align_timestamps_ns=empty_times,
        positions_m=trajectory.positions_m[:0],
        orientations_xyzw=trajectory.orientations_xyzw[:0],
        pose_valid=trajectory.pose_valid[:0],
    )
    assert list(encode_location_fix_batch(empty_gps, frame_id=_GNSS_FRAME)) == []
    assert list(encode_pose_in_frame_batch(empty_trajectory)) == []
