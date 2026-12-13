# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise EDIE and its sensorlib adapter using synthetic OEM7 packets."""

from novatel_edie import calculate_crc
from novatel_edie.oem import Decoder

from cosmos_curator.sensors.contracts import Packet, StreamMetadata, TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EnuOrigin
from cosmos_curator.sensors.data.novatel import (
    NovatelBestposData,
    NovatelInspvaxData,
    NovatelRawimusxData,
    NovatelTimeData,
)
from cosmos_curator.sensors.decoders.novatel import NovatelEdieDecoder, NovatelImuDecoder, NovatelTrajectoryDecoder

# Synthetic OEM7 packets with fixed CRCs; no recording-container framing.
_BESTPOS = bytes.fromhex(
    "aa4413482a00d90840e2010000000000100000000000000000c042400000000000905ec000000000000039400000f4c1"
    "3d0000000000003e0000803e0000003f410042000000a03f00002040110d0b07ffa1b2c355c15952"
)
_RAWIMUSX = bytes.fromhex(
    "aa441328b605d90840e201000329d808541c070e68021e41ffffffff00000080ffffff7ff3ffffff11000000edffffff17000000e87b1abd"
)
_INSPVAX = bytes.fromhex(
    "aa44121cb90500007e0000000000d90840e20100000000000000000003000000350000001f85eb51b8b642406688635d"
    "dc8a5ec000000000000029400000f2c1000000000000f83f00000000000000c09a9999999999b93f000000000000e03f"
    "333333333333d3bfcdcccccccccc56400ad7233c0ad7a33c8fc2f53c0ad7233dcdcc4c3d8fc2753d295c8f3d0ad7a33d"
    "ec51b83d030000000000f7980b0c"
)
_TIME = bytes.fromhex(
    "aa44121c650000002c00000000b4d90840e2010000000000000000000000000095d626e80b2e21be95d626e80b2e013e"
    "06970800000032c0e70700000604000190b1000001000000977db7b7"
)


def _check_imu_adapter(batch: NovatelRawimusxData, axis: TimeAxis, metadata: StreamMetadata) -> None:
    """Exercise explicit qualification and the generic IMU adapter on synthetic counts."""
    assert batch.z_accel_count[0] == -2147483648
    quality = batch.imu_validity()
    assert not quality.linear_acceleration_valid.any()
    unencrypted = bytearray(_RAWIMUSX)
    unencrypted[12] = 0
    unencrypted[-4:] = calculate_crc(bytes(unencrypted[:-4])).to_bytes(4, "little")
    imu_adapter = NovatelImuDecoder(axes_frame="imu", time_axes=[axis])
    imu_observations = list(imu_adapter.decode(iter([Packet(bytes(unencrypted), metadata, {}, 0)])))
    scaled = imu_adapter.batch(imu_observations, time_axis=axis)
    assert scaled.axes_frame == "imu"
    assert scaled.measurement_origin is None
    assert scaled.linear_acceleration_m_s2.shape == (1, 3)
    assert scaled.sensor_timestamps_ns[0] == 2264 * 604800 * 10**9 + 491674013699000


def main() -> None:
    """Load native libraries, parse both header formats, and check four message definitions."""
    assert calculate_crc(b"123456789") == 0x2DFD2D88
    decoder = Decoder()
    gps = decoder.decode(_BESTPOS)
    assert gps.header.message_id == 42
    assert (gps.header.week, gps.header.milliseconds) == (2265, 123456)
    assert (gps.latitude, gps.longitude, gps.orthometric_height) == (37.5, -122.25, 25.0)

    imu = decoder.decode(_RAWIMUSX)
    assert imu.header.message_id == 1462
    assert (imu.gps_week, imu.gps_seconds) == (2264, 491674.013699)
    assert (imu.accel_z, imu.accel_y, imu.imu_status) == (-2147483648, 2147483647, 0xFFFFFFFF)

    pose = decoder.decode(_INSPVAX)
    assert pose.header.message_id == 1465
    assert (pose.latitude, pose.longitude, pose.azimuth) == (37.4275, -122.1697, 91.2)

    time = decoder.decode(_TIME)
    assert time.header.message_id == 101
    assert (time.offset, time.utc_offset) == (-2e-9, -18.000000002)
    assert (time.utc_year, time.utc_month, time.utc_day) == (2023, 6, 4)
    assert (time.utc_hour, time.utc_minute, time.utc_millisecond) == (0, 1, 45456)
    axis = TimeAxis("sensor_timestamp_ns", "novatel_gps_reference")
    metadata = StreamMetadata(0, "navigation", "novatel.oem7.binary")
    batches = {}
    for payload, data_type in (
        (_BESTPOS, NovatelBestposData),
        (_RAWIMUSX, NovatelRawimusxData),
        (_INSPVAX, NovatelInspvaxData),
        (_TIME, NovatelTimeData),
    ):
        adapter = NovatelEdieDecoder(data_type=data_type, time_axes=[axis])
        observations = list(adapter.decode(iter([Packet(payload, metadata, {}, 0)])))
        batch = adapter.batch(observations, time_axis=axis)
        assert len(batch) == 1
        assert batch.clock == axis.clock
        expected_ns = (
            2264 * 604800 * 10**9 + 491674013699000
            if data_type is NovatelRawimusxData
            else 2265 * 604800 * 10**9 + 123456 * 10**6
        )
        assert batch.sensor_timestamps_ns[0] == expected_ns
        assert not batch.sensor_timestamps_ns.flags.writeable
        batches[data_type] = batch
    gps_batch = batches[NovatelBestposData]
    assert gps_batch.reference_station_id.tobytes() == b"A\0B\0"
    assert gps_batch.to_gps(position_valid=gps_batch.position_validity()).altitude_m[0] == -5.5
    _check_imu_adapter(batches[NovatelRawimusxData], axis, metadata)
    assert batches[NovatelTimeData].receiver_clock_offset_s[0] == -2e-9
    inspvax = batches[NovatelInspvaxData]
    origin = inspvax.first_enu_origin(position_valid=inspvax.pose_validity())
    assert origin == EnuOrigin(37.4275, -122.1697, -17.75)
    poses = inspvax.to_enu(origin=origin, world_frame="local_enu", body_frame="ins_output")
    assert abs(poses.pose.positions_m).max() < 1e-8
    trajectory = poses.to_trajectory(pose_valid=poses.pose_validity())
    assert trajectory.pose_valid.all()
    trajectory_decoder = NovatelTrajectoryDecoder(
        time_axes=[axis], origin=origin, world_frame="local_enu", body_frame="ins_output"
    )
    observations = list(trajectory_decoder.decode(iter([Packet(_INSPVAX, metadata, {}, 0)])))
    converted = trajectory_decoder.batch(observations, time_axis=axis)
    assert converted.pose_valid.all()
    assert converted.frame == "local_enu"
    assert abs(converted.positions_m).max() < 1e-8
    print("EDIE and sensorlib adapter: BESTPOS, RAWIMUSX, INSPVAX, TIME and CRC passed")  # noqa: T201 -- CI smoke result.


if __name__ == "__main__":
    main()
