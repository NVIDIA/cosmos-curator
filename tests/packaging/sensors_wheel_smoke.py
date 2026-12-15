# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the installed standalone wheel; run through check_sensors_package.sh outside the checkout."""

import importlib
import importlib.metadata
import io
import pkgutil
import struct
import sys
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import yaml
from mcap.writer import Writer

import cosmos_curator.sensors
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mp4.writer import write_mp4
from cosmos_curator.sensors.containers.video import open_video_container
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.decoders.hesai.hydra import HesaiP128Decoder
from cosmos_curator.sensors.intrinsics.hesai import hesai_p128_intrinsics_from_angles
from cosmos_curator.sensors.sensor import Sensor


def check_hesai_decoding() -> None:
    """Decode synthetic P128 UDP payloads through the installed MCAP/Sensor path."""
    packets = []
    for azimuth in (35990, 0):
        payload = bytearray(861)
        payload[:4] = b"\xee\xff\x01\x04"
        payload[6:10] = bytes((128, 2, 0, 4))
        payload[11] = 4  # Functional Safety block present.
        for offset in (12, 398):
            struct.pack_into("<H", payload, offset, azimuth)
            struct.pack_into("<HB", payload, offset + 2, 1250, 100)  # Channel 0 at five metres.
        payload[816:818] = bytes((2, 0x37))  # Standard resolution, strongest return.
        payload[820:826] = bytes((126, 1, 1, 0, 0, 0))
        packets.append(bytes(payload))

    axis = TimeAxis("sensor_timestamp_ns", "lidar_device")
    intrinsics = hesai_p128_intrinsics_from_angles([0.0] * 128, [0.0] * 128)
    decoder = HesaiP128Decoder(intrinsics, time_axes=[axis])
    with io.BytesIO() as source:
        writer = Writer(source)
        writer.start()
        channel = writer.register_channel(topic="/lidar", message_encoding="hesai.pandar.udp", schema_id=0)
        for sequence, payload in enumerate(packets):
            writer.add_message(channel, sequence, payload, sequence, sequence=sequence)
        writer.finish()
        source.seek(0)
        with McapContainer(source) as recording:
            sensor = Sensor(packets=recording.packets(channel_id=channel), decoder=decoder, time_axis=axis)
            with closing(sensor.iter_batches(batch_size=1)) as batches:
                (batch,) = batches
            assert batch.clock == axis.clock
            assert len(batch.sensor_timestamps_ns) == 1
            assert len(batch.points_xyz) == 1
            np.testing.assert_allclose(np.linalg.norm(batch.points_xyz, axis=1), [5.0], atol=1e-5)
            np.testing.assert_array_equal(batch.points_intensity, [100])
            np.testing.assert_array_equal(batch.points_ring, [0])
            np.testing.assert_array_equal(batch.sensor_timestamps_ns, [batch.points_timestamps_ns.min()])


def main() -> None:
    """Verify isolation, resources, module imports, CPU video, and MCAP round trips."""
    distribution = importlib.metadata.distribution("cosmos-curator-sensors")
    root = Path(cosmos_curator.sensors.__file__).parent
    assert root.is_relative_to(sys.prefix), root
    with ZipFile(sys.argv[1]) as wheel:
        source_files = [path for path in wheel.namelist() if path.endswith(".py")]
    assert source_files
    assert all(path.startswith("cosmos_curator/sensors/") for path in source_files)
    assert (root / "calibration/itar.py").is_file()
    assert (root / "calibration/application.py").is_file()
    for module in pkgutil.walk_packages(cosmos_curator.sensors.__path__, "cosmos_curator.sensors."):
        imported = importlib.import_module(module.name)
        assert Path(imported.__file__).is_relative_to(sys.prefix)
    examples = list((root / "examples").glob("*.yaml"))
    assert examples
    for example in examples:
        assert isinstance(yaml.safe_load(example.read_text()), dict)
    assert (root / "schemas/gps.proto").is_file()

    buffer = io.BytesIO()
    frames = (np.full((16, 16, 3), value, dtype=np.uint8) for value in (0, 64, 128))
    assert write_mp4(frames, buffer, fps=Fraction(30)) == 3
    buffer.seek(0)
    with open_video_container(buffer) as (container, stream):
        assert stream.codec_context.name == "h264"
        assert len(list(container.decode(stream))) == 3

    buffer = io.BytesIO()
    writer = Writer(buffer)
    writer.start()
    channel = writer.register_channel(topic="sensor", message_encoding="raw", schema_id=0)
    writer.add_message(channel_id=channel, log_time=2, publish_time=1, data=b"sensor sample")
    writer.finish()
    buffer.seek(0)
    with McapContainer(buffer) as recording:
        (packet,) = recording.packets(channel_id=channel).scan()
    assert packet.data == b"sensor sample"
    assert packet.timestamps_ns["log_time_ns"] == 2
    check_hesai_decoding()
    print(  # noqa: T201 -- Report the smoke check result in CI logs.
        f"Standalone sensors {distribution.version}: imports, resources, H.264 video, MCAP, and Hesai decoding passed"
    )


if __name__ == "__main__":
    main()
