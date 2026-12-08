# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the installed standalone wheel; run through check_sensors_package.sh outside the checkout."""

import importlib
import importlib.metadata
import io
import pkgutil
import sys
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
    print(  # noqa: T201 -- Report the smoke check result in CI logs.
        f"Standalone sensors {distribution.version}: imports, resources, H.264 video, and MCAP passed"
    )


if __name__ == "__main__":
    main()
