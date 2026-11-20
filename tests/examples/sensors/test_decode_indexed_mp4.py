# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the indexed frame example against existing persisted MP4 artifacts."""

import json
from pathlib import Path

import lance
import pytest
from PIL import Image

from examples.sensors.decode_indexed_mp4 import main


def test_saves_indexed_frames(inputs: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    """Load an existing index and lazily decode two requested frames into images."""
    index = lance.dataset(inputs["mp4_catalog"]).to_table()["index_location"][0].as_py()
    output = inputs["output"]
    monkeypatch.setattr(
        "sys.argv", ["decode_indexed_mp4", "--index", index, "--output", str(output), "--offset-seconds", "0.1", "0.5"]
    )
    main()
    report = json.loads((output / "result.json").read_text())
    assert report["packet_reads"] > 0
    assert len(report["frames"]) == 2
    for frame in report["frames"]:
        assert frame["reference_timestamp_ns"] == frame["source_timestamp_ns"]
        with Image.open(Path(frame["path"])) as image:
            assert image.size == (report["width"], report["height"])
