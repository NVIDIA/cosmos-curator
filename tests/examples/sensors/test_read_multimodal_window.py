# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read and reopen source windows using existing catalogs and the new composition."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import av
import lance
import numpy as np
import pyarrow as pa
import pytest
from mcap.reader import make_reader

from cosmos_curator.sensors.containers.mcap.index_artifact import read_index_artifact as read_mcap_index
from cosmos_curator.sensors.containers.mp4.index_artifact import read_index_artifact as read_mp4_index
from cosmos_curator.sensors.contracts import TimeAxis
from examples.sensors.read_multimodal_window import _common_window, read_window
from tests.cosmos_curator.sensors.test_sensor import _EPOCH


@pytest.mark.parametrize(
    ("offset_ns", "measurement_count"), [(250_000_000, 0), (750_000_000, 1)], ids=["empty-mcap", "one-measurement"]
)
def test_indexed_multimodal_round_trip(inputs: dict[str, object], offset_ns: int, measurement_count: int) -> None:
    """Reuse persisted schemas, write strict intervals, and reopen MP4/MCAP indexes."""
    with (
        patch("cosmos_curator.sensors.containers.mcap.container.McapPacketProducer.scan", side_effect=AssertionError),
        patch("cosmos_curator.sensors.containers.mp4.container.index_video", side_effect=AssertionError),
    ):
        report = read_window(**{**inputs, "offset_ns": offset_ns}, write_clip=True)
    start, end = report["start_ns"], report["exclusive_end_ns"]
    for role, stream in report["streams"].items():
        assert stream["selected_count"] == stream["inside_count"] == (15 if role == "camera" else measurement_count)
        assert stream["before_count"] == stream["after_count"] == 0
        assert all(start <= timestamp < end for timestamp in stream["timestamps_ns"])
        assert stream["output"]["verified"]

    camera = report["streams"]["camera"]
    artifact = read_mp4_index(Path(camera["output"]["index_uri"]).read_bytes())
    frames = artifact.indexed_video().frame_index
    assert frames.eof_ns[frames.pts_sort_order].tolist() == camera["timestamps_ns"]
    source_index = lance.dataset(inputs["mp4_catalog"]).to_table()["index_location"][0].as_py()
    original_frames = read_mp4_index(Path(source_index).read_bytes()).indexed_video().frame_index
    first = 8 if offset_ns == 250_000_000 else 23
    source_ids = original_frames.pts_sort_order[first : first + 15]
    assert [row["source_frame_id"] for row in camera["frames"]] == source_ids.tolist()
    for field in ("sof_ns", "moe_ns"):
        expected = np.ma.asarray(getattr(original_frames, field)[source_ids])
        actual = np.ma.asarray(getattr(frames, field)[frames.pts_sort_order])
        np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
        np.testing.assert_array_equal(actual.compressed(), expected.compressed())
    with av.open(camera["output"]["uri"]) as clip:
        assert sum(1 for _ in clip.decode(video=0)) == 15
    with (Path(inputs["session_uri"]) / "sensors.mcap").open("rb") as source:
        original = list(make_reader(source).iter_messages(log_time_order=False))
    for role in ("gps", "imu", "egotrajectory"):
        stream = report["streams"][role]
        result = stream["output"]
        [(source_id, output_id)] = result["channel_ids"].items()
        expected = (
            [message for _, channel, message in original if channel.id == source_id][1:2]
            if offset_ns == 750_000_000
            else []
        )
        with Path(result["uri"]).open("rb") as source:
            actual = [message for _, _, message in make_reader(source).iter_messages(log_time_order=False)]
        assert actual == [replace(message, channel_id=output_id) for message in expected]
        restored = read_mcap_index(Path(result["index_uri"]).read_bytes())
        assert restored.source_id == result["uri"]
        np.testing.assert_array_equal(
            restored.mcap_index().stream_indexes[output_id].timelines["sensor_timestamp_ns"], stream["timestamps_ns"]
        )


def test_empty_camera_interval_creates_no_output(inputs: dict[str, object]) -> None:
    """Reject an interval without video frames before writing clip artifacts."""
    with pytest.raises(ValueError, match="no camera frames"):
        read_window(**{**inputs, "offset_ns": 100, "duration_ns": 1}, write_clip=True)
    assert not inputs["output"].exists()


def test_rejects_incompatible_clock_declarations(inputs: dict[str, object]) -> None:
    """Numerically overlapping timestamps cannot silently substitute for matching clock declarations."""
    with pytest.raises(ValueError, match="declared clocks"):
        read_window(**{**inputs, "camera_clock": "other_clock"})
    assert not inputs["output"].exists()


def test_rejects_changed_source(inputs: dict[str, object]) -> None:
    """An index from an unchanged catalog cannot be used with a replaced MCAP."""
    path = Path(inputs["session_uri"]) / "sensors.mcap"
    with path.open("ab") as output:
        output.write(b"changed")
    with pytest.raises(ValueError, match="source changed"):
        read_window(**inputs)


def test_rejects_ambiguous_mcap_streams(inputs: dict[str, object]) -> None:
    """Duplicate catalog rows cannot silently choose one sensor stream."""
    rows = lance.dataset(inputs["mcap_catalog"]).to_table()
    lance.write_dataset(pa.concat_tables([rows, rows]), inputs["mcap_catalog"], mode="overwrite")
    with pytest.raises(ValueError, match="ambiguous"):
        read_window(**inputs)


@pytest.mark.parametrize("defect", ["missing", "no-overlap", "too-long"])
def test_requires_a_supported_shared_window(defect: str) -> None:
    """Window validation rejects missing modalities, disjoint coverage, and overlong requests."""
    sensors = {
        role: Mock(start_ns=_EPOCH, end_ns=_EPOCH + 1_000_000_000, time_axis=TimeAxis("time", "clock"))
        for role in ("camera", "gps", "imu", "egotrajectory")
    }
    if defect == "missing":
        del sensors["gps"]
    elif defect == "no-overlap":
        sensors["gps"].start_ns = _EPOCH + 2_000_000_000
        sensors["gps"].end_ns = _EPOCH + 3_000_000_000
    with pytest.raises(ValueError, match=r"expected|coverage"):
        _common_window(sensors, offset_ns=0, duration_ns=2_000_000_000)


def test_reads_all_modalities_from_catalogs(inputs: dict[str, object]) -> None:
    """Read indexed modalities within one shared half-open interval."""
    with (
        patch(
            "cosmos_curator.sensors.containers.mcap.container.McapPacketProducer.scan",
            side_effect=AssertionError("scan"),
        ),
        patch("cosmos_curator.sensors.containers.mp4.container.index_video", side_effect=AssertionError("reindexed")),
    ):
        report = read_window(**inputs)
    assert report["start_ns"] == _EPOCH + 760_000_000
    assert report["exclusive_end_ns"] == _EPOCH + 1_260_000_000
    assert set(report["streams"]) == {"camera", "gps", "imu", "egotrajectory"}
    for role, stream in report["streams"].items():
        assert stream["inside_count"] == (15 if role == "camera" else 1)
        assert stream["before_count"] == stream["after_count"] == 0
        assert stream["before_timestamp_ns"] is None
        assert stream["after_timestamp_ns"] is None
        assert stream["time_axis"]["clock"] == "sensor_clock"
    assert (inputs["output"] / "camera.png").is_file()
    assert (inputs["output"] / "result.json").is_file()
    assert len(report["streams"]["camera"]["frames"]) == 15
