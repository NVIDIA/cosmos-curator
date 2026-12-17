# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Caption frame selection from actual indexed source timelines."""

import base64
import io
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import av
import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_caption import camera_context
from cosmos_curator.next.recipes.multimodal_caption.camera_context import prepare_camera_context_batch
from cosmos_curator.next.recipes.multimodal_caption.episode_input import EPISODE_SOURCE_SCHEMA, project_episode_camera
from cosmos_curator.next.recipes.video_caption.inference import MediaColumns, fetch_media_batch
from cosmos_curator.sensors.clocks import ClockMap
from tests.cosmos_curator.next.recipes.multimodal_caption.conftest import camera, episode


@pytest.mark.parametrize("error_type", [pa.ArrowTypeError, pa.ArrowIOError])
def test_legacy_index_parse_abort_is_preserved(
    fetched_camera: tuple[pa.Table, ClockMap], monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """Do not broaden single-camera item errors through the new content exception subtype."""
    fetched, mapping = fetched_camera
    failure = error_type("Invalid index stream")
    monkeypatch.setattr(
        "cosmos_curator.next.recipes.multimodal_split.output_index._read_index", Mock(side_effect=failure)
    )
    with pytest.raises(error_type, match="Invalid index stream") as caught:
        prepare_camera_context_batch(
            fetched,
            storage_profile="default",
            attempts=1,
            camera_key="front",
            video_fps=2,
            clock_mapping=mapping,
            max_delta_ns=50_000_000,
        )
    assert caught.value is failure


@pytest.mark.parametrize("error_type", [ValueError, KeyError, pa.ArrowInvalid])
def test_legacy_index_error_metadata_preserves_original_type(
    fetched_camera: tuple[pa.Table, ClockMap], monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """Opt-in classification must leave single-camera terminal error names/messages unchanged."""
    fetched, mapping = fetched_camera
    monkeypatch.setattr(
        "cosmos_curator.next.recipes.multimodal_split.output_index._read_index",
        Mock(side_effect=error_type("Invalid index content")),
    )
    result = prepare_camera_context_batch(
        fetched,
        storage_profile="default",
        attempts=1,
        camera_key="front",
        video_fps=2,
        clock_mapping=mapping,
        max_delta_ns=50_000_000,
    )
    assert result["download_error_type"].to_pylist() == [error_type.__name__]
    assert result["download_error_message"].to_pylist() == [f"Invalid indexed camera ({error_type.__name__})"]


@pytest.fixture
def fetched_camera(tmp_path: Path) -> tuple[pa.Table, ClockMap]:
    """Provide actual indexed video whose frame times require an explicit episode-clock mapping."""
    path = tmp_path / "camera.mp4"
    with av.open(str(path), mode="w") as output:
        stream = output.add_stream("libopenh264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for index in range(10):
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(np.full((48, 64, 3), index * 20, dtype=np.uint8), format="rgb24")
            ):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    payload = path.read_bytes()
    descriptor = camera("front", "a", location=str(path), size=len(payload), media_sha256=sha256(payload).hexdigest())
    row = episode(0, camera_media=[descriptor], start_ns=2_000_000_000, exclusive_end_ns=3_000_000_000)
    row["timestamp_clock"] = "ptp_shared"
    source = (
        pa.Table.from_pylist([row], schema=EPISODE_SOURCE_SCHEMA)
        .append_column("fragment_id", pa.array([0], type=pa.int64()))
        .append_column("row_offset", pa.array([0], type=pa.int64()))
    )
    mapped = project_episode_camera(source, camera_key="front")
    fetched = fetch_media_batch(
        mapped,
        media=MediaColumns(uri="media_location", size="media_size_bytes", sha256="media_sha256"),
        storage_profile="default",
        attempts=1,
    )
    clock_mapping = ClockMap(
        "test_clock",
        "ptp_shared",
        np.array([0, 1_000_000_000], dtype=np.int64),
        np.array([2_000_000_000, 3_000_000_000], dtype=np.int64),
    )
    return fetched, clock_mapping


def test_camera_sampling_uses_a_supplied_index_and_explicit_mapping(fetched_camera: tuple[pa.Table, ClockMap]) -> None:
    """A mapped 2 Hz request selects source frames 0 and 5 rather than treating MP4 PTS as episode time."""
    fetched, clock_mapping = fetched_camera
    unmapped = prepare_camera_context_batch(
        fetched, storage_profile="default", attempts=1, camera_key="front", video_fps=2, max_delta_ns=50_000_000
    )
    assert unmapped["download_error_type"][0].as_py() == "ValueError"
    assert unmapped["video_data_url"][0].as_py() is None
    prepared = prepare_camera_context_batch(
        fetched,
        storage_profile="default",
        attempts=1,
        camera_key="front",
        video_fps=2,
        clock_mapping=clock_mapping,
        max_delta_ns=50_000_000,
    )
    assert prepared["download_error_type"][0].as_py() is None
    encoded = base64.b64decode(prepared["video_data_url"][0].as_py().split(",", 1)[1])
    with av.open(io.BytesIO(encoded)) as output:
        assert output.streams.video[0].average_rate == 2
        means = [frame.to_ndarray(format="rgb24").mean() for frame in output.decode(video=0)]
    np.testing.assert_allclose(means, [0, 100], atol=3)


def test_missing_encoder_aborts_camera_preparation(
    fetched_camera: tuple[pa.Table, ClockMap], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing encoding support is a worker failure rather than an invalid-video outcome."""
    fetched, mapping = fetched_camera
    failure = av.codec.codec.UnknownCodecError("h264")
    monkeypatch.setattr(camera_context, "write_mp4", Mock(side_effect=failure))
    with pytest.raises(av.codec.codec.UnknownCodecError) as caught:
        prepare_camera_context_batch(
            fetched,
            storage_profile="default",
            attempts=1,
            camera_key="front",
            video_fps=2,
            clock_mapping=mapping,
            max_delta_ns=50_000_000,
        )
    assert caught.value is failure


@pytest.mark.parametrize(
    ("bound", "error"), [(50_000_000, None), (49_999_999, "AlignmentError"), (0, "AlignmentError")]
)
def test_camera_bound_is_inclusive_and_failure_is_episode_local(
    fetched_camera: tuple[pa.Table, ClockMap], bound: int, error: str | None
) -> None:
    """A midpoint request chooses the earlier frame; a camera gap records one episode error."""
    fetched, mapping = fetched_camera
    shifted = ClockMap(
        mapping.source_clock,
        mapping.target_clock,
        np.array([-100_000_000, 1_000_000_000], dtype=np.int64),
        np.array([1_950_000_000, 3_050_000_000], dtype=np.int64),
    )
    exact_row = fetched.to_pylist()[0]
    exact_row["episode"]["start_ns"] += 50_000_000
    mixed = pa.concat_tables([fetched, pa.Table.from_pylist([exact_row], schema=fetched.schema)])
    result = prepare_camera_context_batch(
        mixed,
        storage_profile="default",
        attempts=1,
        camera_key="front",
        video_fps=2,
        clock_mapping=shifted,
        max_delta_ns=bound,
    )
    assert result["download_error_type"].to_pylist() == [error, None]
    assert result["download_error_message"].to_pylist() == [
        None if error is None else f"tolerance_exceeded: max_delta_ns={bound}",
        None,
    ]
    if error is None:
        encoded = base64.b64decode(result["video_data_url"][0].as_py().split(",", 1)[1])
        with av.open(io.BytesIO(encoded)) as output:
            means = [frame.to_ndarray(format="rgb24").mean() for frame in output.decode(video=0)]
        np.testing.assert_allclose(means, [0, 80], atol=3)


@pytest.mark.parametrize("failure", [ValueError("invalid frame"), av.error.InvalidDataError(1094995529, "bad video")])
def test_invalid_video_remains_a_camera_item_error(
    fetched_camera: tuple[pa.Table, ClockMap], monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """Malformed frame input still clears the video and records an item error."""
    fetched, mapping = fetched_camera
    monkeypatch.setattr(camera_context, "write_mp4", Mock(side_effect=failure))
    prepared = prepare_camera_context_batch(
        fetched,
        storage_profile="default",
        attempts=1,
        camera_key="front",
        video_fps=2,
        clock_mapping=mapping,
        max_delta_ns=50_000_000,
    )
    assert prepared["video_data_url"][0].as_py() is None
    assert prepared["download_error_type"][0].as_py() == type(failure).__name__
    assert prepared["download_error_message"][0].as_py() == f"Invalid indexed camera ({type(failure).__name__})"
