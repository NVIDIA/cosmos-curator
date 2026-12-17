# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scoped indexed episode views, independent of caption preparation."""

import io
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import attrs
import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_split import episode_views
from cosmos_curator.next.recipes.multimodal_split.episode_views import prepare_episode_view, prepare_episode_views
from cosmos_curator.next.recipes.multimodal_split.output_index import CameraIndexError
from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.exceptions import AlignmentError
from cosmos_curator.sensors.sampling.nearest import timestamp_distance_ns


@pytest.mark.parametrize("count", [2, 3, 4, 6])
def test_ordered_views_share_episode_ticks(
    indexed_camera: tuple[dict, bytes, ClockMap], count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic repeated media tests selection plumbing, not real rig synchronization."""
    row, payload, mapping = indexed_camera
    descriptor = row["camera_media"][0]
    keys = [f"camera-{position}" for position in reversed(range(count))]
    row["camera_media"] = [{**descriptor, "camera_key": key} for key in sorted(keys)]
    reader = Mock()
    reader.read.return_value = payload
    prepare = Mock(wraps=prepare_episode_view)
    monkeypatch.setattr(episode_views, "prepare_episode_view", prepare)
    with closing(
        prepare_episode_views(
            row,
            keys,
            reader=reader,
            video_fps=2,
            max_delta_ns=50_000_000,
            clock_mappings=dict.fromkeys(keys, mapping),
        )
    ) as views:
        for view in views:
            assert isinstance(view, CameraData)
            assert view.clock == "ptp_shared"
            np.testing.assert_array_equal(view.align_timestamps_ns, [2_000_000_000, 2_500_000_000])
            np.testing.assert_array_equal(view.sensor_timestamps_ns, view.align_timestamps_ns)
            np.testing.assert_array_equal(
                timestamp_distance_ns(view.sensor_timestamps_ns, view.align_timestamps_ns), [0, 0]
            )
            with closing(view.frames()) as frames:
                pixels = [frame.copy() for _, _, frame in frames]
            np.testing.assert_allclose([frame.mean() for frame in pixels], [0, 100], atol=3)
    assert [call.args[1] for call in prepare.call_args_list] == keys
    assert reader.read.call_count == count


@pytest.mark.parametrize("classify", [False, True])
def test_query_mapping_support_classification(indexed_camera: tuple[dict, bytes, ClockMap], *, classify: bool) -> None:
    """All observations can be mapped while the first requested tick is unsupported."""
    from cosmos_curator.next.recipes.multimodal_split.output_index import CameraIndexError  # noqa: PLC0415

    row, payload, _ = indexed_camera
    mapping = ClockMap(
        "test_clock",
        "ptp_shared",
        np.array([0, 900_000_000], dtype=np.int64),
        np.array([2_050_000_000, 2_950_000_000], dtype=np.int64),
    )
    with (
        pytest.raises(ValueError, match="Query exceeds clock mapping support") as caught,
        prepare_episode_view(
            row,
            "front",
            media_payload=payload,
            video_fps=2,
            max_delta_ns=50_000_000,
            clock_mapping=mapping,
            classify_content_errors=classify,
        ),
    ):
        pytest.fail("Unsupported queries cannot yield samples")
    assert type(caught.value) is (CameraIndexError if classify else ValueError)


def test_distinct_mappings_and_unmapped_view_share_ticks(
    indexed_camera: tuple[dict, bytes, ClockMap], tmp_path: Path
) -> None:
    """Keep native provenance distinct while mapping three views to one requested grid."""
    from cosmos_curator.next.recipes.multimodal_split.output_index import prepare_output_index  # noqa: PLC0415
    from cosmos_curator.sensors.containers.mp4.indexing import index_video  # noqa: PLC0415
    from cosmos_curator.sensors.contracts import TimeAxis  # noqa: PLC0415

    row, payload, _ = indexed_camera
    indexed = index_video(io.BytesIO(payload))
    mappings = {}
    descriptors = []
    for key, native_start in (("first", 0), ("second", 1_000_000_000), ("unmapped", 2_000_000_000)):
        path = tmp_path / f"{key}.mp4"
        path.write_bytes(payload)
        clock = "ptp_shared" if key == "unmapped" else key
        times = np.arange(10, dtype=np.int64) * 100_000_000 + native_start
        artifact, encoded = prepare_output_index(
            path,
            destination=str(path),
            uri=str(path) + ".arrow",
            source_frame_ids=np.arange(10, dtype=np.int64),
            source_frame_index=indexed.frame_index,
            time_axis=TimeAxis("native_time", clock),
            source_timestamps_ns=times,
            split_contract_digest=row["split_contract_digest"],
            storage_profile="default",
        )
        Path(artifact.uri).write_bytes(encoded)
        descriptors.append(
            {
                **row["camera_media"][0],
                "camera_key": key,
                "media_location": str(path),
                "timestamp_field": "native_time",
                "index_uri": artifact.uri,
                "index_sha256": sha256(encoded).hexdigest(),
            }
        )
        if key != "unmapped":
            mappings[key] = ClockMap(
                clock,
                "ptp_shared",
                np.array([native_start, native_start + 1_000_000_000], dtype=np.int64),
                np.array([2_000_000_000, 3_000_000_000], dtype=np.int64),
            )
    row["camera_media"] = descriptors
    reader = Mock(read=Mock(return_value=payload))
    with closing(
        prepare_episode_views(
            row,
            ["second", "unmapped", "first"],
            reader=reader,
            video_fps=3,
            max_delta_ns=50_000_000,
            clock_mappings=mappings,
            classify_content_errors=True,
        )
    ) as views:
        for view in views:
            assert isinstance(view, CameraData)
            assert view.clock == "ptp_shared"
            np.testing.assert_array_equal(view.align_timestamps_ns, [2_000_000_000, 2_333_333_333, 2_666_666_667])
            np.testing.assert_array_equal(view.sensor_timestamps_ns, [2_000_000_000, 2_300_000_000, 2_700_000_000])
            np.testing.assert_array_equal(
                timestamp_distance_ns(view.sensor_timestamps_ns, view.align_timestamps_ns), [0, 33_333_333, 33_333_333]
            )
            with closing(view.frames()) as frames:
                pixels = [frame.copy() for _, _, frame in frames]
            np.testing.assert_allclose([frame.mean() for frame in pixels], [0, 60, 140], atol=3)
    assert [call.args[0] for call in reader.read.call_args_list] == [
        str(tmp_path / f"{key}.mp4") for key in ["second", "unmapped", "first"]
    ]


@pytest.mark.parametrize(("offset", "size"), [(-1, 1), (0, 0), (2**63 - 1, 2**63 - 1), (1, 2**63 - 1)])
def test_invalid_packet_range_is_classified_before_decode(
    indexed_camera: tuple[dict, bytes, ClockMap], monkeypatch: pytest.MonkeyPatch, offset: int, size: int
) -> None:
    """Reject corrupt indexed ranges, including int64 addition overflow, locally."""
    from cosmos_curator.next.recipes.multimodal_split import episode_views  # noqa: PLC0415
    from cosmos_curator.next.recipes.multimodal_split.output_index import CameraIndexError  # noqa: PLC0415

    row, payload, mapping = indexed_camera
    recorded = episode_views.recorded_camera_index

    def corrupt(index: object) -> tuple:
        video, axis = recorded(index)
        frames = video.video.frame_index
        damaged = attrs.evolve(
            frames,
            offset=np.full(len(frames), offset, dtype=np.int64),
            size=np.full(len(frames), size, dtype=np.int64),
        )
        return replace(video, video=attrs.evolve(video.video, frame_index=damaged)), axis

    monkeypatch.setattr(episode_views, "recorded_camera_index", corrupt)
    with (
        pytest.raises(CameraIndexError, match="packet range"),
        prepare_episode_view(
            row,
            "front",
            media_payload=payload,
            video_fps=2,
            max_delta_ns=0,
            clock_mapping=mapping,
            classify_content_errors=True,
        ),
    ):
        pytest.fail("Invalid packet ranges cannot yield samples")


def test_selection_failure_precedes_reads(indexed_camera: tuple[dict, bytes, ClockMap]) -> None:
    """An absent later camera never starts preparing a partial request."""
    row, _, _ = indexed_camera
    reader = Mock()
    with pytest.raises(ValueError, match="0 camera descriptors"):
        list(
            prepare_episode_views(
                row,
                ["front", "missing"],
                reader=reader,
                video_fps=2,
                max_delta_ns=0,
            )
        )
    reader.read.assert_not_called()


def test_pre_read_view_validates_payload(indexed_camera: tuple[dict, bytes, ClockMap]) -> None:
    """The no-fetch boundary still verifies the canonical byte binding."""
    row, _, mapping = indexed_camera
    with (
        pytest.raises(ValueError, match="canonical descriptor"),
        prepare_episode_view(
            row,
            "front",
            media_payload=b"incorrect bytes",
            video_fps=2,
            max_delta_ns=0,
            clock_mapping=mapping,
        ),
    ):
        pytest.fail("An invalid payload must not yield a view")


def test_pre_read_view_closes_borrowed_frames(indexed_camera: tuple[dict, bytes, ClockMap]) -> None:
    """Stop the decode iterator even when a consumer reads only one frame."""
    row, payload, mapping = indexed_camera
    with prepare_episode_view(
        row,
        "front",
        media_payload=payload,
        video_fps=2,
        max_delta_ns=0,
        clock_mapping=mapping,
    ) as view:
        frames = view.frames()
        next(frames)
    with pytest.raises(StopIteration):
        next(frames)


def _rewrite_timestamps(row: dict, timestamps: list[int]) -> None:
    descriptor = row["camera_media"][0]
    path = Path(descriptor["index_uri"])
    with pa.ipc.open_file(str(path)) as reader:
        table = reader.read_all()
    field = table.schema.field("source_timestamps_ns")
    table = table.set_column(table.schema.get_field_index(field.name), field, pa.array([timestamps], type=field.type))
    sink = pa.BufferOutputStream()
    with pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    encoded = sink.getvalue().to_pybytes()
    path.write_bytes(encoded)
    descriptor["index_sha256"] = sha256(encoded).hexdigest()


def test_sensor_selects_nearest_frames_only_once(
    indexed_camera: tuple[dict, bytes, ClockMap], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Timestamp preconditions do not run a second nearest-selection calculation."""
    row, payload, mapping = indexed_camera
    select = Mock(wraps=episode_views.NearestTimestampSampler().select)
    monkeypatch.setattr(episode_views.NearestTimestampSampler, "select", select)
    with (
        prepare_episode_view(
            row,
            "front",
            media_payload=payload,
            video_fps=2,
            max_delta_ns=0,
            clock_mapping=mapping,
            classify_content_errors=True,
        ) as samples,
        closing(samples.frames()) as frames,
    ):
        assert len(list(frames)) == 2
    select.assert_called_once()


@pytest.mark.parametrize("classify", [False, True])
@pytest.mark.parametrize("tolerance", [49_999_999, 50_000_000, 50_000_001])
def test_ties_choose_earlier_frame_with_inclusive_tolerance(
    indexed_camera: tuple[dict, bytes, ClockMap], tolerance: int, *, classify: bool
) -> None:
    """The returned timestamps, residuals and pixels describe the same selected frames."""
    row, payload, mapping = indexed_camera
    _rewrite_timestamps(
        row,
        [
            0,
            100_000_000,
            200_000_000,
            300_000_000,
            450_000_000,
            550_000_000,
            600_000_000,
            700_000_000,
            800_000_000,
            900_000_000,
        ],
    )
    if tolerance < 50_000_000:
        with (
            pytest.raises(AlignmentError, match=f"nearest observation exceeds max_delta_ns={tolerance}") as caught,
            prepare_episode_view(
                row,
                "front",
                media_payload=payload,
                video_fps=2,
                max_delta_ns=tolerance,
                clock_mapping=mapping,
                classify_content_errors=classify,
            ),
        ):
            pytest.fail("An out-of-tolerance frame cannot yield samples")
        assert type(caught.value) is AlignmentError
        return
    with prepare_episode_view(
        row,
        "front",
        media_payload=payload,
        video_fps=2,
        max_delta_ns=tolerance,
        clock_mapping=mapping,
        classify_content_errors=classify,
    ) as samples:
        np.testing.assert_array_equal(samples.align_timestamps_ns, [2_000_000_000, 2_500_000_000])
        np.testing.assert_array_equal(samples.sensor_timestamps_ns, [2_000_000_000, 2_450_000_000])
        np.testing.assert_array_equal(
            timestamp_distance_ns(samples.sensor_timestamps_ns, samples.align_timestamps_ns), [0, 50_000_000]
        )
        with closing(samples.frames()) as frames:
            pixels = [frame.copy() for _, _, frame in frames]
        np.testing.assert_allclose([frame.mean() for frame in pixels], [0, 80], atol=3)


@pytest.mark.parametrize("classify", [False, True])
@pytest.mark.parametrize("fault", ["duplicate", "descending", "mapped_duplicate"])
def test_timestamp_preconditions_keep_content_classification(
    indexed_camera: tuple[dict, bytes, ClockMap], monkeypatch: pytest.MonkeyPatch, fault: str, *, classify: bool
) -> None:
    """Bad source order fails before sampling, including duplicate times created by mapping."""
    row, payload, mapping = indexed_camera
    times = list(range(0, 1_000_000_000, 100_000_000))
    if fault == "duplicate":
        times[1] = times[0]
    elif fault == "descending":
        times[0], times[1] = times[1], times[0]
    else:
        times = list(range(10))
        mapping = ClockMap(
            "test_clock",
            "ptp_shared",
            np.array([0, 2_000_000_000], dtype=np.int64),
            np.array([2_000_000_000, 3_000_000_000], dtype=np.int64),
        )
    _rewrite_timestamps(row, times)
    sample = Mock(side_effect=AssertionError("Invalid timestamp content must fail before sampling"))
    monkeypatch.setattr(episode_views.Sensor, "sample", sample)
    message = (
        "source_timestamps_ns must be sorted in ascending order"
        if fault == "descending"
        else "source_timestamps_ns must be strictly sorted in ascending order with no duplicates"
    )
    with (
        pytest.raises(ValueError, match=message) as caught,
        prepare_episode_view(
            row,
            "front",
            media_payload=payload,
            video_fps=2,
            max_delta_ns=50_000_000,
            clock_mapping=mapping,
            classify_content_errors=classify,
        ),
    ):
        pytest.fail("Invalid timestamps cannot yield samples")
    assert type(caught.value) is (CameraIndexError if classify else ValueError)
    sample.assert_not_called()


@pytest.mark.parametrize("boundary", ["transport", "decoder", "consumer"])
def test_content_classification_does_not_include_other_boundaries(
    indexed_camera: tuple[dict, bytes, ClockMap], monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    """ValueErrors outside timestamp/index content keep their own type and message."""
    row, payload, mapping = indexed_camera
    message = f"{boundary} sentinel"

    def consume(samples: CameraData) -> None:
        if boundary == "consumer":
            raise ValueError(message)
        list(samples.frames())

    if boundary == "transport":
        reader = Mock(read=Mock(side_effect=ValueError(message)))
        with (
            pytest.raises(ValueError, match=message) as caught,
            closing(
                prepare_episode_views(
                    row,
                    ["front"],
                    reader=reader,
                    video_fps=2,
                    max_delta_ns=0,
                    clock_mappings={"front": mapping},
                    classify_content_errors=True,
                )
            ) as views,
        ):
            next(views)
    else:
        if boundary == "decoder":
            monkeypatch.setattr(episode_views.CpuVideoDecoder, "decode_indexed", Mock(side_effect=ValueError(message)))
        with (
            pytest.raises(ValueError, match=message) as caught,
            prepare_episode_view(
                row,
                "front",
                media_payload=payload,
                video_fps=2,
                max_delta_ns=0,
                clock_mapping=mapping,
                classify_content_errors=True,
            ) as samples,
        ):
            consume(samples)
    assert type(caught.value) is ValueError


@pytest.mark.parametrize("started", [False, True])
def test_early_exit_closes_frames_before_reading_another_camera(
    indexed_camera: tuple[dict, bytes, ClockMap], *, started: bool
) -> None:
    """Closing the view iterator closes even an unstarted frame iterator and leaves later cameras unread."""
    row, payload, mapping = indexed_camera
    row["camera_media"].append({**row["camera_media"][0], "camera_key": "later"})
    reader = Mock(read=Mock(return_value=payload))
    views = prepare_episode_views(
        row,
        ["front", "later"],
        reader=reader,
        video_fps=2,
        max_delta_ns=0,
        clock_mappings={"front": mapping, "later": mapping},
    )
    with closing(views):
        samples = next(views)
        frames = samples.frames()
        if started:
            next(frames)
    with pytest.raises(StopIteration):
        next(frames)
    reader.read.assert_called_once()
