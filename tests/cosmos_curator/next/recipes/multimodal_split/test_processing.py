# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grouped splitting preserves bounded decoding, receipt reuse, and episode failures."""

import io
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import lance
import numpy as np
import pyarrow as pa
import pytest
import tenacity
from botocore.exceptions import ClientError, EndpointConnectionError
from botocore.response import StreamingBody

from cosmos_curator.core.sensors.utils.video import iter_video_frames
from cosmos_curator.next.recipes.mp4_index.config import ResolvedMp4IndexConfig
from cosmos_curator.next.recipes.mp4_index.contracts import make_video_id
from cosmos_curator.next.recipes.mp4_index.processing import process_one_video
from cosmos_curator.next.recipes.multimodal_split import pipeline, processing, publication, storage
from cosmos_curator.next.recipes.multimodal_split.camera_source import RangeReader
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.contracts import SENSOR_OUTCOME_SCHEMA
from cosmos_curator.next.recipes.multimodal_split.plan import (
    PLANNING_RESULT_SCHEMA,
    group_episode_plans,
    plan_episodes_batch,
    span_planner,
)
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecodeConfig, CpuVideoDecoder
from cosmos_curator.sensors.sampling.window import window_positions
from tests.cosmos_curator.next.recipes.mp4_index._record_fixtures import (
    expanded_row,
    read_index_rows,
    write_index_rows,
)
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as fixtures

from .conftest import LocalPipeline, output_index_record


@pytest.fixture
def sensor_work(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> tuple[ResolvedMultimodalSplitConfig, pa.Table]:
    """Four episodes from one camera, with overlapping GOP dependencies."""
    session = make_session(tmp_path / "input", "session", frames=120, gop_size=45)
    config = make_config(session.parent, tmp_path / "output")
    plans = pa.Table.from_pylist(
        span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config),
        schema=PLANNING_RESULT_SCHEMA,
    )
    return config, group_episode_plans(plans)


def _smart_open_s3_error(code: str, wrapper: type[OSError] = FileNotFoundError) -> OSError:
    """Wrap an S3 GetObject failure as smart_open does."""
    error = wrapper(f"unable to access bucket: 'example-bucket' key: 's/ego.mcap' error: {code}")
    error.__cause__ = ClientError({"Error": {"Code": code, "Message": "test"}}, "GetObject")
    return error


@pytest.fixture
def ego_mcap_work(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]], dict[str, Any]]:
    """Episode plans for one session with an ego MCAP, and that MCAP's planned source."""
    root = tmp_path / "input"
    session = make_session(root, "s")
    make_ego_mcap(session)
    config = make_config(root, tmp_path / "output", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    plans = span_planner({"source_session_id": "s", "session_uri": str(session)}, config=config)
    source = next(source for source in plans[0]["sources"] if source["sensor_key"] == "ego")
    return config, plans, source


@pytest.mark.parametrize(
    ("error", "attempts"),
    [
        (EndpointConnectionError(endpoint_url="https://unavailable.example"), 3),
        (PermissionError("denied"), 1),
        (_smart_open_s3_error("NoSuchBucket"), 1),
    ],
)
def test_mcap_infrastructure_failures_propagate(
    ego_mcap_work: tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    error: Exception,
    attempts: int,
) -> None:
    """Transport retries, permission failures, and a missing bucket cannot become terminal source errors."""
    config, plans, source = ego_mcap_work
    reader = Mock(side_effect=error)
    monkeypatch.setattr(processing, "open_reader", reader)
    monkeypatch.setattr(storage, "_STORAGE_RETRY_WAIT", tenacity.wait_none())
    with pytest.raises(type(error)) as caught:
        list(processing.EpisodeSplitter(config=config)._mcap(plans, [source]))
    assert caught.value is error
    assert reader.call_count == attempts
    assert ("Storage operation failed" in capfd.readouterr().err) == (attempts > 1)


@pytest.mark.parametrize("wrapper", [OSError, FileNotFoundError])
def test_mcap_missing_source_object_fails_its_clips(
    ego_mcap_work: tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    wrapper: type[OSError],
) -> None:
    """An MCAP source deleted after planning is a terminal input failure, not a failed run."""
    config, plans, source = ego_mcap_work
    monkeypatch.setattr(processing, "open_reader", Mock(side_effect=_smart_open_s3_error("NoSuchKey", wrapper)))
    outcomes = list(processing.EpisodeSplitter(config=config)._mcap(plans, [source]))
    assert len(outcomes) == len(plans)
    assert all(row["status"] == "failure" and "InputDataError" in row["failures_json"] for row in outcomes)
    assert "split_sensor" in capfd.readouterr().err


def test_index_view_preserves_clocks_offsets_and_the_cached_full_index(
    sensor_work: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ranged source carries the complete index and stable native frame identities."""
    config, groups = sensor_work
    rows = read_index_rows(config.input.mp4_index_uri)
    source_frames = rows[0]["frames"]
    for i, frame in enumerate(source_frames):
        frame["sof_ns"] = frame["eof_ns"] - 1_000_000 if i % 3 else None
        frame["moe_ns"] = frame["eof_ns"] - 500_000 if i % 5 else None
    write_index_rows(rows, config.input.mp4_index_uri)
    plans = groups["episode_plans"][0].as_py()[2:]
    source = plans[0]["sources"][0]
    views = []

    container_type = processing.Mp4Container

    def capture(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- container construction boundary
        views.append(kwargs["index"])
        return container_type(*args, **kwargs)

    monkeypatch.setattr(processing, "Mp4Container", capture)
    actor = processing.EpisodeSplitter(config=config)
    outcomes = list(actor._camera({"episode_plans": plans, "source": source}))
    assert [row["status"] for row in outcomes] == ["success", "success"]
    indexed = views[0]
    assert len(indexed.video.frame_index) == indexed.video.metadata.frame_count == 120
    for field in ("offset", "eof_ns", "sof_ns", "moe_ns"):
        assert getattr(indexed.video.frame_index, field).tolist() == [frame[field] for frame in source_frames]
    cached, _ = actor.setup.camera(source["sensor_uri"], source["timestamp_field"], rows[0]["media_size_bytes"])
    assert indexed is cached
    for outcome, first, last in zip(outcomes, [60, 90], [90, 120], strict=True):
        receipt = output_index_record(outcome)
        assert receipt["source_frame_ids"] == list(range(first, last))
        assert receipt["source_timestamps_ns"] == [frame["eof_ns"] for frame in source_frames[first:last]]


@pytest.mark.parametrize("thread_type", ["AUTO", "FRAME", "SLICE"])
@pytest.mark.parametrize("clock", ["pts_ns", "eof_ns"])
@pytest.mark.parametrize("group_index", [0, 1])
def test_reader_index_views_decode_bframes_with_original_pixels_and_clocks(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    thread_type: str,
    clock: str,
    group_index: int,
) -> None:
    """Coalesced reads flush B-frames and retain pixels and timestamps across grouped windows."""
    root = tmp_path / "input"
    session = root / "session"
    media = session / "camera/front.mp4"
    media.parent.mkdir(parents=True)
    data = fixtures.BFRAME_CLIP.read_bytes()
    media.write_bytes(data)
    config = make_config(root, tmp_path / "output", camera_time_fields={"front": clock})
    index_config = ResolvedMp4IndexConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {"uris": [str(media)], "container_kind": "nonfragmented"},
            "output": {"path": str(tmp_path / "index")},
        }
    )
    result = process_one_video(
        {"video_id": make_video_id(str(media)), "media_location": str(media)}, config=index_config
    )
    assert result["status"] == "success"
    row = expanded_row(result)
    indexed = index_video(io.BytesIO(data))
    for frame, pts_ns in zip(row["frames"], indexed.frame_index.pts_ns, strict=True):
        frame["eof_ns"] = 1_700_000_000_000_000_000 + int(pts_ns)
    write_index_rows([row], config.input.mp4_index_uri)
    plans = pa.Table.from_pylist(
        span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config),
        schema=PLANNING_RESULT_SCHEMA,
    )
    episode_plans = group_episode_plans(plans)["episode_plans"][group_index].as_py()
    spans = tuple(processing._span(plan["episode"]) for plan in episode_plans)
    timeline = indexed.frame_index.pts_ns[indexed.frame_index.pts_sort_order]
    if clock == "eof_ns":
        timeline = timeline + 1_700_000_000_000_000_000
    positions = np.concatenate([window_positions(timeline, span.start_ns, span.end_ns) for span in spans])
    selected = set(positions)
    expected = {i: pixels for i, (_, pixels) in enumerate(iter_video_frames(data)) if i in selected}
    remaining = iter(positions)
    encode = processing.encode_frames_to_path

    def capture(frames: Any, path: Path, **kwargs: Any) -> int:  # noqa: ANN401 -- encoder boundary
        def checked_frames() -> Iterator[np.ndarray]:
            for pixels in frames:
                np.testing.assert_array_equal(pixels, expected[int(next(remaining))])
                yield pixels

        return encode(checked_frames(), path, **kwargs)

    monkeypatch.setattr(processing, "encode_frames_to_path", capture)
    monkeypatch.setattr(
        processing,
        "CpuVideoDecoder",
        partial(CpuVideoDecoder, config=CpuVideoDecodeConfig(thread_type=thread_type)),
    )
    outcomes = list(
        processing.EpisodeSplitter(config=config)._camera(
            {"episode_plans": episode_plans, "source": episode_plans[0]["sources"][0]}
        )
    )
    assert [outcome["status"] for outcome in outcomes] == ["success"] * len(episode_plans)
    assert next(remaining, None) is None
    timestamps = [
        timestamp for outcome in outcomes for timestamp in output_index_record(outcome)["source_timestamps_ns"]
    ]
    np.testing.assert_array_equal(timestamps, timeline[positions])


def test_group_replay_skips_existing_encodes(
    sensor_work: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Completed receipts prevent repeated encoding."""
    config, groups = sensor_work
    actor = LocalPipeline(config=config)
    assert actor(groups)["assembly_status"].to_pylist() == ["complete"] * 4
    encode = Mock(side_effect=AssertionError("existing clips must not be encoded"))
    monkeypatch.setattr(processing, "encode_frames_to_path", encode)
    assert actor(groups)["assembly_status"].to_pylist() == ["complete"] * 4
    assert len(list(Path(config.output.path).rglob("*.mp4"))) == 4
    encode.assert_not_called()


def test_upload_retries_reuse_encoded_file(
    sensor_work: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Exhausted publication retries do not repeat encoding."""
    config, groups = sensor_work
    encode = Mock(wraps=processing.encode_frames_to_path)
    publish = Mock(side_effect=EndpointConnectionError(endpoint_url="https://unavailable.invalid"))
    monkeypatch.setattr(processing, "encode_frames_to_path", encode)
    monkeypatch.setattr(processing, "publish_prepared_output_index", publish)
    monkeypatch.setattr(storage, "_STORAGE_RETRY_WAIT", tenacity.wait_none())
    with pytest.raises(EndpointConnectionError):
        LocalPipeline(config=config)(groups)
    assert publish.call_count == 3
    assert encode.call_count == 1
    assert "Storage operation failed" in capfd.readouterr().err


def test_missing_all_sensor_results_still_drops_the_planned_episode(
    sensor_work: tuple[ResolvedMultimodalSplitConfig, pa.Table],
) -> None:
    """An expectation row prevents an entirely missing episode from vanishing."""
    config, groups = sensor_work
    actor = LocalPipeline(config=config)
    actor._camera = Mock(return_value=iter([]))
    assembled = actor(groups).to_pylist()
    assert len(assembled) == 4
    assert all(row["assembly_status"] == "dropped" for row in assembled)
    assert all("Missing sensor outcomes" in row["failures_json"] for row in assembled)


def test_invalid_later_ranges_preserve_readable_sibling_episodes(
    sensor_work: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A bad later packet claim falls back to individual reads without discarding the valid prefix."""
    config, work = sensor_work
    rows = read_index_rows(config.input.mp4_index_uri)
    for frame in rows[0]["frames"][60:]:
        frame["offset"] = rows[0]["media_size_bytes"]
    write_index_rows(rows, config.input.mp4_index_uri)
    outcomes = LocalPipeline(config=config).process(work)
    camera_rows = [r for r in outcomes.to_pylist() if r["sensor_type"] == "camera"]
    assert [r["status"] for r in camera_rows] == ["success", "success", "failure", "failure"]
    assert "outside media size" in camera_rows[-1]["failures_json"]
    assert "sample_and_encode" in capfd.readouterr().err


@pytest.mark.parametrize("first_is_keyframe", [True, False])
def test_missing_shared_keyframe_falls_back_to_individual_episode_reads(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
    *,
    first_is_keyframe: bool,
) -> None:
    """When reordered presentation times leave no common keyframe for a group, readable episodes still complete."""
    session = make_session(tmp_path / "input", "session", frames=60, gop_size=1)
    config = make_config(session.parent, tmp_path / "output")
    rows = read_index_rows(config.input.mp4_index_uri)
    frames = rows[0]["frames"]
    assert all(frame["is_keyframe"] for frame in frames)
    # Move decode row 0 to presentation position 30 (start of episode 1) while rows 1..30 form episode 0.
    # Combined planning requires a keyframe at row 0 with PTS <= row 1's PTS, which cannot exist.
    tick_step = frames[1]["dts_ticks"] - frames[0]["dts_ticks"]
    eof_by_position = [frame["eof_ns"] for frame in frames]
    presentation_positions = [30, *range(30), *range(31, 60)]
    for decode_row, (frame, presentation_pos) in enumerate(zip(frames, presentation_positions, strict=True)):
        frame["composition_offset_ticks"] = (presentation_pos - decode_row + 1) * tick_step
        frame["eof_ns"] = eof_by_position[presentation_pos]
    frames[0]["is_keyframe"] = first_is_keyframe
    if not first_is_keyframe:
        rows[0]["metadata"]["keyframe_count"] -= 1
    write_index_rows(rows, config.input.mp4_index_uri)

    plans = pa.Table.from_pylist(
        span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config),
        schema=PLANNING_RESULT_SCHEMA,
    )
    work = group_episode_plans(plans)
    assert len(work) == 1
    assert len(work["episode_plans"][0].as_py()) == 2

    outcomes = LocalPipeline(config=config).process(work)
    camera_rows = [r for r in outcomes.to_pylist() if r["sensor_type"] == "camera"]
    if first_is_keyframe:
        assert [r["status"] for r in camera_rows] == ["success", "success"]
        assert output_index_record(camera_rows[0])["source_frame_ids"] == list(range(1, 31))
        assert output_index_record(camera_rows[0])["source_timestamps_ns"] == eof_by_position[:30]
        assert output_index_record(camera_rows[1])["source_frame_ids"] == [0, *range(31, 60)]
        assert output_index_record(camera_rows[1])["source_timestamps_ns"] == eof_by_position[30:]
        assert capfd.readouterr().err == ""
    else:
        assert [r["status"] for r in camera_rows] == ["success", "failure"]
        assert output_index_record(camera_rows[0])["source_frame_ids"] == list(range(1, 31))
        assert output_index_record(camera_rows[0])["source_timestamps_ns"] == eof_by_position[:30]
        assert "NoPrecedingKeyframeError" in camera_rows[1]["failures_json"]
        assert "sample_and_encode" in capfd.readouterr().err


def test_assembly_accepts_identical_replay_and_rejects_changed_descriptors(
    sensor_work: tuple[ResolvedMultimodalSplitConfig, pa.Table],
) -> None:
    """At-least-once delivery cannot duplicate canonical views or hide conflicting sensor results."""
    config, work = sensor_work
    outcomes = LocalPipeline(config=config).process(work)
    episode_id = outcomes["episode_id"][0].as_py()
    batch = outcomes.filter(pa.compute.equal(outcomes["episode_id"], episode_id))
    replay = pa.concat_tables([batch, batch])
    assert publication.assemble_sensor_outcomes(replay)["assembly_status"].to_pylist() == ["complete"]
    rows = replay.to_pylist()
    camera = next(r for r in reversed(rows) if r["sensor_type"] == "camera")
    camera["media_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Conflicting outcomes"):
        publication.assemble_sensor_outcomes(pa.Table.from_pylist(rows, schema=batch.schema))


@pytest.mark.parametrize("defect", ["facts", "unexpected_sensor", "nonterminal"])
def test_assembly_validates_outcomes_even_when_an_episode_is_incomplete(
    sensor_work: tuple[ResolvedMultimodalSplitConfig, pa.Table], defect: str
) -> None:
    """Missing sensor outcomes must not bypass validation of the rows that did arrive."""
    config, work = sensor_work
    rows = LocalPipeline(config=config).process(work).slice(0, 1).to_pylist()
    row = {**rows[0], "sensor_type": "camera", "sensor_key": "front", "status": "failure"}
    if defect == "facts":
        row["start_ns"] += 1
        expected = "planning expectation"
    elif defect == "unexpected_sensor":
        row["sensor_key"] = "unknown"
        expected = "Unexpected sensor"
    else:
        row["status"] = "encoded"
        expected = "Nonterminal"
    with pytest.raises(ValueError, match=expected):
        publication.assemble_sensor_outcomes(pa.Table.from_pylist([*rows, row], schema=SENSOR_OUTCOME_SCHEMA))


def test_truncated_sdk_body_retries_and_preserves_every_episode(
    sensor_work: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A truncated S3 response reopens the source and completes the affected group."""
    config, groups = sensor_work
    opens = []
    bodies = []

    def open_source(uri: str, **_kwargs: object) -> RangeReader:
        data = Path(uri).read_bytes()
        opens.append(uri)

        def open_range(start: int, end: int) -> StreamingBody:
            payload = data[start:end] if bodies else data[start : start + 1]
            body = io.BytesIO(payload)
            bodies.append(body)
            return StreamingBody(body, end - start)

        return RangeReader(len(data), open_range, buffer_size=8192)

    monkeypatch.setattr(processing, "open_range_reader", open_source)
    monkeypatch.setattr(storage, "_STORAGE_RETRY_WAIT", tenacity.wait_none())
    result = LocalPipeline(config=config)(groups)
    assert result["assembly_status"].to_pylist() == ["complete"] * 4
    assert result["camera_clips_written"].to_pylist() == [1] * 4
    assert result["failures_json"].to_pylist() == [None] * 4
    assert len(opens) == 2
    assert all(body.closed for body in bodies)
    assert "Storage operation failed; retrying" in capfd.readouterr().err


def test_read_outage_returns_terminal_failures_for_every_planned_episode(
    sensor_work: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Exhausted reads preserve expectation rows and one diagnostic per affected episode."""
    config, work = sensor_work
    read = Mock(side_effect=EndpointConnectionError(endpoint_url="https://unavailable.invalid"))
    monkeypatch.setattr(processing, "open_range_reader", read)
    monkeypatch.setattr(storage, "_STORAGE_RETRY_WAIT", tenacity.wait_none())
    with pytest.raises(EndpointConnectionError):
        LocalPipeline(config=config)(work)
    assert read.call_count == 3
    assert "Storage operation failed" in capfd.readouterr().err


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_pipeline_splits_all_supported_modalities(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    make_ego_mcap: Callable[..., Path],
    make_imu_mcap: Callable[..., Path],
    make_gps_mcap: Callable[..., Path],
) -> None:
    """One splitter produces synchronized camera, GPS, IMU, and trajectory artifacts."""
    session = make_session(tmp_path / "input", "session", frames=150)
    make_ego_mcap(session, count=501)
    make_imu_mcap(session, count=626)
    make_gps_mcap(session, count=6)
    config = make_config(
        session.parent,
        tmp_path / "output",
        mcap_sensors={"ego": "ego/egotrajectory.mcap"},
        imu_sensors={"imu": "imu/imu.mcap"},
        gps_sensors={"gps": "gps/gps.mcap"},
    )
    summary = pipeline.run_config(config)
    assert summary["episodes_newly_published"] == 5
    assert summary["episodes_dropped"] == 0
    assert summary["sensor_clips_written"] == 15
    for episode in lance.dataset(config.output.episodes_lance_uri).to_table().to_pylist():
        assert {s["sensor_type"] for s in episode["sensor_media"]} == {"gps", "imu", "egotrajectory"}


def test_planning_diagnostics_survive_without_emitting_an_episode(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A session with no cameras retains its diagnostics without decoding or uploading media."""
    root = tmp_path / "input"
    session = root / "empty"
    session.mkdir(parents=True)
    config = make_config(root, tmp_path / "output")
    groups = plan_episodes_batch(
        pa.table({"source_session_id": ["empty"], "session_uri": [str(session)]}), config=config
    )
    assert groups["episode_plans"].to_pylist() == [[]]
    read = Mock(side_effect=AssertionError("planning diagnostics must not read media"))
    monkeypatch.setattr(processing, "open_range_reader", read)
    assembled = LocalPipeline(config=config)(groups).to_pylist()[0]
    assert assembled["assembly_status"] == "session"
    assert assembled["episode_id"] is None
    assert assembled["camera_clips_written"] == 0
    assert "InputDataError" in assembled["failures_json"]
    read.assert_not_called()
    assert "open_sensor" in capfd.readouterr().err


@pytest.mark.parametrize("target", ["media", "index"])
@pytest.mark.parametrize("lost_response", [False, True])
def test_mcap_media_and_index_publication_replays_without_replacement(
    sensor_work: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    *,
    lost_response: bool,
) -> None:
    """Interrupt either write, replay the pair, and reject conflicting existing bytes."""
    config, _ = sensor_work
    media, index = tmp_path / "clip.mcap", tmp_path / "clip.mcap.index.arrow"
    interrupted = media if target == "media" else index
    write = processing.write_if_absent

    def fail(location: str, payload: bytes, **kwargs: Any) -> bool:  # noqa: ANN401 -- transport boundary
        if location == str(interrupted):
            if lost_response:
                write(location, payload, **kwargs)
            msg = "interrupted upload"
            raise OSError(msg)
        return write(location, payload, **kwargs)

    actor = processing.EpisodeSplitter(config=config)
    monkeypatch.setattr(processing, "write_if_absent", fail)
    with pytest.raises(OSError, match="interrupted upload"):
        actor._publish_mcap(str(media), b"media", str(index), b"index")
    assert interrupted.exists() is lost_response
    if target == "index":
        assert media.read_bytes() == b"media"
    monkeypatch.setattr(processing, "write_if_absent", write)
    actor._publish_mcap(str(media), b"media", str(index), b"index")
    assert (media.read_bytes(), index.read_bytes()) == (b"media", b"index")
    interrupted.write_bytes(b"conflict")
    with pytest.raises(ValueError, match="already exists with different bytes"):
        actor._publish_mcap(str(media), b"media", str(index), b"index")
    assert interrupted.read_bytes() == b"conflict"
