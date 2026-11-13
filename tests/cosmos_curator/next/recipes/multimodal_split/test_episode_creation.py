# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Episode groups share camera reads while preserving independent episode results."""

import asyncio
import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest
import ray

from cosmos_curator.core.sensors.utils import video
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split import pipeline, processing
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.grids import sampling_grid_ns
from cosmos_curator.next.recipes.multimodal_split.plan import PLANNING_RESULT_SCHEMA, group_episode_plans, span_planner
from cosmos_curator.next.recipes.multimodal_split.publication import write_episode_reports
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA

from .conftest import (
    LocalPipeline,
    output_index_record,
    selected_source_timestamps,
    sensor_plans,
    split_sensor,
)


def test_plans_have_one_interval_and_all_sensors_without_full_timelines(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A single session fans out into compact, complete episode work items."""
    session = make_session(tmp_path / "sessions", "one")
    make_ego_mcap(session)
    config = make_config(session.parent, tmp_path / "clips", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    plans = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)
    table = pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA)
    assert table.num_rows == 3
    assert len({row["episode_id"] for row in plans}) == 3
    for row in plans:
        assert row["episode"]["planned_camera_keys"] == ["front"]
        assert row["episode"]["planned_sensor_keys"] == ["ego"]
        assert [sensor["sensor_key"] for sensor in row["sources"]] == ["front", "ego"]
        assert all("timeline_ns" not in sensor for sensor in row["sources"])
        camera = row["sources"][0]
        assert camera["mp4_index_uri"] == config.input.mp4_index_uri
        assert len(camera["timeline_sha256"]) == 64


@pytest.mark.parametrize("grouped", [False, True])
def test_episode_creation_matches_session_sensor_processing(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_gps_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    *,
    grouped: bool,
) -> None:
    """Frame repetition, indexed clocks, GPS alignment and MCAP brackets agree byte for byte."""
    session = make_session(tmp_path / "sessions", "one", fps=10, frames=30)
    make_session(session.parent, session.name, uri_pattern="camera/left.mp4", frames=90)
    make_ego_mcap(session, rate_hz=100, count=301)
    make_gps_mcap(session, rate_hz=2, count=7)
    baseline_config = make_config(
        session.parent,
        tmp_path / "baseline",
        max_delta_s=0.1,
        cameras={"front": "camera/front.mp4", "left": "camera/left.mp4"},
        mcap_sensors={"ego": "ego/egotrajectory.mcap"},
        gps_sensors={"gps": "gps/gps.mcap"},
        sampling="interpolate",
    )
    item = {"source_session_id": session.name, "session_uri": str(session)}
    baseline = {}
    for sensor_plan in sensor_plans(item, config=baseline_config):
        cut = split_sensor
        for outcome in cut(sensor_plan, config=baseline_config):
            assert outcome["status"] == "success"
            baseline[outcome["split_clip_id"], outcome["sensor_key"]] = outcome
    config = baseline_config.model_copy(
        update={"output": baseline_config.output.model_copy(update={"path": str(tmp_path / "episodes")})}
    )
    plans = span_planner(item, config=config)
    assert len(plans) == 3
    results = (
        LocalPipeline(config=config)(
            group_episode_plans(pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA))
        ).to_pylist()
        if grouped
        else [
            LocalPipeline(config=config)(
                group_episode_plans(pa.Table.from_pylist([plan], schema=PLANNING_RESULT_SCHEMA))
            ).to_pylist()[0]
            for plan in reversed(plans)
        ]
    )
    for result in results:
        assert result["assembly_status"] == "complete"
        assert [media["camera_key"] for media in result["camera_media"]] == ["front", "left"]
        assert [media["sensor_key"] for media in result["sensor_media"]] == ["ego", "gps"]
        for media in result["camera_media"] + result["sensor_media"]:
            key = media.get("camera_key", media.get("sensor_key"))
            expected = baseline[result["split_clip_id"], key]
            assert media["media_sha256"] == expected["media_sha256"]
            assert Path(media["media_location"]).read_bytes() == Path(expected["media_location"]).read_bytes()
            if key in ("front", "left"):
                assert selected_source_timestamps(media) == selected_source_timestamps(expected)
                record = output_index_record(media)
                assert (
                    record["alignment_timestamps_ns"]
                    == sampling_grid_ns(
                        Span(start_ns=result["start_ns"], end_ns=result["exclusive_end_ns"]), config
                    ).tolist()
                )
        manifest = json.loads((Path(result["camera_media"][0]["media_location"]).parent / "clip.json").read_text())
        assert manifest["camera_alignment_fields"] == {"front": "eof_ns", "left": "eof_ns"}


def test_later_episode_seeks_to_its_preceding_keyframe(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Creating a later interval sends no earlier GOP packets to the actual decoder."""
    session = make_session(tmp_path / "sessions", "one", gop_size=15)
    config = make_config(session.parent, tmp_path / "clips")
    plans = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)
    starts = []
    real_packets = video.iter_indexed_video_packets

    def record_packets(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- transparent decoder spy
        starts.append(int(args[1].offset[kwargs["start_decode_index"]]))
        return real_packets(*args, **kwargs)

    monkeypatch.setattr(video, "iter_indexed_video_packets", record_packets)
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans[-1:], schema=PLANNING_RESULT_SCHEMA))
    ).to_pylist()[0]
    assert result["assembly_status"] == "complete"
    assert len(starts) == 1
    source_frames = lance.dataset(config.input.mp4_index_uri).to_table().to_pylist()[0]["frames"]
    assert starts[0] == source_frames[60]["offset"]
    assert len(selected_source_timestamps(result["camera_media"][0])) == 30


def test_creation_reports_for_sibling_episodes_do_not_overwrite(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """One unreadable source yields separate episode reports and dropped results."""
    session = make_session(tmp_path / "sessions", "one")
    config = make_config(session.parent, tmp_path / "clips")
    plans = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)
    (session / "camera/front.mp4").unlink()
    for plan in plans:
        batch = LocalPipeline(config=config)(
            group_episode_plans(pa.Table.from_pylist([plan], schema=PLANNING_RESULT_SCHEMA))
        )
        result = batch.to_pylist()[0]
        assert result["assembly_status"] == "dropped"
        write_episode_reports(batch, output_path=config.output.path, storage_profile="default")
    reports = list(Path(config.output.path).glob("errors/one/*/create_episode.front.json"))
    assert len(reports) == 3
    assert {json.loads(path.read_text())["clip_id"] for path in reports} == {
        plan["episode"]["clip_id"] for plan in plans
    }
    assert "Failed session" in capfd.readouterr().err


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_two_episode_groups_from_one_session_encode_concurrently(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Actual encoders on distinct Ray workers overlap, starting from one planner block."""
    session = make_session(tmp_path / "sessions", "one", frames=240)
    config = make_config(session.parent, tmp_path / "clips", memory_gb=0.1, creator_num_cpus=0.5)

    @ray.remote(num_cpus=0)
    class EncoderBarrier:
        def __init__(self) -> None:
            self.entered: set[int] = set()
            self.ready = asyncio.Event()

        async def enter(self, pid: int) -> None:
            self.entered.add(pid)
            if len(self.entered) >= 2:
                self.ready.set()
            await asyncio.wait_for(self.ready.wait(), timeout=45)

        def workers(self) -> list[int]:
            return list(self.entered)

    barrier = EncoderBarrier.remote()

    class ObservedSplitter(pipeline.EpisodeSplitter):
        def _encode_camera(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401 -- transparent encoder spy
            ray.get(barrier.enter.remote(os.getpid()), timeout=50)
            return super()._encode_camera(*args, **kwargs)

    monkeypatch.setattr(pipeline, "EpisodeSplitter", ObservedSplitter)
    try:
        summary = pipeline.run_config(config)
        assert summary["sessions"] == 1
        assert summary["episodes_newly_published"] == 8
        assert summary["episodes_dropped"] == 0
        assert summary["failures"] == 0
        assert len(ray.get(barrier.workers.remote())) == 2
        assert len(list(Path(config.output.path).rglob("*.mp4"))) == 8
    finally:
        ray.kill(barrier)


def test_changed_indexed_clock_is_refused_before_encoding(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Fingerprints retain the previous planning-to-creation timestamp consistency check."""
    session = make_session(tmp_path / "sessions", "one")
    config = make_config(session.parent, tmp_path / "clips")
    plans = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)
    dataset = lance.dataset(config.input.mp4_index_uri)
    rows = dataset.to_table().to_pylist()
    rows[0]["frames"][0]["eof_ns"] += 1
    lance.write_dataset(pa.Table.from_pylist(rows, schema=dataset.schema), config.input.mp4_index_uri, mode="overwrite")

    def unexpected_encode(*_args: object, **_kwargs: object) -> int:
        pytest.fail("a changed camera timeline must not reach encoding")

    monkeypatch.setattr(processing, "encode_frames_to_path", unexpected_encode)
    batch = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans[:1], schema=PLANNING_RESULT_SCHEMA))
    )
    result = batch.to_pylist()[0]
    assert result["assembly_status"] == "dropped"
    write_episode_reports(batch, output_path=config.output.path, storage_profile="default")
    reports = list(Path(config.output.path).glob("errors/one/*/create_episode.front.json"))
    assert len(reports) == 1
    assert "timestamps changed since planning" in reports[0].read_text()
    assert "Failed session" in capfd.readouterr().err


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_creation_finishes_while_another_session_is_still_planning(  # noqa: C901 -- coordinated planning barrier probe
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow planner waits for a completed sibling episode, exposing any global planning barrier."""
    root = tmp_path / "sessions"
    make_session(root, "fast", frames=30)
    make_session(root, "slow", frames=30)
    config = make_config(root, tmp_path / "clips", memory_gb=0.1)

    @ray.remote(num_cpus=0)
    class PlanningGate:
        def __init__(self) -> None:
            self.slow_started = asyncio.Event()
            self.episode_created = asyncio.Event()
            self.calls: list[str] = []
            self.events: list[str] = []

        async def planning(self, session: str) -> None:
            self.calls.append(session)
            if session == "slow":
                self.events.append("slow planning started")
                self.slow_started.set()
                await asyncio.wait_for(self.episode_created.wait(), timeout=40)
                self.events.append("slow planning released")
            else:
                await asyncio.wait_for(self.slow_started.wait(), timeout=40)

        def created(self) -> None:
            self.events.append("episode created")
            self.episode_created.set()

        def snapshot(self) -> tuple[list[str], list[str]]:
            return self.calls, self.events

    gate = PlanningGate.remote()
    real_planner = pipeline.plan_episodes_batch

    def gated_planner(sessions: pa.Table, **kwargs: Any) -> pa.Table:  # noqa: ANN401 -- forward planner options
        for session in sessions["source_session_id"].to_pylist():
            ray.get(gate.planning.remote(session), timeout=45)
        return real_planner(sessions, **kwargs)

    class ObservedSplitter(pipeline.EpisodeSplitter):
        def __call__(self, batch: pa.Table) -> Iterator[pa.Table]:
            for result in super().__call__(batch):
                if "complete" in result["assembly_status"].to_pylist():
                    ray.get(gate.created.remote())
                yield result

    monkeypatch.setattr(pipeline, "plan_episodes_batch", gated_planner)
    monkeypatch.setattr(pipeline, "EpisodeSplitter", ObservedSplitter)
    try:
        summary = pipeline.run_config(config)
        calls, events = ray.get(gate.snapshot.remote())
        assert sorted(calls) == ["fast", "slow"]
        assert events[:3] == ["slow planning started", "episode created", "slow planning released"]
        assert summary["episodes_planned"] == summary["episodes_newly_published"] == 2
        assert summary["episodes_dropped"] == 0
        assert summary["failures"] == 0
        assert lance.dataset(config.output.episodes_lance_uri).count_rows() == 2
    finally:
        ray.kill(gate)


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_streamed_run_with_no_episode_plans_has_zero_accounting(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A refused session leaves an empty terminal stream and no canonical episodes."""
    root = tmp_path / "sessions"
    (root / "empty").mkdir(parents=True)
    config = make_config(root, tmp_path / "clips")
    summary = pipeline.run_config(config)
    assert "Failed for empty" in capfd.readouterr().err
    assert summary["episodes_planned"] == 0
    assert summary["episodes_newly_published"] == summary["episodes_dropped"] == 0
    assert summary["camera_clips_written"] == summary["sensor_clips_written"] == 0
    assert summary["failures"] == 1
    assert lance.dataset(config.output.episodes_lance_uri).count_rows() == 0


def test_populated_episode_table_is_refused_before_ray_or_artifact_writes(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without restart reconciliation, a published output requires a fresh destination."""
    session = make_session(tmp_path / "sessions", "one")
    config = make_config(session.parent, tmp_path / "clips")
    plans = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)
    first = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans[:1], schema=PLANNING_RESULT_SCHEMA))
    ).to_pylist()[0]
    dataset = lance.write_dataset(
        pa.Table.from_pylist([first], schema=EPISODE_SCHEMA), config.output.episodes_lance_uri
    )
    artifacts = {
        path: path.stat().st_mtime_ns
        for path in Path(first["camera_media"][0]["media_location"]).parent.rglob("*")
        if path.is_file()
    }

    def unexpected_ray() -> None:
        pytest.fail("a populated episode table must be refused before Ray starts")

    monkeypatch.setattr(pipeline, "ensure_ray_initialized", unexpected_ray)
    with pytest.raises(ValueError, match="fresh output path"):
        pipeline.run_config(config)
    assert {path: path.stat().st_mtime_ns for path in artifacts} == artifacts
    unchanged = lance.dataset(config.output.episodes_lance_uri)
    assert unchanged.version == dataset.version
    assert unchanged.count_rows() == 1
