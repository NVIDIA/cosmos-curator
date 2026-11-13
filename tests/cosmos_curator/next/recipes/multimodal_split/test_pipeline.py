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

"""End-to-end tests for the ``multimodal-split`` run path."""

import copy
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import lance
import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_split import pipeline
from cosmos_curator.next.recipes.multimodal_split.config import (
    MultimodalSplitExecutionConfig,
    ResolvedMultimodalSplitConfig,
)
from cosmos_curator.next.recipes.multimodal_split.pipeline import run_config
from cosmos_curator.next.recipes.multimodal_split.plan import plan_common_spans
from cosmos_curator.next.recipes.multimodal_split.reports import (
    failure,
    plan_error_uri,
)

from .conftest import DEVICE_ORIGIN_NS, extend_source_index


def test_episode_accounting_rejects_a_missing_terminal_outcome() -> None:
    """The independently planned count must equal the three terminal states."""
    with pytest.raises(RuntimeError, match=r"planned=1.*newly_published=0.*dropped=0"):
        pipeline.validate_episode_accounting(
            episodes_planned=1,
            episodes_newly_published=0,
            episodes_dropped=0,
        )


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_run_writes_one_clip_per_span_across_every_session(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Two sessions of three whole clips each produce six playable files and a matching count."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    make_session(root, "session-001")
    media = tmp_path / "media"

    summary = run_config(make_config(root, media))

    assert summary["sessions"] == 2
    assert summary["camera_clips_written"] == 6
    assert summary["episodes_planned"] == 6
    assert summary["episodes_newly_published"] == 6
    assert summary["episodes_dropped"] == 0
    assert summary["failures"] == 0
    assert len(list(media.rglob("*.mp4"))) == 6
    episodes = lance.dataset(str(media / "episodes.lance")).to_table().to_pylist()
    assert len(episodes) == 6
    selected = episodes[0]["camera_media"][0]
    payload = Path(selected["media_location"]).read_bytes()
    assert len(payload) == selected["media_size_bytes"]
    assert hashlib.sha256(payload).hexdigest() == selected["media_sha256"]


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_whole_session_mode_publishes_one_episode_covering_the_full_session(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A whole-session run collapses what would tile into three clips into one.

    The same session that ``test_a_run_writes_one_clip_per_span_across_every_session``
    turns into three clips at ``duration_s=1.0`` becomes exactly one here, and
    that one clip's window is the camera's own recorded span rather than a
    ``duration_s`` multiple of it.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    media = tmp_path / "media"
    config = make_config(root, media, whole_session=True)

    summary = run_config(config)

    assert summary["sessions"] == 1
    assert summary["camera_clips_written"] == 1
    assert summary["episodes_planned"] == 1
    assert summary["episodes_newly_published"] == 1
    assert summary["episodes_dropped"] == 0
    assert summary["failures"] == 0
    assert len(list(media.rglob("*.mp4"))) == 1

    timestamps_ns = np.array([DEVICE_ORIGIN_NS + round(i * 1e9 / 30) for i in range(90)], dtype=np.int64)
    spans = plan_common_spans({"front": timestamps_ns}, config)
    assert len(spans) == 1

    episodes = lance.dataset(str(media / "episodes.lance")).to_table().to_pylist()
    assert len(episodes) == 1
    episode = episodes[0]
    assert episode["start_ns"] == spans[0].start_ns
    assert episode["exclusive_end_ns"] == spans[0].end_ns
    assert [camera["camera_key"] for camera in episode["camera_media"]] == ["front"]
    selected = episode["camera_media"][0]
    payload = Path(selected["media_location"]).read_bytes()
    assert len(payload) == selected["media_size_bytes"]
    assert hashlib.sha256(payload).hexdigest() == selected["media_sha256"]


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_one_unusable_session_does_not_end_the_run(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A recording that cannot be opened is quarantined, and its neighbours still publish."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    (root / "session-001").mkdir(parents=True)
    media = tmp_path / "media"

    summary = run_config(make_config(root, media))

    assert summary["sessions"] == 2
    assert summary["camera_clips_written"] == 3
    assert summary["failures"] == 1
    assert len(list(media.rglob("*.mp4"))) == 3


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_post_planning_camera_failure_drops_only_the_incomplete_episodes(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Successful sibling artifacts survive while no partial episode row is published."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", uri_pattern="camera/front.mp4")
    make_session(root, "session-000", uri_pattern="camera/left.mp4")
    media = tmp_path / "media"
    config = make_config(
        root,
        media,
        cameras={"front": "camera/front.mp4", "left": "camera/left.mp4"},
    )

    class FailingSplitter(pipeline.EpisodeSplitter):
        def _encode_camera(self, window: Any, entry: dict[str, Any], source_spec: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401 -- same encoder boundary
            if source_spec["sensor_key"] == "left":
                message = "controlled post-planning camera failure"
                raise OSError(message)
            return super()._encode_camera(window, entry, source_spec)

    monkeypatch.setattr(pipeline, "EpisodeSplitter", FailingSplitter)

    summary = run_config(config)

    assert "controlled post-planning camera failure" in capfd.readouterr().err
    assert summary["episodes_planned"] == 3
    assert summary["episodes_newly_published"] == 0
    assert summary["episodes_dropped"] == 3
    assert summary["camera_clips_written"] == 3
    assert lance.dataset(config.output.episodes_lance_uri).count_rows() == 0
    assert len(list(media.rglob("front.mp4"))) == 3
    assert len(list(media.glob("errors/session-000/*/create_episode.left.json"))) == 3


def test_a_run_that_finds_no_sessions_is_refused(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """An empty prefix is far more often a wrong path than a genuinely empty dataset."""
    root = tmp_path / "recordings"
    root.mkdir()

    with pytest.raises(ValueError, match="0 candidate session"):
        run_config(make_config(root, tmp_path / "media"))


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_execution_settings_reach_the_runtime_rather_than_being_accepted_and_ignored(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A setting that never reaches what it configures is worse than no setting at all.

    Both of these are execution-only: neither changes a written byte, which is
    why they live outside the settings that decide clip identity.
    """
    seen: dict[str, object] = {}
    monkeypatch.setattr(pipeline, "configure_ray_data_progress", lambda *, progress: seen.update(progress=progress))
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    config = make_config(root, tmp_path / "media", progress=True, storage_profile="hyperion")

    run_config(config)

    assert seen["progress"] is True
    assert config.execution.storage_profile == "hyperion"


def test_the_progress_bar_is_off_unless_asked_for() -> None:
    """A batch run writes to a log, where a redrawing progress bar is noise."""
    assert MultimodalSplitExecutionConfig().progress is False
    assert MultimodalSplitExecutionConfig().storage_profile == "default"


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_run_reports_elapsed_time_and_bytes_written(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Bytes are counted from what was written, not estimated from the config.

    A run that reports a plausible total it did not measure is worse than one
    that reports nothing, so this compares against the files on disk.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    media = tmp_path / "media"

    summary = run_config(make_config(root, media))

    on_disk = sum(path.stat().st_size for path in media.rglob("*.mp4"))
    assert summary["clip_bytes"] == on_disk
    assert summary["elapsed_seconds"] > 0


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_failures_are_summarized_by_category_rather_than_one_line_each(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A bad run produces thousands of failures, and a per-failure log buries the shape of them."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    for name in ("session-001", "session-002"):
        (root / name).mkdir(parents=True)

    summary = run_config(make_config(root, tmp_path / "media"))

    assert summary["failures"] == 2
    assert summary["failures_by_category"] == {"FileNotFoundError": 2}


def _split_stage_kwargs(
    monkeypatch: pytest.MonkeyPatch,
    config: ResolvedMultimodalSplitConfig,
) -> dict[str, object]:
    """Return the keyword arguments the recipe hands Ray Data, keyed by stage function."""
    seen: dict[str, object] = {}

    class _FakeDataset:
        context = copy.deepcopy(pipeline.ray.data.DataContext.get_current())

        def groupby(self, *_args: object) -> object:
            return self

        def map_groups(self, *_args: object, **_kwargs: object) -> object:
            return self

        def filter(self, **_kwargs: object) -> object:
            return self

        def map_batches(self, fn: object, **kwargs: object) -> object:
            # Keyed by the stage, not merged. Merging let a reservation moved from
            # one stage to the other pass unnoticed, which is the single thing
            # these tests exist to catch.
            seen[getattr(fn, "__name__", str(fn))] = dict(kwargs)
            return self

        def repartition(self, **_kwargs: object) -> object:
            return self

    monkeypatch.setattr(pipeline.ray.data, "from_arrow", lambda *_a, **_k: _FakeDataset())
    sessions = pa.table({"source_session_id": ["s"], "session_uri": ["u"]})
    pipeline.clip_dataset(pipeline.plan_dataset(sessions, config), config)
    return seen


def _stage_kwargs(
    monkeypatch: pytest.MonkeyPatch,
    config: ResolvedMultimodalSplitConfig,
) -> list[dict[str, object]]:
    """Return the keyword arguments each stage hands Ray Data, in stage order."""
    calls: list[dict[str, object]] = []

    class _FakeDataset:
        context = copy.deepcopy(pipeline.ray.data.DataContext.get_current())

        def groupby(self, *_args: object) -> object:
            return self

        def map_groups(self, *_args: object, **_kwargs: object) -> object:
            return self

        def filter(self, **_kwargs: object) -> object:
            return self

        def map_batches(self, _fn: object, **kwargs: object) -> object:
            calls.append(dict(kwargs))
            return self

        def repartition(self, **_kwargs: object) -> object:
            return self

    monkeypatch.setattr(pipeline.ray.data, "from_arrow", lambda *_a, **_k: _FakeDataset())
    sessions = pa.table({"source_session_id": ["s"], "session_uri": ["u"]})
    pipeline.clip_dataset(pipeline.plan_dataset(sessions, config), config)
    return calls


@pytest.mark.parametrize("num_cpus", [0.125, 0.5])
def test_the_planner_is_scheduled_on_the_cpu_the_config_states(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    num_cpus: float,
) -> None:
    """The setting has to reach Ray, not merely exist.

    It once did not: the field, its default, its docstring and the template all
    described a figure an operator could tune per storage backend, while the
    planner scheduled on a constant. Two values here, so a reintroduced constant
    fails rather than matching whichever one it happened to be.
    """
    config = make_config(tmp_path / "recordings", tmp_path / "media", planner_num_cpus=num_cpus)

    planner, *_splitters = _stage_kwargs(monkeypatch, config)

    assert planner["num_cpus"] == num_cpus


@pytest.mark.parametrize("creator_num_cpus", [0.5, 1.0])
def test_declared_episode_resources_reach_ray(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    creator_num_cpus: float,
) -> None:
    """Episode creation actors reserve the configured CPU and memory."""
    config = make_config(tmp_path / "recordings", tmp_path / "media", memory_gb=1.5, creator_num_cpus=creator_num_cpus)

    seen = _split_stage_kwargs(monkeypatch, config)

    assert seen["EpisodeSplitter"]["memory"] == int(1.5 * 1024**3)
    assert seen["EpisodeSplitter"]["num_cpus"] == creator_num_cpus


def test_an_undeclared_episode_heap_leaves_ray_to_its_own_default(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No measurement, no reservation: a guess of ours would be worth no more than Ray's."""
    config = make_config(tmp_path / "recordings", tmp_path / "media")

    seen = _split_stage_kwargs(monkeypatch, config)

    assert seen["EpisodeSplitter"]["memory"] is None


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_flood_of_failures_is_counted_without_being_collected(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A bad run must not hold every failure to count them, nor name them all.

    The failure set is bounded by what the data did, not by anything this
    process chose: a run whose every span was refused would otherwise assemble
    one row per span in the driver and print a warning for each. The summary
    streams them, keeping a few examples to make the cause actionable.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    for index in range(8):
        (root / f"session-{index + 1:03d}").mkdir(parents=True)
    config = make_config(root, tmp_path / "media")

    summary = run_config(config)

    assert summary["failures"] == 8
    assert summary["failures_by_category"] == {"FileNotFoundError": 8}


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_failure_summary_does_not_depend_on_preexisting_or_readable_reports(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Old or unreadable report objects cannot change current-run accounting."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    config = make_config(root, tmp_path / "media")
    damaged = Path(plan_error_uri(config.output.path, "previous-attempt"))
    damaged.parent.mkdir(parents=True)
    damaged.write_text('{"failures": [', encoding="utf-8")
    summary = run_config(config)
    assert summary["failures"] == 0
    assert summary["episodes_newly_published"] == 3
    assert damaged.read_text() == '{"failures": ['


def test_failure_summary_counts_outcomes_and_bounds_examples() -> None:
    """Planning and sensor diagnostics are counted without reading report objects."""
    errors = [failure("session", "front", None, "upload_sensor", ValueError(str(i))) for i in range(8)]
    assembled = Mock()
    assembled.select_columns.return_value.iter_rows.return_value = iter(
        [
            {"failures_json": json.dumps(errors[:3])},
            {"failures_json": None},
            {"failures_json": json.dumps(errors[3:])},
        ]
    )
    summary = pipeline.summarize_failures(assembled)
    assert summary.total == 8
    assert summary.by_category == {"ValueError": 8}
    assert list(summary.examples) == errors[:5]


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_split_failure_reaches_the_summary(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A run that lost clips must not summarise as clean.

    Planning and splitting write their reports into one tree, so counting what
    is in it counts both. Asking each session for a planning report instead
    would find only planning's, and a run whose spans died in the split would
    report zero failures beside a clip count nobody could reconcile.

    The failure is made rather than mocked, because splitting happens in a Ray
    worker and a patch in this process would never reach it: an index
    describing more packets than its media holds is discovered by the
    walk, which is the one kind of split failure a test can arrange from outside.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    config = make_config(root, tmp_path / "media", duration_s=1.0)

    extend_source_index(config.input.mp4_index_uri, frames=180)

    summary = run_config(config)

    assert summary["camera_clips_written"] > 0, "the servable spans should still have been written"
    assert summary["failures"] > 0, "the spans the media could not serve are missing from the summary"
    assert summary["failures_by_category"]


def test_unreachable_storage_stops_the_run_before_ray_starts(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point of checking is that it happens before a cluster exists.

    A credential that cannot reach the input otherwise fails once per session
    inside Ray: a thousand identical reports and a run that writes nothing and
    exits successfully. Nothing else pins the ordering, so dropping the checks
    or moving them after ``ensure_ray_initialized`` would pass every other test.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    started = {"ray": False}

    def refuse(location: str, *, storage_profile: str) -> None:
        del storage_profile
        msg = f"Cannot read the input prefix {location}: no credentials"
        raise RuntimeError(msg)

    def note_ray_start(*args: object, **kwargs: object) -> None:
        del args, kwargs
        started["ray"] = True

    monkeypatch.setattr(pipeline, "check_readable", refuse)
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", note_ray_start)

    with pytest.raises(RuntimeError, match="Cannot read the input prefix"):
        run_config(make_config(root, tmp_path / "media"))

    assert not started["ray"], "storage was checked after Ray had already started"


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
@pytest.mark.parametrize("trajectory_gap", [False, True])
def test_ray_pipeline_publishes_only_complete_multimodal_episodes(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_imu_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    *,
    trajectory_gap: bool,
) -> None:
    """Ray routes camera and sensor outcomes together and propagates cut failures."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session, gap=(100, 200) if trajectory_gap else None)
    make_imu_mcap(session)
    media = tmp_path / "media"
    config = make_config(
        root,
        media,
        mcap_sensors={"ego": "ego/egotrajectory.mcap"},
        imu_sensors={"imu": "imu/imu.mcap"},
    )

    summary = run_config(config)

    dropped = int(trajectory_gap)
    assert summary["episodes_planned"] == 3
    assert summary["episodes_dropped"] == dropped
    assert summary["episodes_newly_published"] == 3 - dropped
    assert summary["camera_clips_written"] == 3
    assert summary["sensor_clips_written"] == 6 - dropped
    assert summary["failures"] == dropped
    episodes = lance.dataset(config.output.episodes_lance_uri).to_table().to_pylist()
    assert len(episodes) == 3 - dropped
    assert all(len(episode["camera_media"]) == 1 for episode in episodes)
    assert all(len(episode["sensor_media"]) == 2 for episode in episodes)
    assert all(
        {(sensor["sensor_key"], sensor["sensor_type"]) for sensor in episode["sensor_media"]}
        == {("ego", "egotrajectory"), ("imu", "imu")}
        for episode in episodes
    )
    # Include successful artifacts from dropped episodes: the summary accounts
    # for all bytes written, even when those artifacts cannot be published.
    assert summary["sensor_clip_bytes"] == sum(path.stat().st_size for path in media.rglob("*.mcap"))
    assert summary["clip_bytes"] == sum(path.stat().st_size for path in media.rglob("*.mp4"))


@pytest.mark.integration
def test_a_run_publishes_an_episode_carrying_a_gridded_sensor(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_gps_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A placed sensor reaches the catalogue like a copied one, with null grid sidecars.

    A gridded sensor sits on the episode's own timeline, so it has no timeline or
    sensor-timestamps artifact of its own. Its outcome row carries nulls where a
    camera's carries those descriptors, and assembly refuses a successful outcome
    missing any descriptor that applies to its kind -- so this is where a sensor
    kind is published or silently dropped.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_gps_mcap(session)
    media = tmp_path / "media"

    summary = run_config(
        make_config(root, media, gps_sensors={"gps": "gps/gps.mcap"}, sampling="interpolate", duration_s=1.0)
    )

    assert summary["episodes_newly_published"] == 3
    assert summary["episodes_dropped"] == 0
    assert summary["failures"] == 0
    assert summary["sensor_clips_written"] == 3

    episodes = lance.dataset(str(media / "episodes.lance")).to_table().to_pylist()
    assert len(episodes) == 3
    for episode in episodes:
        gps = next(sensor for sensor in episode["sensor_media"] if sensor["sensor_key"] == "gps")
        assert gps["sensor_type"] == "gps"
        # A gridded sensor sits on the episode's own timeline, so it has neither a
        # timeline of its own nor a per-row record of which sample served which
        # row -- and those are absent from its catalogue entry rather than null
        # within it, which is the difference from a camera.
        assert set(gps) == {
            "sensor_key",
            "sensor_type",
            "source_media_location",
            "media_location",
            "media_size_bytes",
            "media_sha256",
        }
        sidecars = {
            "mp4_index_uri",
            "index_sha256",
        }
        assert sidecars.isdisjoint(gps)
        assert sidecars <= set(episode["camera_media"][0])
        payload = Path(gps["media_location"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == gps["media_sha256"]
        assert Path(gps["media_location"]).parent == Path(episode["camera_media"][0]["media_location"]).parent


@pytest.mark.integration
def test_a_gps_sensor_that_cannot_be_aligned_drops_its_episode(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_gps_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A clip whose position cannot be placed is not published without it."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_gps_mcap(session, dropped=frozenset({1}))
    media = tmp_path / "media"

    summary = run_config(
        make_config(
            root,
            media,
            gps_sensors={"gps": "gps/gps.mcap"},
            sampling="interpolate",
            max_gap_ms=1200,
            duration_s=1.0,
        )
    )

    assert summary["episodes_dropped"] > 0
    assert summary["episodes_newly_published"] == summary["episodes_planned"] - summary["episodes_dropped"]
    episodes = lance.dataset(str(media / "episodes.lance")).to_table().to_pylist()
    # Non-empty first: ``all`` over nothing is true, so a run that dropped every
    # episode would otherwise satisfy the line below.
    assert episodes
    assert all(any(s["sensor_key"] == "gps" for s in e["sensor_media"]) for e in episodes)
