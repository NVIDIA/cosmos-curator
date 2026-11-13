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

"""Tests for deciding which spans of a session every sensor can serve."""

import json
from collections.abc import Callable
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_split import plan as plan_module
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.plan import (
    PLANNING_RESULT_SCHEMA,
    first_uncovered,
    plan_common_spans,
    span_planner,
)
from cosmos_curator.next.recipes.multimodal_split.reports import plan_error_uri
from cosmos_curator.next.recipes.multimodal_split.storage import resolve_sensor_pattern

from .conftest import DEVICE_ORIGIN_NS, input_manifest_uri

_MS = 1_000_000
_EPOCH = 1_700_000_000 * 1_000_000_000


@pytest.mark.parametrize(
    ("offset_ns", "covered"),
    [
        (49 * _MS, True),
        # Exactly at the tolerance. The comparison is ``worst > max``, so equal
        # is covered -- and a flip to ``>=`` would pass every other test here,
        # which all sit well clear of the boundary.
        (50 * _MS, True),
        (50 * _MS + 1, False),
        (51 * _MS, False),
    ],
)
def test_the_tolerance_is_inclusive_at_its_boundary(offset_ns: int, *, covered: bool) -> None:
    """A frame exactly ``max_delta_s`` from a reference still serves that moment.

    Which way the boundary falls decides whether a rig at the edge of its
    tolerance yields clips or is refused, and nothing else in the suite pins it:
    every other case is a comfortable margin either side.
    """
    max_delta_ns = 50 * _MS
    references = np.array([_EPOCH, _EPOCH + 100 * _MS], dtype=np.int64)
    timeline = references + offset_ns

    missing = first_uncovered(references, {"front": timeline}, max_delta_ns)

    assert (missing is None) is covered
    if missing is not None:
        assert missing == ("front", offset_ns)


def test_multicamera_plans_count_each_episode_once(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Camera count does not duplicate episode rows or facts."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_session(root, "session-000", uri_pattern="camera/left.mp4")
    config = make_config(root, tmp_path / "media", cameras={"front": "camera/front.mp4", "left": "camera/left.mp4"})
    plans = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)
    table = pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA)
    assert table.num_rows == len({row["episode_id"] for row in plans}) == 3
    assert all(len(row["sources"]) == 2 for row in plans)


def test_a_missing_required_camera_refuses_the_whole_session(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A rig that promised a view and did not record it produces no clips at all.

    Not clips without that view: a clip is one moment across every view the rig
    promised, and a consumer reading a short one cannot tell a rig that has no
    left camera from a session where the left camera died.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    config = make_config(root, tmp_path / "media", cameras={"front": "camera/front.mp4", "left": "camera/left.mp4"})

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert results == []
    report = json.loads(Path(plan_error_uri(config.output.path, "session-000")).read_bytes())
    assert [entry["sensor_key"] for entry in report["failures"]] == ["left"]


def test_a_missing_optional_camera_leaves_the_session_planning(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A view declared optional is left out of the clip rather than refusing it.

    The episode's planned key list is what records the absence, so a consumer
    reads which views the clip actually holds instead of inferring it.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    config = make_config(
        root,
        tmp_path / "media",
        cameras={"front": "camera/front.mp4", "left": "camera/left.mp4"},
        optional_cameras=frozenset({"left"}),
    )

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert len(results) == 3
    assert all([source["sensor_key"] for source in row["sources"]] == ["front"] for row in results)
    assert all(row["episode"]["planned_camera_keys"] == ["front"] for row in results)
    assert not Path(plan_error_uri(config.output.path, "session-000")).exists()


def test_a_camera_missing_its_timeline_is_refused_without_an_alternative_clock(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A recording with video and no sensor timeline stays a broken camera by default."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000", sensor_timestamps=False)
    config = make_config(root, tmp_path / "media")

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert results == []
    report = json.loads(Path(plan_error_uri(config.output.path, "session-000")).read_bytes())
    assert [entry["sensor_key"] for entry in report["failures"]] == ["front"]


def test_a_camera_missing_its_timeline_falls_back_to_container_pts_when_allowed(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """An explicit indexed container clock can serve a camera without recorded sensor timestamps."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000", sensor_timestamps=False)
    config = make_config(root, tmp_path / "media", camera_alignment_fields={"front": ["eof_ns", "edited_pts_ns"]})

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert len(results) == 2
    assert not Path(plan_error_uri(config.output.path, "session-000")).exists()
    assert all([source["sensor_key"] for source in row["sources"]] == ["front"] for row in results)
    assert all(row["episode"]["timestamp_source"] == "container_pts" for row in results)


@pytest.mark.parametrize("fields", [["pts_ns", "eof_ns"], ["sof_ns", "moe_ns", "pts_ns"]])
def test_explicit_indexed_pts_precedes_a_sensor_clock(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    fields: list[str],
) -> None:
    """Indexed sensor timestamps must not override an earlier available PTS clock."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    config = make_config(root, tmp_path / "media", camera_alignment_fields={"front": fields})

    results = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)

    assert len(results) == 2
    assert results[0]["sources"][0]["camera_alignment_field"] == "pts_ns"
    assert results[0]["episode"]["start_ns"] == 0
    assert all(row["episode"]["timestamp_source"] == "container_pts" for row in results)


def test_a_camera_whose_container_pts_also_fails_is_an_open_sensor_failure(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A present camera with no usable index record reports an open_sensor failure."""
    root = tmp_path / "recordings"
    camera_path = root / "session-000" / "camera" / "front.mp4"
    camera_path.parent.mkdir(parents=True)
    camera_path.write_bytes(b"not a video container")
    config = make_config(root, tmp_path / "media", camera_alignment_fields={"front": ["eof_ns", "edited_pts_ns"]})

    results = span_planner(
        {"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config
    )

    assert results == []
    report = json.loads(Path(plan_error_uri(config.output.path, "session-000")).read_bytes())
    assert [entry["sensor_key"] for entry in report["failures"]] == ["front"]
    assert [entry["stage"] for entry in report["failures"]] == ["open_sensor"]


def test_an_invalid_indexed_timeline_never_falls_back(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """An invalid preferred indexed clock fails even when container PTS is next in the list."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    manifest = input_manifest_uri(root)
    table = lance.dataset(str(manifest)).to_table()
    rows = table.to_pylist()
    rows[0]["frames"][1]["eof_ns"] = rows[0]["frames"][0]["eof_ns"]
    lance.write_dataset(pa.Table.from_pylist(rows, schema=table.schema), str(manifest), mode="overwrite")
    config = make_config(root, tmp_path / "media", camera_alignment_fields={"front": ["eof_ns", "edited_pts_ns"]})

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert results == []
    report = json.loads(Path(plan_error_uri(config.output.path, "session-000")).read_bytes())
    assert [entry["sensor_key"] for entry in report["failures"]] == ["front"]


def test_a_mixed_session_marks_the_whole_episode_container_pts(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """One indexed PTS camera marks the entire episode as container-clock based."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", uri_pattern="camera/front.mp4", sensor_timestamps=False)
    make_session(root, "session-000", uri_pattern="camera/left.mp4", origin_ns=0)
    config = make_config(
        root,
        tmp_path / "media",
        cameras={"front": "camera/front.mp4", "left": "camera/left.mp4"},
        camera_alignment_fields={"front": ["eof_ns", "edited_pts_ns"]},
    )

    results = span_planner(
        {"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config
    )

    assert not Path(plan_error_uri(config.output.path, "session-000")).exists()
    assert len(results) == 2
    assert all([source["sensor_key"] for source in row["sources"]] == ["front", "left"] for row in results)
    assert all(row["episode"]["timestamp_source"] == "container_pts" for row in results)


def test_every_camera_optional_and_absent_still_records_a_reason(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A session where nothing opened is refused even though nothing was required.

    Optional means its absence does not refuse the session, not that a session
    holding none of its views quietly produces nothing: the error file exists so
    that "this session yielded no clips" always has a reason beside it.
    """
    root = tmp_path / "recordings"
    session = root / "session-000"
    session.mkdir(parents=True)
    config = make_config(root, tmp_path / "media", optional_cameras=frozenset({"front"}))

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert results == []
    report = json.loads(Path(plan_error_uri(config.output.path, "session-000")).read_bytes())
    assert [entry["sensor_key"] for entry in report["failures"]] == [None]


_SECOND = 1_000_000_000


def test_an_mcap_sensor_narrows_the_planned_window(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A clip cannot run past the last pose, so the trajectory's end ends the session.

    The camera records three seconds and the trajectory stops after 2.2, which
    leaves two whole clips rather than three. The third would hold video for a
    second the trajectory says nothing about.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session, count=220)
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    spans = [row["episode"] for row in results]
    assert [span["start_ns"] - DEVICE_ORIGIN_NS for span in spans] == [0, _SECOND]


def test_an_mcap_sensor_is_planned_without_its_messages(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """The plan row names the topic to cut and carries no timeline for it.

    Planning reads two index entries; the splitter reads the messages. Carrying
    them here would move a three-hour recording through a plan row to save a read
    the splitter makes anyway.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    ego = make_ego_mcap(session)
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    for row in results:
        ego_plans = [source for source in row["sources"] if source["sensor_key"] == "ego"]
        assert len(ego_plans) == 1
        assert ego_plans[0]["sensor_key"] == "ego"
        assert ego_plans[0]["sensor_uri"] == str(ego)
        assert ego_plans[0]["sensor_type"] == "egotrajectory"
        assert "timeline_ns" not in ego_plans[0]
    # By value against the bounds themselves, not against the camera plan's span
    # list -- the planner hands both sensors the same list object, so comparing
    # the two is ``x == x`` and passes however the spans were built.
    assert [
        (span["start_ns"] - DEVICE_ORIGIN_NS, span["exclusive_end_ns"] - DEVICE_ORIGIN_NS)
        for span in [row["episode"] for row in results]
    ] == [
        (0, _SECOND),
        (_SECOND, 2 * _SECOND),
        (2 * _SECOND, 3 * _SECOND),
    ]


def test_an_imu_sensor_plans_alongside_egotrajectory(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_imu_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Two copied MCAP sensors plan independently, each correctly typed.

    IMU shares egotrajectory's whole code path (COPIED_SENSOR_TYPES, generic
    open_mcap_sensors) -- what's worth a dedicated check is that a session
    naming both at once tags each plan row with its own sensor_type rather
    than one clobbering the other.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    ego = make_ego_mcap(session)
    imu = make_imu_mcap(session)
    config = make_config(
        root,
        tmp_path / "media",
        mcap_sensors={"ego": "ego/egotrajectory.mcap"},
        imu_sensors={"imu": "imu/imu.mcap"},
    )

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert len(results) == 3
    for row in results:
        mcap_plans = {source["sensor_key"]: source for source in row["sources"] if source["sensor_type"] != "camera"}
        assert set(mcap_plans) == {"ego", "imu"}
        assert mcap_plans["ego"]["sensor_type"] == "egotrajectory"
        assert mcap_plans["ego"]["sensor_uri"] == str(ego)
        assert mcap_plans["imu"]["sensor_type"] == "imu"
        assert mcap_plans["imu"]["sensor_uri"] == str(imu)


def test_a_missing_required_mcap_sensor_refuses_the_session(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A trajectory the rig promised and did not record costs the session its video too."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert results == []
    report = json.loads(Path(plan_error_uri(config.output.path, "session-000")).read_bytes())
    assert [entry["sensor_key"] for entry in report["failures"]] == ["ego"]


def test_a_missing_optional_mcap_sensor_leaves_the_cameras_planning(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """An optional trajectory that was not recorded neither narrows nor refuses."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    config = make_config(
        root,
        tmp_path / "media",
        mcap_sensors={"ego": "ego/egotrajectory.mcap"},
        optional_sensors=frozenset({"ego"}),
    )

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert len(results) == 3
    assert all(row["episode"]["planned_sensor_keys"] == [] for row in results)
    assert not Path(plan_error_uri(config.output.path, "session-000")).exists()


def test_an_mcap_sensor_starting_late_moves_the_first_clip(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """The window opens where the last sensor started, which can be the trajectory.

    The twin of the narrowing test, and not implied by it: a trajectory that
    begins after the cameras would otherwise leave the first clip asking for
    poses from before the recording, and every fixture elsewhere starts both at
    the same instant, which hides it.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session, first_ns=DEVICE_ORIGIN_NS + _SECOND // 2, count=301)
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    spans = [row["episode"] for row in results]
    assert [span["start_ns"] - DEVICE_ORIGIN_NS for span in spans] == [_SECOND // 2, _SECOND + _SECOND // 2]


def test_an_mcap_bound_is_converted_from_inclusive_to_exclusive(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A trajectory's last message is an instant inside its window, not the window's end.

    An MCAP reports both bounds inclusively -- ``last_ns`` is a message that
    exists -- while a span ends exclusively. Planning converts by adding a
    nanosecond, and the conversion only changes the tiling when the last message
    falls one nanosecond short of a clip boundary, because whole clips are what
    gets tiled. So it is exercised here directly rather than through a session:
    every realistic recording rounds the difference away, which is exactly why
    a wrong conversion would sit unnoticed.
    """
    config = make_config(tmp_path / "input", tmp_path / "media", duration_s=1.0)
    camera = np.arange(0, 4 * _SECOND, _SECOND // 30, dtype=np.int64)

    spans = plan_common_spans({"front": camera}, config, bounds={"ego": (0, 2 * _SECOND - 1)})

    # The message at ``2s - 1`` is inside the second clip. Treating that bound as
    # already exclusive would end the window one nanosecond early and drop the
    # clip that contains it.
    assert [(span.start_ns, span.end_ns) for span in spans] == [(0, _SECOND), (_SECOND, 2 * _SECOND)]


def test_whole_session_mode_ignores_duration_s_and_emits_one_span(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A whole-session clip is one span covering everything the rig recorded.

    ``clip.whole_session`` trades the fixed-duration tiling for a single span
    the length of the common window, so a short ``duration_s`` here -- which
    would normally tile the same window into several clips -- must not change
    the outcome.
    """
    config = make_config(tmp_path / "input", tmp_path / "media", duration_s=1.0, whole_session=True)
    camera = np.arange(0, 4 * _SECOND, _SECOND // 30, dtype=np.int64)

    spans = plan_common_spans({"front": camera}, config, bounds={"ego": (0, 2 * _SECOND - 1)})

    assert [(span.start_ns, span.end_ns) for span in spans] == [(0, 2 * _SECOND)]


def test_a_transient_failure_on_an_optional_sensor_still_refuses_the_session(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional means the sensor is not in the session, not that reading it failed.

    A timeout and an absence both arrive as exceptions, and only absence is a
    property of the recording. Swallowing a timeout would let two runs of one
    immutable session plan different windows and publish different episode sets.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session)
    config = make_config(
        root,
        tmp_path / "media",
        mcap_sensors={"ego": "ego/egotrajectory.mcap"},
        optional_sensors=frozenset({"ego"}),
    )
    monkeypatch.setattr(
        plan_module,
        "load_mcap_bounds",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError("connection reset")),
    )

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert results == []
    report = json.loads(Path(plan_error_uri(config.output.path, "session-000")).read_bytes())
    assert [entry["sensor_key"] for entry in report["failures"]] == ["ego"]


def test_an_optional_sensor_that_is_present_is_planned_like_any_other(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Declaring a sensor optional changes what its absence costs, nothing else."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session, count=220)
    config = make_config(
        root,
        tmp_path / "media",
        mcap_sensors={"ego": "ego/egotrajectory.mcap"},
        optional_sensors=frozenset({"ego"}),
    )

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert all(row["episode"]["planned_sensor_keys"] == ["ego"] for row in results)
    # Still narrows the window, exactly as a required one does.
    assert len(results) == 2


def test_a_present_camera_that_cannot_be_read_refuses_the_session_even_when_optional(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Optional says the session may not carry it, not that a broken one is fine.

    A camera whose video is there and whose timestamps are not is a fault in the
    recording, and dropping it would quietly plan a session against fewer views
    than it has -- changing the window, and so the episodes, on the strength of a
    corrupt file.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    manifest = input_manifest_uri(root)
    dataset = lance.dataset(str(manifest))
    lance.write_dataset(dataset.schema.empty_table(), str(manifest), mode="overwrite")
    config = make_config(root, tmp_path / "media", optional_cameras=frozenset({"front"}))

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    assert results == []
    report = json.loads(Path(plan_error_uri(config.output.path, "session-000")).read_bytes())
    assert [entry["sensor_key"] for entry in report["failures"]] == ["front"]


def test_an_exact_pattern_reports_absence_as_absence(tmp_path: Path) -> None:
    """A sensor the session does not carry raises FileNotFoundError from resolution.

    Deciding absence from whatever opening the file raises works only where a
    missing file raises FileNotFoundError. Object storage does not: smart_open
    surfaces a missing S3 key as a plain OSError, indistinguishable from a
    timeout -- so an optional sensor would refuse every session on S3 while
    passing every test run against a local path. Resolving against the listing
    is the one answer every backend gives alike, and it costs nothing because
    planning already holds the listing.
    """
    with pytest.raises(FileNotFoundError, match="no artifact"):
        resolve_sensor_pattern(str(tmp_path), "ego/egotrajectory.mcap", session_paths=["camera/front.mp4"])

    resolved = resolve_sensor_pattern(str(tmp_path), "camera/front.mp4", session_paths=["camera/front.mp4"])

    assert resolved == f"{tmp_path}/camera/front.mp4"
