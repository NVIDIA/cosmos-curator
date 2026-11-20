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

"""Tests for the ``multimodal-split`` split stage."""

import hashlib
import io
import itertools
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import av
import numpy as np
import pyarrow as pa
import pytest
from mcap.reader import make_reader as mcap_make_reader

from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.next.recipes.multimodal_split import output_index, processing
from cosmos_curator.next.recipes.multimodal_split.camera_source import RangeReader
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.contracts import SENSOR_OUTCOME_SCHEMA
from cosmos_curator.next.recipes.multimodal_split.grids import clip_duration_ns, plan_clip_spans
from cosmos_curator.next.recipes.multimodal_split.plan import PLANNING_RESULT_SCHEMA, group_episode_plans
from cosmos_curator.next.recipes.multimodal_split.plan import span_planner as episode_planner
from cosmos_curator.next.recipes.multimodal_split.reports import InputDataError, plan_error_uri
from cosmos_curator.sensors.containers.mp4 import container as mp4_container
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder

from .conftest import (
    DEVICE_ORIGIN_NS,
    LocalPipeline,
    assemble_outcomes,
    extend_source_index,
    output_index_record,
    selected_source_timestamps,
    split_all,
    split_sensor,
)
from .conftest import (
    sensor_plans as span_planner,
)

_S = 1_000_000_000
_SOURCE_FPS = 30
# A camera's timeline starts wherever the recording did, not at zero.
_EPOCH = 1_700_000_000 * _S


def test_a_timeline_that_divides_evenly_is_fully_covered() -> None:
    """Three 10 s clips tile a 30 s recording with nothing left over."""
    spans = plan_clip_spans(start_ns=_EPOCH, end_ns=_EPOCH + 30 * _S, duration_ns=10 * _S)

    assert [(s.start_ns - _EPOCH, s.end_ns - _EPOCH) for s in spans] == [
        (0, 10 * _S),
        (10 * _S, 20 * _S),
        (20 * _S, 30 * _S),
    ]


def test_a_recording_that_is_an_exact_multiple_of_the_clip_keeps_every_clip(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Fixed-length session chunks are the normal case, and none of them may lose their tail.

    60 frames at 30 fps is exactly two seconds, so a one-second clip divides it
    evenly. An off-by-one-frame usable bound shows up here as two clips instead
    of two, then as three instead of four at the next size up -- always exactly
    one clip short.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=60)
    config = make_config(root, tmp_path / "media")

    rows = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    assert len(rows) == 2
    assert not _planning_errors(config)


def test_the_last_clip_is_served_from_real_frames(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """The recovered tail clip must be genuinely servable, not a short or padded one."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    config = make_config(root, tmp_path / "media")

    last = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)[-1]

    assert last["start_ns"] == DEVICE_ORIGIN_NS + 2 * _S
    assert len(selected_source_timestamps(last)) == 30
    assert len(_decoded_means(Path(last["clip_location"]))) == 30


def test_a_short_tail_is_dropped_rather_than_kept_short() -> None:
    """The runtime generates full spans only, so 25 s at 10 s yields two clips and not three."""
    spans = plan_clip_spans(start_ns=_EPOCH, end_ns=_EPOCH + 25 * _S, duration_ns=10 * _S)

    assert len(spans) == 2
    assert spans[-1].end_ns == _EPOCH + 20 * _S


def test_spans_are_half_open_and_contiguous() -> None:
    """One clip's exclusive end is the next one's inclusive start, so no frame lands in both."""
    spans = plan_clip_spans(start_ns=_EPOCH, end_ns=_EPOCH + 30 * _S, duration_ns=10 * _S)

    assert all(left.end_ns == right.start_ns for left, right in itertools.pairwise(spans))


def test_a_recording_shorter_than_one_clip_yields_nothing() -> None:
    """A partial clip is not a clip, so a 9 s recording at 10 s produces no output."""
    assert plan_clip_spans(start_ns=_EPOCH, end_ns=_EPOCH + 9 * _S, duration_ns=10 * _S) == ()


def test_a_span_exactly_reaching_the_end_is_kept() -> None:
    """The end is exclusive, so a clip may finish on it without overrunning the recording."""
    spans = plan_clip_spans(start_ns=_EPOCH, end_ns=_EPOCH + 10 * _S, duration_ns=10 * _S)

    assert len(spans) == 1
    assert spans[0].end_ns == _EPOCH + 10 * _S


def test_an_end_before_the_start_is_rejected() -> None:
    """A camera reporting an empty or reversed range is a defect, not an empty result."""
    with pytest.raises(ValueError, match="end_ns"):
        plan_clip_spans(start_ns=_EPOCH, end_ns=_EPOCH - _S, duration_ns=10 * _S)


def _planning_errors(config: ResolvedMultimodalSplitConfig, session_id: str = "session-000") -> list[dict[str, Any]]:
    """Read a session's persisted planning diagnostics."""
    report = Path(plan_error_uri(config.output.path, session_id))
    return json.loads(report.read_text(encoding="utf-8"))["failures"] if report.exists() else []


def _failures(outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read diagnostics from the splitter's returned outcomes."""
    return [failure for outcome in outcomes for failure in json.loads(outcome["failures_json"] or "[]")]


def _decoded_means(path: Path) -> list[float]:
    with av.open(str(path)) as container:
        return [float(frame.to_ndarray(format="rgb24").mean()) for frame in container.decode(video=0)]


def test_a_session_yields_one_playable_clip_per_full_span(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """90 frames at 30 fps is three seconds of content, which holds three whole one-second clips.

    The last frame's timestamp is 2.9667 s, but a frame occupies the period after
    it, so the recording covers ``[0, 3)``. Tiling to the last timestamp instead
    would discard a whole clip that every one of its grid points can be served.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    config = make_config(root, tmp_path / "media")

    rows = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    clips = rows
    assert len(clips) == 3
    assert not _planning_errors(config)
    for clip, expected_count in zip(clips, [30, 30, 30], strict=True):
        assert len(selected_source_timestamps(clip)) == expected_count
        assert len(_decoded_means(Path(clip["clip_location"]))) == expected_count


def test_whole_session_encodes_the_full_recording_despite_a_short_clip_duration(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A three-second whole-session clip must receive all 90 frames, even with duration_s=1."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    config = make_config(root, tmp_path / "media", duration_s=1.0, whole_session=True)

    clips = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    assert not _planning_errors(config)
    assert len(clips) == 1
    clip = clips[0]
    assert clip["start_ns"] == DEVICE_ORIGIN_NS
    assert clip["exclusive_end_ns"] == DEVICE_ORIGIN_NS + 3 * _S
    assert len(selected_source_timestamps(clip)) == 90
    assert len(_decoded_means(Path(clip["clip_location"]))) == 90


def test_a_missing_camera_artifact_is_reported_rather_than_raised(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """One unusable session must not take down the run that found it."""
    root = tmp_path / "recordings"
    (root / "session-000").mkdir(parents=True)
    config = make_config(root, tmp_path / "media")

    rows = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    errors = _planning_errors(config)
    assert not rows
    assert len(errors) == 1
    error = errors[0]
    assert error["sensor_key"] == "front"
    assert error["source_session_id"] == "session-000"
    assert error["stage"] == "open_sensor"
    assert error["category"] == "InputDataError"
    assert error["message"]
    # Nothing about an unreadable file says whether reopening it would work.
    assert error["terminal_policy"] == "fail_clip"
    # A session that never opened has no span, but the clip it would have been
    # is unknown too -- so neither is invented.
    assert error["start_ns"] is None
    assert error["clip_id"] is None


def test_a_descriptor_carries_what_publication_will_need(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """The later Lance ticket reads these rows, so the facts it needs are recorded now."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    config = make_config(root, tmp_path / "media")

    clip = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)[0]

    assert clip["source_session_id"] == "session-000"
    assert clip["sensor_key"] == "front"
    assert clip["exclusive_end_ns"] - clip["start_ns"] == 1_000_000_000
    # One observation per frame of the clip's own grid: a second of 30 fps.
    assert len(selected_source_timestamps(clip)) == 30
    assert clip["clip_id"]


def test_a_clip_is_written_under_its_session_and_clip_in_the_output_path(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """The layout is what a later publication step joins against, so it is part of the contract."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    media = tmp_path / "media"
    config = make_config(root, media)

    clip = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)[0]

    expected = media / "sessions" / "session-000" / clip["clip_id"] / "camera/front.mp4"
    assert clip["clip_location"] == str(expected)
    assert expected.is_file()


def test_the_source_rate_reaches_the_written_clip(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A rate that never leaves the config is a setting the operator cannot actually use.

    At 60 fps the same one-second clip holds twice the rows and the file plays at
    twice the rate. Asserting the descriptor alone would pass against a hardcoded
    constant, so the written media is checked too.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90, fps=60)
    config = make_config(root, tmp_path / "media", duration_s=1.0)

    clip = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)[0]

    assert len(selected_source_timestamps(clip)) == 60
    path = Path(clip["clip_location"])
    assert len(_decoded_means(path)) == 60
    with av.open(str(path)) as container:
        assert container.streams.video[0].average_rate == 60


@pytest.mark.parametrize(
    ("duration_s", "expected_ns"),
    [(4.1, 4_100_000_000), (2.05, 2_050_000_000), (8.2, 8_200_000_000), (10.0, 10_000_000_000)],
)
def test_a_clip_duration_converts_to_nanoseconds_exactly(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    duration_s: float,
    expected_ns: int,
) -> None:
    """Seconds are float and nanoseconds are integer, and the conversion between them truncates.

    ``4.1 * 1e9`` is ``4099999999.9999995`` in binary floating point, so a float
    conversion loses a nanosecond. Every span boundary would then start early,
    and the error grows along the recording rather than cancelling.
    """
    config = make_config(
        tmp_path / "recordings",
        tmp_path / "media",
        duration_s=duration_s,
    )

    assert clip_duration_ns(config) == expected_ns


def test_a_fractional_duration_lands_on_exact_nanosecond_boundaries(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Clip geometry is integer nanoseconds, and float seconds do not convert exactly.

    0.7 s is 0.7000000000000000622 in binary floating point. Multiplying by 1e9
    and truncating gives 699999999, so every span would start a nanosecond early
    and drift further along the recording.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    config = make_config(
        root,
        tmp_path / "media",
        duration_s=0.7,
    )

    clips = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    assert [clip["start_ns"] for clip in clips] == [
        DEVICE_ORIGIN_NS + offset for offset in (0, 700_000_000, 1_400_000_000, 2_100_000_000)
    ]
    assert [len(selected_source_timestamps(clip)) for clip in clips] == [21, 21, 21, 21]


def test_a_short_encode_fails_the_clip_instead_of_publishing_it(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A clip holding fewer frames than its grid is not a clip, however it came about.

    Nothing reachable produces this today; it guards the seam between selection
    and encoding, so a future decoder that quietly returns short cannot publish a
    clip whose descriptor claims rows the media does not have.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    media = tmp_path / "media"
    config = make_config(root, media)
    monkeypatch.setattr(processing, "encode_frames_to_path", lambda *_args, **_kwargs: 1)

    with pytest.raises(ValueError, match="differs from its indexed source selection"):
        split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)
    assert list(media.rglob("*.mp4")) == []

    assert "Failed session" not in capfd.readouterr().err


def test_a_recording_shorter_than_one_clip_yields_no_rows(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Nothing to emit is a quiet result, not an error."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=10)
    config = make_config(root, tmp_path / "media")

    rows = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    assert rows == []
    # Quiet means quiet: a recording too short to fill a clip is a legitimate
    # empty result, and reporting it as a failure would bury the real ones.
    assert _planning_errors(config) == []


def test_a_camera_is_opened_as_a_stream_rather_than_a_path(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The splitter passes its opened range stream to the sensor unchanged."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    config = make_config(root, tmp_path / "media")
    open_source = processing.open_range_reader
    opened = []
    sensor = Mock(wraps=processing.Mp4Container)

    @contextmanager
    def capture_source(
        uri: str, *, client: StorageClient | None, read_buffer_bytes: int | None = None
    ) -> Iterator[RangeReader]:
        with open_source(uri, client=client, read_buffer_bytes=read_buffer_bytes) as source:
            assert isinstance(source, io.BufferedIOBase)
            assert source.readable()
            assert source.seekable()
            opened.append(source)
            yield source

    monkeypatch.setattr(processing, "open_range_reader", capture_source)
    monkeypatch.setattr(processing, "Mp4Container", sensor)
    rows = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    stream_calls = [call for call in sensor.call_args_list if call.args]
    assert len(rows) == 3
    assert len(opened) == len(stream_calls) == 1
    assert stream_calls[0].args[0] is opened[0]
    assert opened[0].closed


def test_an_unreadable_camera_emits_one_failure_outcome_per_planned_span(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """An early open failure cannot make every episode for that camera disappear from accounting."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    config = make_config(root, tmp_path / "media")
    plan = span_planner(
        {"source_session_id": "session-000", "session_uri": str(session)},
        config=config,
    )[0]
    monkeypatch.setattr(
        processing,
        "open_range_reader",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("camera unavailable")),
    )

    with pytest.raises(OSError, match="camera unavailable"):
        split_sensor(plan, config=config)

    assert "Failed session" not in capfd.readouterr().err


@pytest.mark.parametrize("force_rebuild", [False, True], ids=["reuse-index", "detect-rebuild"])
def test_splitting_builds_no_video_index(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    *,
    force_rebuild: bool,
) -> None:
    """Reuse the supplied MP4 index and detect accidental rebuilding during splitting."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    config = make_config(root, tmp_path / "media")
    index_video = Mock(side_effect=AssertionError("unexpected video index rebuild"))
    monkeypatch.setattr(mp4_container, "index_video", index_video)

    if force_rebuild:
        monkeypatch.setattr(processing, "Mp4Container", lambda source, **_kwargs: mp4_container.Mp4Container(source))
        with pytest.raises(AssertionError, match="unexpected video index rebuild"):
            split_all(item, config=config)
        index_video.assert_called_once()
    else:
        assert split_all(item, config=config)
        index_video.assert_not_called()


def test_a_clip_is_stamped_in_the_sensor_clock_not_the_container_clock(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A span is sensor time, which is the only thing that joins a camera to the other sensors.

    Every container's presentation timestamps start at zero, so spans taken from
    them describe a position within one file and nothing else: two sessions
    recorded a day apart claim the same instants, and none of them line up with
    an imu or gps reading. The timeline artifact carries the shared sensor clock,
    and that is what a clip is published under.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    expected = [DEVICE_ORIGIN_NS, DEVICE_ORIGIN_NS + _S, DEVICE_ORIGIN_NS + 2 * _S]

    clips = split_all(item, config=make_config(root, tmp_path / "media"))

    assert [clip["start_ns"] for clip in clips] == expected
    assert [clip["exclusive_end_ns"] for clip in clips] == [start + _S for start in expected]


def test_a_clip_index_records_its_alignment_timeline(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Each output index carries the episode grid rather than zero-based container time."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    config = make_config(root, tmp_path / "media")

    clips = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    for clip in clips:
        media = Path(clip["clip_location"])
        assert not media.with_name(f"{media.name}.timestamps.npy").exists()
        timeline = output_index_record(clip)["source_timestamps_ns"]
        assert len(timeline) == len(selected_source_timestamps(clip))
        assert sum(t < clip["start_ns"] for t in timeline) <= 1
        assert sum(t >= clip["exclusive_end_ns"] for t in timeline) <= 1


def _two_camera_session(root: Path, make_session: Callable[..., Path], *, left_origin_ns: int) -> dict[str, Any]:
    """Return a session with two cameras on one clock, the left one starting when told."""
    make_session(root, "session-000", frames=90, uri_pattern="camera/front.mp4")
    make_session(root, "session-000", frames=90, uri_pattern="camera/left.mp4", origin_ns=left_origin_ns)
    return {"source_session_id": "session-000", "session_uri": str(root / "session-000")}


_TWO_CAMERAS = {"front": "camera/front.mp4", "left": "camera/left.mp4"}


def test_every_camera_is_written_under_the_same_clip_id(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A clip is one moment across every view, so the views share an address.

    The clip id is the moment; the camera key is a file inside it. That is what
    lets a reader ask for "everything recorded at this instant" without knowing
    which cameras a run was configured with.
    """
    root = tmp_path / "recordings"
    item = _two_camera_session(root, make_session, left_origin_ns=DEVICE_ORIGIN_NS)
    config = make_config(root, tmp_path / "media", cameras=_TWO_CAMERAS)

    clips = split_all(item, config=config)

    by_id: dict[str, set[str]] = {}
    for clip in clips:
        by_id.setdefault(clip["clip_id"], set()).add(clip["sensor_key"])
    assert all(cameras == {"front", "left"} for cameras in by_id.values())
    assert len(by_id) == 3


def test_spans_start_where_every_camera_can_serve_them(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """The common window, not the first camera's: a reference no view covers is not a moment.

    Cameras on one rig start within a few frames of each other. Planning from one
    of them would put the first references before another view began recording.
    """
    root = tmp_path / "recordings"
    late_ns = DEVICE_ORIGIN_NS + 400_000_000
    item = _two_camera_session(root, make_session, left_origin_ns=late_ns)
    config = make_config(root, tmp_path / "media", cameras=_TWO_CAMERAS)

    clips = split_all(item, config=config)

    assert {clip["start_ns"] for clip in clips} == {late_ns, late_ns + _S}


def test_a_wildcard_finds_a_camera_without_naming_its_recorder(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A rig spreads its cameras over recorders, and the config should not have to know which.

    Twelve cameras across five recorders is a layout that belongs to the rig, not
    to a run. Naming it in the config means editing twelve paths whenever a
    recorder is rewired, and getting one wrong is a view silently missing.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90, uri_pattern="recorder-07/camera_front.mp4")
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    config = make_config(root, tmp_path / "media", uri_pattern="*/camera_front.mp4")

    clips = split_all(item, config=config)

    assert len(clips) == 3
    assert all(clip["clip_location"].endswith("front.mp4") for clip in clips)


def test_a_wildcard_matching_nothing_is_a_missing_camera(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Nothing matched means this recording does not hold the camera that was asked for."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90, uri_pattern="recorder-07/camera_front.mp4")
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    config = make_config(root, tmp_path / "media", uri_pattern="*/camera_rear.mp4")

    split_all(item, config=config)
    errors = _planning_errors(config)

    assert errors[0]["category"] == "InputDataError"
    assert "matches" in errors[0]["message"] or "no artifact" in errors[0]["message"]


def test_a_wildcard_matching_several_names_no_camera_at_all(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Two recorders holding the same camera name is a different failure from none holding it.

    Picking one would drop a view from every clip in the run and say nothing.
    Which one it picked would depend on listing order, so the same config would
    produce different datasets on different days.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90, uri_pattern="recorder-07/camera_front.mp4")
    make_session(root, "session-000", frames=90, uri_pattern="recorder-08/camera_front.mp4")
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    config = make_config(root, tmp_path / "media", uri_pattern="*/camera_front.mp4")

    split_all(item, config=config)
    errors = _planning_errors(config)

    assert errors[0]["category"] == "InputDataError"
    assert "matches 2 artifacts" in errors[0]["message"]


def test_a_clip_records_each_frames_sensor_timestamp(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """The grid says when a clip's frames are; this says when the camera actually saw them.

    A clip's timeline is the grid it was resampled onto, evenly spaced by
    construction. The recording it came from was not: cameras jitter and
    occasionally miss an exposure. Without this the difference is gone the moment
    the clip is written, and a later stage splitting that clip again would build
    on an idealized clock with no way back to the original instants.

    Non-decreasing rather than ascending, because one observation can serve
    several frames -- which is exactly what a missed exposure looks like.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    config = make_config(root, tmp_path / "media")

    clips = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    for clip in clips:
        observed = np.asarray(selected_source_timestamps(clip), dtype=np.int64)
        assert observed.dtype == np.int64
        assert len(observed) == len(selected_source_timestamps(clip))
        assert all(left <= right for left, right in itertools.pairwise(observed))


def test_a_clip_names_the_session_and_span_it_came_from(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A clip on disk should not need a table to say where it came from.

    Its own timeline says where its frames sit, but nothing in the directory says
    which session was cut or which part of it, so a reader holding only the
    output tree cannot place the clip in the recording it came from.
    """
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    config = make_config(root, tmp_path / "media", cameras=_TWO_CAMERAS)
    make_session(root, "session-000", frames=90, uri_pattern="camera/left.mp4")

    plans = episode_planner(
        {"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config
    )
    episode = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans[:1], schema=PLANNING_RESULT_SCHEMA))
    ).to_pylist()[0]
    clip = {
        **episode,
        "clip_id": episode["split_clip_id"],
        "clip_location": episode["camera_media"][0]["media_location"],
    }
    manifest = json.loads((Path(clip["clip_location"]).parents[1] / "clip.json").read_text())
    assert manifest["parent_id"] == "session-000"
    assert manifest["clip_id"] == clip["clip_id"]
    assert manifest["start_ns"] == clip["start_ns"]
    assert manifest["exclusive_end_ns"] == clip["exclusive_end_ns"]
    assert "include_brackets" not in manifest
    assert sorted(manifest["planned_cameras"]) == ["front", "left"]


def test_a_rerun_over_the_same_output_rewrites_identical_bytes(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A completed output receipt is reused without changing any artifact bytes."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    media = tmp_path / "media"
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    config = make_config(root, media)

    first = split_all(item, config=config)
    assert first
    before = {path: path.read_bytes() for path in sorted(media.rglob("*")) if path.is_file()}

    second = split_all(item, config=config)

    assert [clip["clip_id"] for clip in second] == [clip["clip_id"] for clip in first]
    after = {path: path.read_bytes() for path in sorted(media.rglob("*")) if path.is_file()}
    assert sorted(after) == sorted(before), "a rerun added or removed an artifact"
    assert after == before, "a rerun rewrote an artifact with different bytes"


def test_a_clip_is_never_published_without_its_index_artifact(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A failed index-artifact write cannot produce a successful camera receipt."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    media = tmp_path / "media"
    config = make_config(root, media)

    real_write = output_index.write_if_absent

    def fail_on_index_artifact(
        location: str, data: bytes | Path, *, storage_profile: str, client: StorageClient | None = None
    ) -> bool:
        if location.endswith(".index.arrow"):
            msg = "storage went away"
            raise OSError(msg)
        return real_write(location, data, storage_profile=storage_profile, client=client)

    monkeypatch.setattr(output_index, "write_if_absent", fail_on_index_artifact)

    with pytest.raises(OSError, match="storage went away"):
        split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)
    assert len(list(media.rglob("*.mp4"))) == 1
    assert not list(media.rglob("*.index.arrow"))

    assert "Failed session" not in capfd.readouterr().err


def test_a_run_that_went_well_writes_no_planning_reports(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A healthy session leaves no planning diagnostics."""
    root = tmp_path / "recordings"
    make_session(root, "session-000")
    media = tmp_path / "media"
    config = make_config(root, media)

    clips = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    assert clips
    assert not Path(plan_error_uri(str(media), "session-000")).exists()
    assert not (media / "errors").exists()


def test_one_sensors_storage_failure_preserves_the_other_sensors_clips(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """An upload outage preserves the other camera's completed media for a retry."""
    root = tmp_path / "recordings"
    item = _two_camera_session(root, make_session, left_origin_ns=DEVICE_ORIGIN_NS)
    media = tmp_path / "media"
    config = make_config(root, media, cameras=_TWO_CAMERAS)

    real_write = output_index.write_if_absent

    def fail_the_left_camera(
        location: str, data: bytes | Path, *, storage_profile: str, client: StorageClient | None = None
    ) -> bool:
        if "left.mp4" in location:
            msg = "storage went away"
            raise OSError(msg)
        return real_write(location, data, storage_profile=storage_profile, client=client)

    monkeypatch.setattr(output_index, "write_if_absent", fail_the_left_camera)

    with pytest.raises(OSError, match="storage went away"):
        split_all(item, config=config)
    assert next(media.rglob("front.mp4")).is_file()
    monkeypatch.setattr(output_index, "write_if_absent", real_write)
    clips = split_all(item, config=config)
    assert {clip["sensor_key"] for clip in clips} == {"front", "left"}

    assert "Failed session" not in capfd.readouterr().err


def test_a_timeline_that_outruns_its_media_reports_every_span_it_cost(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """An index claiming absent packets reports every episode lost to decoder failure."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    config = make_config(root, tmp_path / "media", duration_s=1.0)
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}

    # Twice the observations the container can serve, so planning proposes spans
    # the media runs out partway through.
    extend_source_index(config.input.mp4_index_uri, frames=180)

    planned = {
        str(entry["clip_id"])
        for row in span_planner(item, config=config, storage_profile="default")
        for entry in row["spans"]
    }
    outcomes = split_sensor(span_planner(item, config=config)[0], config=config)

    recorded = _failures(outcomes)
    produced = {outcome["split_clip_id"] for outcome in outcomes if outcome["status"] == "success"}
    reported = {entry["clip_id"] for entry in recorded}

    assert produced, "the case needs a span the media could serve"
    assert reported, "and one it could not"
    assert produced | reported == planned, "a planned span neither appeared nor was reported"
    assert not produced & reported
    assert "sample_and_encode" in {entry["stage"] for entry in recorded}
    assert "Failed session" in capfd.readouterr().err


def test_a_refused_span_says_which_stage_failed_and_why(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Breadcrumbs are only worth writing if they name the cause.

    The file is named for the stage that wrote it, so a directory of them says
    which step of a run went wrong without opening one; inside, each entry
    carries the stage and the exception, because "produced nothing" is not a
    reason.
    """
    root = tmp_path / "recordings"
    (root / "session-000").mkdir(parents=True)
    media = tmp_path / "media"
    config = make_config(root, media)

    clips = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)

    recorded = Path(plan_error_uri(str(media), "session-000"))
    assert clips == []
    assert recorded.name == "span_planner.json"
    written = json.loads(recorded.read_text(encoding="utf-8"))
    assert written["stage"] == "span_planner"
    assert written["failures"][0]["category"]
    assert written["failures"][0]["message"]


def test_a_failed_clip_does_not_shift_the_frames_of_the_clips_after_it(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """An encoder failure cannot move later windows or their source-frame associations."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    reference = split_all(item, config=make_config(root, tmp_path / "clean", duration_s=1.0))

    real_encode = processing.encode_frames_to_path
    calls = {"n": 0}

    def fail_the_first_clip_partway(frames: object, path: Path, **kwargs: object) -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            for index, _frame in enumerate(frames):  # type: ignore[call-overload]
                if index == 10:
                    msg = "encoder gave up"
                    raise InputDataError(msg)
            return 0
        return real_encode(frames, path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(processing, "encode_frames_to_path", fail_the_first_clip_partway)
    config = make_config(root, tmp_path / "damaged", duration_s=1.0)

    written = split_all(item, config=config)

    # The first clip is lost; the ones after it must be the frames they would
    # have held had it never failed.
    assert [clip["clip_id"] for clip in written] == [clip["clip_id"] for clip in reference][1:]
    for clip, expected in zip(written, reference[1:], strict=True):
        assert selected_source_timestamps(clip) == selected_source_timestamps(expected)
    assert "Failed session" in capfd.readouterr().err


def test_invalid_read_ranges_preserve_readable_clips_and_report_each_failed_span(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Invalid byte claims are refused before encoding while every earlier valid clip survives."""
    root = tmp_path / "recordings"
    # Five spans planned from the index, seventy frames of media: the third
    # span is where the container runs out, and two spans follow it.
    make_session(root, "session-000", frames=70)
    config = make_config(root, tmp_path / "media", duration_s=1.0)
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}

    extend_source_index(config.input.mp4_index_uri, frames=150)

    encoder = Mock(wraps=processing.encode_frames_to_path)
    monkeypatch.setattr(processing, "encode_frames_to_path", encoder)

    planned = [
        str(entry["clip_id"])
        for row in span_planner(item, config=config, storage_profile="default")
        for entry in row["spans"]
    ]
    outcomes = split_sensor(span_planner(item, config=config)[0], config=config)

    recorded = _failures(outcomes)
    stages = {entry["clip_id"]: entry["stage"] for entry in recorded}
    produced = {outcome["split_clip_id"] for outcome in outcomes if outcome["status"] == "success"}

    assert len(planned) > 3, "the case needs spans after the one that fails"
    assert produced == set(planned[:2])
    assert [stages[clip_id] for clip_id in planned[2:]] == ["sample_and_encode"] * len(planned[2:])
    assert len(recorded) == len(planned) - len(produced)
    assert encoder.call_count == 2
    assert "Failed session" in capfd.readouterr().err


def test_a_failure_on_the_last_span_is_still_reported(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A failed final clip is reported even when no later window advances the decoder."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    config = make_config(root, tmp_path / "media", duration_s=1.0)

    real_encode = processing.encode_frames_to_path
    calls = {"n": 0}

    def fail_the_last_clip_partway(frames: object, path: Path, **kwargs: object) -> int:
        calls["n"] += 1
        if calls["n"] == 3:
            for index, _frame in enumerate(frames):  # type: ignore[call-overload]
                if index == 10:
                    msg = "encoder gave up"
                    raise InputDataError(msg)
            return 0
        return real_encode(frames, path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(processing, "encode_frames_to_path", fail_the_last_clip_partway)

    outcomes = split_sensor(span_planner(item, config=config)[0], config=config)

    assert [outcome["status"] for outcome in outcomes] == ["success", "success", "failure"]
    recorded = _failures(outcomes)
    assert [entry["stage"] for entry in recorded] == ["sample_and_encode"]
    assert "Failed session" in capfd.readouterr().err


def test_non_contiguous_clips_use_separate_decode_passes(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skipping a recovered middle clip preserves the next window's frames and timestamps."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000", frames=90)
    item = {"source_session_id": "session-000", "session_uri": str(session)}
    reference = split_all(item, config=make_config(root, tmp_path / "clean"))
    config = make_config(root, tmp_path / "sparse")
    plan = span_planner(item, config=config)[0]
    plan["spans"] = [plan["spans"][0], plan["spans"][2]]
    decoder = Mock(wraps=processing.CpuVideoDecoder)
    monkeypatch.setattr(processing, "CpuVideoDecoder", decoder)

    outcomes = split_sensor(plan, config=config)

    assert [outcome["status"] for outcome in outcomes] == ["success", "success"]
    for outcome, expected in zip(outcomes, [reference[0], reference[2]], strict=True):
        assert selected_source_timestamps(outcome) == selected_source_timestamps(expected)
        assert _decoded_means(Path(outcome["media_location"])) == _decoded_means(Path(expected["clip_location"]))
    assert decoder.call_count == 2


def test_decoder_failure_reopens_for_later_clips_and_preserves_successes(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A failed decoder is replaced for later windows without erasing earlier successes."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000", frames=90)
    config = make_config(root, tmp_path / "media")
    plan = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)[0]
    real_decode = CpuVideoDecoder._frames

    def fail_partway(self: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- decoder boundary
        for frame in real_decode(self, *args, **kwargs):
            if frame[1] == DEVICE_ORIGIN_NS + round(40 * 1e9 / 30):
                raise av.error.InvalidDataError(22, "decoder failed")
            yield frame

    decoder = Mock(wraps=CpuVideoDecoder)
    encoder = Mock(wraps=processing.encode_frames_to_path)
    monkeypatch.setattr(processing, "CpuVideoDecoder", decoder)
    monkeypatch.setattr(CpuVideoDecoder, "_frames", fail_partway)
    monkeypatch.setattr(processing, "encode_frames_to_path", encoder)

    outcomes = split_sensor(plan, config=config)

    assert [outcome["status"] for outcome in outcomes] == ["success", "failure", "success"]
    recorded = _failures(outcomes)
    assert [error["clip_id"] for error in sorted(recorded, key=lambda error: error["start_ns"])] == [
        entry["clip_id"] for entry in plan["spans"][1:2]
    ]
    assert all(error["stage"] == "sample_and_encode" and "decoder failed" in error["message"] for error in recorded)
    assert decoder.call_count == 2
    assert encoder.call_count == 3
    assert "Failed session" in capfd.readouterr().err


def test_two_failures_in_a_row_leave_the_next_clip_where_it_belongs(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Two partial encoder failures cannot move the third window."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=90)
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    reference = split_all(item, config=make_config(root, tmp_path / "clean", duration_s=1.0))

    real_encode = processing.encode_frames_to_path
    calls = {"n": 0}
    # Fail at different positions inside the two windows.
    give_up_at = {1: 5, 2: 22}

    def fail_the_first_two(frames: object, path: Path, **kwargs: object) -> int:
        calls["n"] += 1
        stop = give_up_at.get(calls["n"])
        if stop is not None:
            for index, _frame in enumerate(frames):  # type: ignore[call-overload]
                if index == stop:
                    msg = "encoder gave up"
                    raise InputDataError(msg)
            return 0
        return real_encode(frames, path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(processing, "encode_frames_to_path", fail_the_first_two)
    config = make_config(root, tmp_path / "damaged", duration_s=1.0)

    outcomes = split_sensor(span_planner(item, config=config)[0], config=config)
    written = [outcome for outcome in outcomes if outcome["status"] == "success"]

    assert [clip["split_clip_id"] for clip in written] == [reference[2]["clip_id"]]
    assert selected_source_timestamps(written[0]) == selected_source_timestamps(reference[2])
    assert len(_failures(outcomes)) == 2
    assert "Failed session" in capfd.readouterr().err


def _ego_clips(
    session: Path,
    config: ResolvedMultimodalSplitConfig,
) -> list[dict[str, object]]:
    """Plan one session and cut its MCAP sensor, as the pipeline does."""
    plans = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)
    ego_plan = next(row for row in plans if row["result_kind"] == "mcap_plan")
    return split_sensor(ego_plan, config=config)


def test_an_mcap_clip_is_written_per_span_and_catalogued(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Every planned span becomes one MCAP beside the clip's video, with its digest."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session)
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    outcomes = _ego_clips(session, config)

    assert [outcome["status"] for outcome in outcomes] == ["success"] * 3
    assert all(outcome["sensor_type"] == "egotrajectory" for outcome in outcomes)
    for outcome in outcomes:
        media = Path(str(outcome["media_location"]))
        assert media.name == "egotrajectory.mcap"
        assert media.parents[1].name == outcome["split_clip_id"]
        written = media.read_bytes()
        assert outcome["media_size_bytes"] == len(written)
        assert outcome["media_sha256"] == hashlib.sha256(written).hexdigest()
        with media.open("rb") as stream:
            decoded = list(mcap_make_reader(stream).iter_messages())
        assert decoded
    # Copied rather than resampled, so there is no grid and no per-row account of
    # which sample served which row -- the two artifacts a camera clip carries.
    assert all(Path(outcome["index_uri"]).is_file() for outcome in outcomes)


def test_an_imu_clip_is_written_per_span_and_catalogued(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_imu_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Write and catalogue one IMU clip per span, without camera index artifacts."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_imu_mcap(session)
    config = make_config(root, tmp_path / "media", imu_sensors={"imu": "imu/imu.mcap"})

    outcomes = _ego_clips(session, config)

    assert [outcome["status"] for outcome in outcomes] == ["success"] * 3
    assert all(outcome["sensor_type"] == "imu" for outcome in outcomes)
    for outcome in outcomes:
        media = Path(str(outcome["media_location"]))
        assert media.name == "imu.mcap"
        assert media.parents[1].name == outcome["split_clip_id"]
        written = media.read_bytes()
        assert outcome["media_size_bytes"] == len(written)
        assert outcome["media_sha256"] == hashlib.sha256(written).hexdigest()
        with media.open("rb") as stream:
            decoded = list(mcap_make_reader(stream).iter_messages())
        assert decoded
    assert all(Path(outcome["index_uri"]).is_file() for outcome in outcomes)


def test_mcap_clips_start_with_their_own_measurements(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Each interval contains its own first pose and no observations from its predecessor."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session)
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    outcomes = _ego_clips(session, config)

    answerable = []
    carried = []
    for outcome in outcomes:
        with Path(str(outcome["media_location"])).open("rb") as stream:
            times = [message.log_time for _s, _c, message in mcap_make_reader(stream).iter_messages()]
        start_ns = int(outcome["start_ns"])
        answerable.append(sum(1 for log_time in times if log_time <= start_ns))
        carried.append(sum(1 for log_time in times if log_time < start_ns))
    assert carried == [0, 0, 0]
    assert answerable == [1, 1, 1]


def test_an_mcap_clip_holds_exactly_its_interval(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A one-second interval of this 100 Hz trajectory contains exactly 100 messages."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session)
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    outcomes = _ego_clips(session, config)

    counts = []
    for outcome in outcomes:
        with Path(str(outcome["media_location"])).open("rb") as stream:
            counts.append(len(list(mcap_make_reader(stream).iter_messages())))
    assert counts == [100, 100, 100]


def test_an_unreadable_mcap_fails_every_span_without_ending_the_session(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A trajectory that cannot be opened reports one failure per planned span.

    Per span, not one for the sensor: the outcome stream is terminal, and a span
    absent from it is indistinguishable from a worker that died holding it.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    ego = make_ego_mcap(session)
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    plans = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)
    ego_plan = next(row for row in plans if row["result_kind"] == "mcap_plan")
    ego.write_bytes(b"not an mcap")

    outcomes = split_sensor(ego_plan, config=config)

    assert [outcome["status"] for outcome in outcomes] == ["failure"] * 3
    assert all(outcome["media_location"] is None for outcome in outcomes)
    assert "Failed session" in capfd.readouterr().err


def test_trajectory_gap_produces_an_empty_indexed_clip(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A measurement gap produces a valid empty MCAP without borrowing adjacent observations."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session, gap=(100, 200))
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    outcomes = _ego_clips(session, config)

    assert [outcome["status"] for outcome in outcomes] == ["success"] * 3
    with Path(outcomes[1]["media_location"]).open("rb") as stream:
        times = [message.log_time for _, _, message in mcap_make_reader(stream).iter_messages()]
    assert times == []
    assert "Failed session" not in capfd.readouterr().err


def test_imu_gap_produces_an_empty_indexed_clip(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_imu_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """IMU gaps preserve the empty source selection."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    # Index range scaled for imu's 125 Hz (8ms period) rather than ego's 100 Hz:
    # indices 125-249 cover times 1000-1992ms, the same second clip span (1s-2s)
    # ego's gap=(100, 200) covers at 10ms period.
    make_imu_mcap(session, gap=(125, 250))
    config = make_config(root, tmp_path / "media", imu_sensors={"imu": "imu/imu.mcap"})

    outcomes = _ego_clips(session, config)

    assert [outcome["status"] for outcome in outcomes] == ["success"] * 3
    with Path(outcomes[1]["media_location"]).open("rb") as stream:
        times = [message.log_time for _, _, message in mcap_make_reader(stream).iter_messages()]
    assert times == []
    assert "Failed session" not in capfd.readouterr().err


def test_unchunked_mcap_intervals_exclude_neighboring_poses(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Unchunked recordings follow the same half-open selection as chunked recordings."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session, chunked=False)
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    outcomes = _ego_clips(session, config)

    for outcome in outcomes:
        with Path(str(outcome["media_location"])).open("rb") as stream:
            times = [message.log_time for _s, _c, message in mcap_make_reader(stream).iter_messages()]
        assert len(times) == 100
        assert all(outcome["start_ns"] <= time < outcome["exclusive_end_ns"] for time in times)


def test_a_multi_topic_mcap_must_name_the_topic_to_cut(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Cutting one of several topics without being told which would drop the rest."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session, extra_topic="/other")
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    results = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)

    # Refused while planning, which reads the topic's bounds -- the ambiguity is
    # caught before any clip directory exists rather than once per span.
    assert results == []
    report = json.loads(Path(plan_error_uri(config.output.path, "session-000")).read_bytes())
    assert report["failures"][0]["sensor_key"] == "ego"
    assert "choose topic or channel_id explicitly" in report["failures"][0]["message"]


def test_a_named_topic_is_cut_from_a_multi_topic_mcap(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Naming the topic cuts that one and leaves its neighbour out of the clip."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session, extra_topic="/other")
    config = make_config(
        root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"}, topic="/egotrajectory"
    )

    outcomes = _ego_clips(session, config)

    assert [outcome["status"] for outcome in outcomes] == ["success"] * 3
    with Path(str(outcomes[0]["media_location"])).open("rb") as stream:
        topics = {channel.topic for _s, channel, _m in mcap_make_reader(stream).iter_messages()}
    assert topics == {"/egotrajectory"}


def test_a_named_imu_topic_is_cut_from_a_multi_topic_mcap(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_imu_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Exercises make_config's imu_topic parameter, previously dead from a coverage standpoint."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_imu_mcap(session, extra_topic="/other")
    config = make_config(root, tmp_path / "media", imu_sensors={"imu": "imu/imu.mcap"}, imu_topic="/imu")

    outcomes = _ego_clips(session, config)

    assert [outcome["status"] for outcome in outcomes] == ["success"] * 3
    with Path(str(outcomes[0]["media_location"])).open("rb") as stream:
        topics = {channel.topic for _s, channel, _m in mcap_make_reader(stream).iter_messages()}
    assert topics == {"/imu"}


def test_a_cut_clip_carries_the_bytes_and_schema_it_arrived_with(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Every field of every message survives the cut, and so does the schema.

    This is the whole contract: records are copied, never decoded, so a clip
    opens with the code that already reads the session. Checking only timestamps
    and counts would pass just as happily against a cutter that rewrote every
    payload, which is exactly what makes a clip silently useless -- a consumer
    reading it gets well-timed garbage.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    channel_metadata = {"frame_id": "vehicle", "sensor_model": "pose-recorder"}
    ego = make_ego_mcap(session, channel_metadata=channel_metadata)
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})

    with ego.open("rb") as stream:
        source = {
            message.log_time: (
                schema.name,
                schema.encoding,
                schema.data,
                channel.message_encoding,
                channel.metadata,
                message.data,
                message.publish_time,
                message.sequence,
            )
            for schema, channel, message in mcap_make_reader(stream).iter_messages()
        }
    outcomes = _ego_clips(session, config)

    seen = 0
    for outcome in outcomes:
        with Path(str(outcome["media_location"])).open("rb") as stream:
            for schema, channel, message in mcap_make_reader(stream).iter_messages():
                assert (
                    schema.name,
                    schema.encoding,
                    schema.data,
                    channel.message_encoding,
                    channel.metadata,
                    message.data,
                    message.publish_time,
                    message.sequence,
                ) == source[message.log_time]
                seen += 1
    assert seen == 300


def test_an_mcap_block_round_trips_through_the_terminal_schema(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """The batch stage casts sensor rows to the same schema camera rows use.

    Which is where the null sidecar descriptors are actually exercised: a schema
    that still demanded them would pass every direct-call test and fail only once
    Ray asked for a block.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_ego_mcap(session)
    config = make_config(root, tmp_path / "media", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    plans = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)
    rows = [
        outcome
        for sensor_plan in plans
        if sensor_plan["result_kind"] == "mcap_plan"
        for outcome in (split_sensor(sensor_plan, config=config))
    ]
    outcomes = pa.Table.from_pylist(rows, schema=SENSOR_OUTCOME_SCHEMA)

    assert outcomes.schema == SENSOR_OUTCOME_SCHEMA
    rows = outcomes.to_pylist()
    assert [row["status"] for row in rows] == ["success"] * 3
    assert all(Path(row["index_uri"]).is_file() for row in rows)
    assert all(row["sensor_type"] == "egotrajectory" for row in rows)


def _gps_clips(
    session: Path,
    config: ResolvedMultimodalSplitConfig,
) -> list[dict[str, object]]:
    """Plan one session and align its GPS sensor, as the pipeline does."""
    plans = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)
    gps_plan = next(row for row in plans if row["sensor_key"] == "gps")
    return split_sensor(gps_plan, config=config)


def test_an_unreadable_gps_source_fails_every_span_and_says_so(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_gps_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A sensor that cannot be opened reports one failure per planned span.

    Per span, not one for the sensor: the outcome stream is terminal, and a span
    absent from it cannot be told apart from a worker that died holding it.
    """
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    gps = make_gps_mcap(session)
    config = make_config(root, tmp_path / "media", gps_sensors={"gps": "gps/gps.mcap"}, duration_s=1.0)
    plans = span_planner({"source_session_id": "session-000", "session_uri": str(session)}, config=config)
    gps_plan = next(row for row in plans if row["sensor_key"] == "gps")
    gps.write_bytes(b"not an mcap")

    outcomes = split_sensor(gps_plan, config=config)

    assert [outcome["status"] for outcome in outcomes] == ["failure"] * 3
    assert all(outcome["media_location"] is None for outcome in outcomes)
    assert _failures(outcomes)[0]["stage"] == "split_sensor"
    assert "Failed session" in capfd.readouterr().err


def test_a_source_whose_clocks_agree_is_not_refused(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_gps_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """The check must not refuse the healthy case it is meant to let through."""
    root = tmp_path / "recordings"
    session = make_session(root, "session-000")
    make_gps_mcap(session)
    config = make_config(root, tmp_path / "media", gps_sensors={"gps": "gps/gps.mcap"}, duration_s=1.0)

    assert [outcome["status"] for outcome in _gps_clips(session, config)] == ["success"] * 3


@pytest.mark.parametrize("boundary", ["index_artifact", "media", "receipt"])
def test_output_index_publication_resumes_after_interruption(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Retry incomplete receipts; reuse committed receipts without encoding again."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=30)
    config = make_config(root, tmp_path / "media")
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    with monkeypatch.context() as patch:
        if boundary in ("index_artifact", "media"):
            original = output_index.write_if_absent

            def interrupt_payload(
                location: str, data: bytes | Path, *, storage_profile: str, client: StorageClient | None = None
            ) -> bool:
                result = original(location, data, storage_profile=storage_profile, client=client)
                if location.endswith(".index.arrow" if boundary == "index_artifact" else ".mp4"):
                    msg = "interrupted after payload write"
                    raise OSError(msg)
                return result

            patch.setattr(output_index, "write_if_absent", interrupt_payload)
        else:
            module = processing
            name = "publish_prepared_output_index"
            original_index = getattr(module, name)

            def interrupt_index(*args: object, **kwargs: object) -> None:
                original_index(*args, **kwargs)
                msg = "interrupted during index publication"
                raise OSError(msg)

            patch.setattr(module, name, interrupt_index)
        with pytest.raises(OSError, match="interrupted"):
            split_all(item, config=config)

    if boundary == "receipt":
        monkeypatch.setattr(processing, "encode_frames_to_path", Mock(side_effect=AssertionError("encoded twice")))
    clips = split_all(item, config=config)
    assert len(clips) == 1
    assert len(output_index_record(clips[0])["source_frame_ids"]) == 30
    episode = assemble_outcomes(pa.Table.from_pylist(clips, schema=SENSOR_OUTCOME_SCHEMA)).to_pylist()[0]
    with output_index.open_episode_camera(episode, "front") as window:
        assert len(list(window.frames())) == 30
    assert not list(Path(config.output.path).rglob("*.npy"))
    capfd.readouterr()


@pytest.mark.parametrize("missing", ["index", "artifact"])
def test_episode_reader_requires_a_complete_output_index(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    missing: str,
) -> None:
    """Readers reject artifacts removed after successful creation."""
    root = tmp_path / "recordings"
    make_session(root, "session-000", frames=30)
    config = make_config(root, tmp_path / "media")
    clips = split_all({"source_session_id": "session-000", "session_uri": str(root / "session-000")}, config=config)
    assembled = assemble_outcomes(pa.Table.from_pylist(clips, schema=SENSOR_OUTCOME_SCHEMA))
    if missing == "artifact":
        Path(clips[0]["index_uri"]).unlink()
    else:
        clips[0]["index_uri"] = str(tmp_path / "missing-index.arrow")
        assembled = assemble_outcomes(pa.Table.from_pylist(clips, schema=SENSOR_OUTCOME_SCHEMA))
    with pytest.raises((ValueError, FileNotFoundError)):
        output_index.require_episode_index(assembled.to_pylist()[0], "front")


@pytest.mark.parametrize("retry_conflict", [False, True])
@pytest.mark.parametrize("whole_session", [False, True])
def test_camera_publication_retry_and_completed_reuse(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    *,
    retry_conflict: bool,
    whole_session: bool,
) -> None:
    """Incomplete publication retries preserve bytes; a committed receipt skips encoding and payload reads."""
    root = tmp_path / "recordings"
    frames = 90 if whole_session else 30
    make_session(root, "session-000", frames=frames)
    config = make_config(root, tmp_path / "media", whole_session=whole_session)
    item = {"source_session_id": "session-000", "session_uri": str(root / "session-000")}
    read_bytes = Path.read_bytes

    def forbid_mp4_read_bytes(path: Path) -> bytes:
        if path.suffix == ".mp4":
            msg = "MP4 payload must stay file-backed"
            raise AssertionError(msg)
        return read_bytes(path)

    with monkeypatch.context() as patch:
        write = output_index.write_if_absent

        def fail_index(location: str, *args: Any, **kwargs: Any) -> bool:  # noqa: ANN401 -- publication boundary
            if location.endswith(".arrow"):
                msg = "index staging interrupted"
                raise OSError(msg)
            return write(location, *args, **kwargs)

        patch.setattr(output_index, "write_if_absent", fail_index)
        with pytest.raises(OSError, match="index staging interrupted"):
            split_all(item, config=config)
    media = next(Path(config.output.path).rglob("*.mp4"))
    with media.open("rb") as stream:
        expected_sha256 = hashlib.sha256(stream.read()).hexdigest()
    if retry_conflict:
        with media.open("r+b") as stream:
            stream.write(b"conflicting bytes")
        with pytest.raises(ValueError, match="already exists with different bytes"):
            split_all(item, config=config)
        assert (
            output_index.find_output_index(
                str(media), uri=str(media.parents[1] / "index/camera/front.mp4.index.arrow"), storage_profile="default"
            )
            is None
        )
    else:
        clips = split_all(item, config=config)
        assert len(clips) == 1
        assert clips[0]["media_sha256"] == expected_sha256
        episode = assemble_outcomes(pa.Table.from_pylist(clips, schema=SENSOR_OUTCOME_SCHEMA)).to_pylist()[0]
        with output_index.open_episode_camera(episode, "front") as window:
            assert len(list(window.frames())) == frames
        monkeypatch.setattr(processing, "encode_frames_to_path", Mock(side_effect=AssertionError("encoded twice")))
        monkeypatch.setattr(Path, "read_bytes", forbid_mp4_read_bytes)
        assert len(split_all(item, config=config)) == 1
    capfd.readouterr()
