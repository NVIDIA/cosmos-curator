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

"""Unit tests for the function the Ray Data stage runs on one session."""

import datetime
import pathlib
import pickle
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from typing import Any

import lance
import numpy as np
import pyarrow as pa
import pytest
from loguru import logger

from cosmos_curator.next.recipes.data_integrity import processing, session_runner, store, store_schema
from cosmos_curator.next.recipes.data_integrity.config import ResolvedDataIntegrityConfig
from cosmos_curator.next.recipes.data_integrity.session_runner import MISSING, plan_session
from cosmos_curator.next.recipes.mp4_index import processing as mp4_index_processing
from cosmos_curator.next.recipes.mp4_index.config import ResolvedMp4IndexConfig
from cosmos_curator.next.recipes.mp4_index.contracts import CONTAINER_KIND_NONFRAGMENTED, make_video_id
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.next.utils.uris import normalize_location
from cosmos_curator.sensors.data_integrity.evaluation import EvaluationStatus
from cosmos_curator.sensors.data_integrity.instruments import NAME_ORDERING, SESSION_INSTRUMENTS
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import (
    CAMERA_INSTRUMENTS,
    CAMERA_METRICS,
    SESSION_METRICS,
)
from tests.cosmos_curator.next.recipes.mp4_index._record_fixtures import read_index_rows, write_index_rows

RUN_ID = "0" * 32
CREATED_AT = datetime.datetime(2026, 8, 20, 12, 0, tzinfo=datetime.UTC)
#: Write stamps for tests that stack runs, distinct so which row is newest never ties.
_EARLIER = datetime.datetime(2026, 8, 21, tzinfo=datetime.UTC)
_LATER = datetime.datetime(2026, 8, 22, tzinfo=datetime.UTC)
_LATEST = datetime.datetime(2026, 8, 23, tzinfo=datetime.UTC)

#: How many metrics a camera with a usable declared rate produces, and so how many
#: measurement rows and evaluations it contributes.
NUM_METRICS = len(CAMERA_INSTRUMENTS)

#: Sensor timeline when present, else container PTS. These fixtures are encoded clips with
#: no recorder clock, so EOF alone would leave every session incomplete; tests about the
#: default say so by passing ``alignment_fields=None``.
_EOF_OR_PTS = ("eof_ns", "edited_pts_ns")


def _config(
    session: pathlib.Path,
    *,
    names: Sequence[str] = ("front", "rear"),
    thresholds: dict[str, Any] | None = None,
    mp4_index_uri: str | None = None,
    alignment_fields: tuple[str, ...] | None = _EOF_OR_PTS,
    gps_glob: str | None = None,
    glob: str | None = None,
    **execution: Any,  # noqa: ANN401
) -> ResolvedDataIntegrityConfig:
    """Resolve a config over one local session: one camera per name reading ``<name>.mp4``, and a group over them.

    ``glob`` gives every camera that one glob instead; ``alignment_fields=None`` asks for EOF only.
    """
    container: dict[str, Any] = {"kind": "mp4", "timestamp_fields": list(alignment_fields or ("eof_ns",))}
    if mp4_index_uri is not None:
        container["index_uri"] = mp4_index_uri
    sources: dict[str, Any] = {f"{name}_files": {"glob": [glob or f"{name}.mp4"]} for name in names}
    sensors: dict[str, Any] = {
        name: {"type": "camera", "source": f"{name}_files", "clock": "vehicle", "container": container}
        for name in names
    }
    metrics: dict[str, Any] = {f"{name}_timing": {"sensor": name, "metrics": CAMERA_METRICS} for name in names}
    metrics["rig"] = {"sensors": list(names), "metrics": SESSION_METRICS}
    if gps_glob is not None:
        sources["gps_files"] = {"glob": [gps_glob]}
        sensors["gps"] = {
            "type": "gps",
            "source": "gps_files",
            "expected_hz": 1.0,
            "container": {"kind": "mcap", "topic": "/gps"},
        }
        metrics["gps_timing"] = {"sensor": "gps", "metrics": ["timestamp_ordering"]}
    return ResolvedDataIntegrityConfig.model_validate(
        {
            "schema_version": 2,
            "kind": "data-integrity",
            "input": {"sessions": [str(session)]},
            "output": {"store_root": str(session.parent / "di-store")},
            "checks": {"thresholds": thresholds or {}},
            "execution": execution,
            "sources": sources,
            "sensors": sensors,
            "metrics": metrics,
        }
    )


@pytest.fixture
def session(tmp_path: pathlib.Path, h264_video: Callable[..., bytes]) -> pathlib.Path:
    """Build a session directory holding two readable cameras."""
    path = tmp_path / "clips" / "session"
    path.mkdir(parents=True)
    (path / "front.mp4").write_bytes(h264_video())
    (path / "rear.mp4").write_bytes(h264_video())
    return path


def _check(session: pathlib.Path, **config: Any) -> dict[str, object]:  # noqa: ANN401
    """Measure one session the way the Ray stage does."""
    return processing.check_session(
        {"session_path": str(session)}, config=_config(session, **config), run_id=RUN_ID, created_at=CREATED_AT
    )


def _rows(record: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    """Unpack the opaque payload the driver appends."""
    return pickle.loads(record["rows"])  # type: ignore[arg-type]  # noqa: S301 -- written by check_session


def _timestamp_sources(record: dict[str, object]) -> dict[str, object]:
    """Which clock each measured sensor input was timed on, keyed by its source."""
    return {str(row["source"]): row["timestamp_source"] for row in _rows(record)[store_schema.STREAM_DATASET]}


def _session_row(record: dict[str, object]) -> dict[str, object]:
    (row,) = _rows(record)[store_schema.SESSION_DATASET]
    return row


def _manifest(session: pathlib.Path, *videos: pathlib.Path) -> str:
    """Index *videos* with the mp4-index recipe and write the manifest a run would be pointed at.

    A real manifest rather than hand-written rows: the key the indexer stores, the size
    it records and its schema version all have to line up for a lookup to hit.
    """
    config = ResolvedMp4IndexConfig.model_validate(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {
                "path_prefix": str(session),
                "globs": ["*.mp4"],
                "container_kind": CONTAINER_KIND_NONFRAGMENTED,
            },
            "output": {"path": str(session.parent / "mp4-index")},
        }
    )
    tables = []
    for video in videos:
        # Normalized the way discovery spells a source, since that is the key a lookup
        # builds from one and the key this row has to match.
        location = normalize_location(str(video))
        result = mp4_index_processing.process_one_video(
            {"video_id": make_video_id(location), "media_location": location}, config=config
        )
        assert result["status"] == "success", result["error_message"]
        tables.append(mp4_index_processing.result_table(result))
    uri = str(session.parent / "mp4-index" / "manifest.lance")
    lance.write_dataset(pa.concat_tables(tables), uri)
    return uri


#: A recorder epoch, so a bound on this clock cannot be mistaken for container PTS near zero.
_SENSOR_EPOCH_NS = 1_767_225_600_000_000_000  # 2026-01-01T00:00:00Z
_FRAME_PERIOD_NS = 33_333_333


def _add_eof_to_manifest(manifest_uri: str, *, reorder: bool = False) -> dict[str, list[int]]:
    """Fill ``eof_ns`` on every manifest row, as an index extension would, and return it per source.

    Each frame's end-of-frame time follows its presentation rank, not its decode
    position, so on a reordered stream the stored column is out of order and only a
    reader that applies presentation order sees a clean clock.

    ``reorder`` rewrites the composition offsets so decode samples 0, 1, 2 present as
    1, 2, 0 -- the shape B-frames give a stream. Done on the row rather than with a
    B-frame clip, because the checked-in one carries a single constant offset that its
    edit list cancels, which leaves presentation order equal to decode order. The video
    is never opened for an indexed stream, so the row is all that has to say it.
    """
    rows = read_index_rows(manifest_uri)
    eof_by_source: dict[str, list[int]] = {}
    for row in rows:
        frames = row["frames"]
        if reorder:
            ticks_per_frame = frames[1]["dts_ticks"] - frames[0]["dts_ticks"]
            ranks = [2, 0, 1, *range(3, len(frames))]
            for sample, (frame, rank) in enumerate(zip(frames, ranks, strict=True)):
                frame["composition_offset_ticks"] = (rank - sample + 2) * ticks_per_frame
        pts_ticks = np.array(
            [frame["dts_ticks"] + (frame["composition_offset_ticks"] or 0) for frame in frames], dtype=np.int64
        )
        presentation_rank = np.argsort(np.argsort(pts_ticks, kind="stable"), kind="stable")
        for frame, rank in zip(frames, presentation_rank, strict=True):
            frame["eof_ns"] = _SENSOR_EPOCH_NS + int(rank) * _FRAME_PERIOD_NS
        eof_by_source[str(row["media_location"])] = [frame["eof_ns"] for frame in frames]
    write_index_rows(rows, manifest_uri)
    return eof_by_source


def _stream_rows(record: dict[str, object]) -> dict[str, dict[str, object]]:
    """Return each sensor-input row, keyed by its source."""
    return {str(row["source"]): row for row in _rows(record)[store_schema.STREAM_DATASET]}


def _ordering_status(record: dict[str, object], source: str) -> object:
    """Return the stored ordering verdict for *source*."""
    stream_id = _stream_rows(record)[source]["stream_id"]
    return next(
        row["check_status"]
        for row in _rows(record)[store_schema.EVALUATION_DATASET]
        if row["stream_id"] == stream_id and row["metric_name"] == NAME_ORDERING
    )


@pytest.fixture(autouse=True)
def _forget_opened_manifests() -> Iterator[None]:
    """Clear the per-process manifest cache, since several tests here open different manifests."""
    processing._mp4_lookup_index_open.cache_clear()
    yield
    processing._mp4_lookup_index_open.cache_clear()


def test_a_session_resolves_each_sensor_to_its_file(session: pathlib.Path) -> None:
    """Listing is the first half of the task, and it is the runner's own planning."""
    inputs = plan_session(str(session), _config(session))

    assert inputs.files == {"front": str(session / "front.mp4"), "rear": str(session / "rear.mp4")}
    assert inputs.unresolved == {}


def test_no_configured_manifest_means_no_lookup(session: pathlib.Path) -> None:
    """The index is opt-in: an unconfigured run must not reach for a dataset at all."""
    assert processing.open_mp4_indexes(_config(session)) == {}


def test_a_manifest_that_cannot_be_read_fails_rather_than_reading_the_videos(session: pathlib.Path) -> None:
    """Falling back would measure these sessions differently from the rest of the run, silently."""
    manifest = session / "not-a-manifest.lance"
    # A real Lance dataset that is not a manifest, so opening it raises.
    lance.write_dataset(pa.table({"unrelated": [1]}), manifest)

    with pytest.raises(ValueError, match="could not be read") as failure:
        processing.open_mp4_indexes(_config(session, mp4_index_uri=str(manifest)))

    assert str(manifest) in str(failure.value)


def test_a_manifest_that_does_not_exist_fails_rather_than_counting_as_unconfigured(session: pathlib.Path) -> None:
    """``Mp4IndexLookup.open`` reads absence as "not built yet"; a configured run reads it as a typo."""
    manifest = session / "absent.lance"

    with pytest.raises(ValueError, match="holds no mp4-index manifest") as failure:
        processing.open_mp4_indexes(_config(session, mp4_index_uri=str(manifest)))

    assert str(manifest) in str(failure.value)


def test_a_covered_file_is_measured_from_the_index_and_an_uncovered_one_from_its_video(
    session: pathlib.Path,
) -> None:
    """Plain mp4-index output has no EOF column, so with container PTS allowed both land on it."""
    record = _check(session, mp4_index_uri=_manifest(session, session / "front.mp4"))

    assert _timestamp_sources(record) == {
        str(session / "front.mp4"): "container_pts",
        str(session / "rear.mp4"): "container_pts",
    }


def test_an_indexed_eof_clock_is_what_the_stored_row_measures(session: pathlib.Path) -> None:
    """End to end from a real manifest with ``eof_ns`` to the sensor-input row, on EOF alone.

    A sidecar with other times sits beside the video, so the bounds prove the clock
    came from the index rather than from the deprecated sidecar.
    """
    front = session / "front.mp4"
    with pathlib.Path(f"{front}.timestamps.npy").open("wb") as stream:
        np.save(stream, np.arange(30, dtype=np.int64) * 7, allow_pickle=False)
    manifest_uri = _manifest(session, front)
    eof_ns = _add_eof_to_manifest(manifest_uri)[normalize_location(str(front))]

    record = _check(session, names=("front",), mp4_index_uri=manifest_uri, alignment_fields=None)

    row = _stream_rows(record)[str(front)]
    assert row["timestamp_source"] == "sensor"
    assert row["num_samples"] == len(eof_ns)
    assert row["start_ns"] == _SENSOR_EPOCH_NS
    assert row["end_ns"] == max(eof_ns)
    assert _ordering_status(record, str(front)) == EvaluationStatus.PASS.value


def test_an_indexed_eof_clock_on_a_reordered_stream_is_read_in_presentation_order(session: pathlib.Path) -> None:
    """B-frames store samples out of display order, and the EOF column with them."""
    clip = session / "front.mp4"
    manifest_uri = _manifest(session, clip)
    eof_ns = _add_eof_to_manifest(manifest_uri, reorder=True)[normalize_location(str(clip))]
    assert np.any(np.diff(eof_ns) < 0), "the fixture must store EOF out of order, or this proves nothing"

    record = _check(session, names=("front",), mp4_index_uri=manifest_uri, alignment_fields=None)

    row = _stream_rows(record)[str(clip)]
    assert row["timestamp_source"] == "sensor"
    assert row["start_ns"] == _SENSOR_EPOCH_NS
    assert row["end_ns"] == max(eof_ns)
    assert _ordering_status(record, str(clip)) == EvaluationStatus.PASS.value


def test_a_camera_without_a_sensor_clock_leaves_its_session_incomplete(session: pathlib.Path) -> None:
    """EOF only, and neither a plain index row nor a bare video has one: the session is not measured through."""
    record = _check(session, mp4_index_uri=_manifest(session, session / "front.mp4"), alignment_fields=None)

    assert "no complete camera timestamp column" in str(record["incomplete"])
    assert record["measured_sensor_inputs"] == 0
    assert set(_rows(record)) == {store_schema.SESSION_DATASET}
    assert "no complete camera timestamp column" in str(_session_row(record)["error"])


def test_a_stale_index_row_reads_the_video_it_describes_rather_than_trusting_it(
    session: pathlib.Path,
    h264_video: Callable[..., bytes],
) -> None:
    """A partial or stale index is a miss, not a misconfiguration: this one video is opened."""
    manifest_uri = _manifest(session, session / "front.mp4")
    # Re-encoded longer, so the indexed size no longer matches the bytes there.
    (session / "front.mp4").write_bytes(h264_video(frames=45))
    warnings: list[str] = []
    sink_id = logger.add(warnings.append, level="WARNING")

    try:
        record = _check(session, names=("front",), mp4_index_uri=manifest_uri)
    finally:
        logger.remove(sink_id)

    assert _timestamp_sources(record)[str(session / "front.mp4")] == "container_pts"
    assert any("the index is stale for this video" in warning for warning in warnings)


def test_a_missing_index_artifact_reads_the_video_rather_than_failing_the_session(session: pathlib.Path) -> None:
    """A row whose artifact is gone is a miss like a stale row: this one video is opened instead."""
    manifest_uri = _manifest(session, session / "front.mp4")
    _add_eof_to_manifest(manifest_uri)
    for row in lance.dataset(manifest_uri).to_table(columns=["index_location"]).to_pylist():
        pathlib.Path(row["index_location"]).unlink()
    warnings: list[str] = []
    sink_id = logger.add(warnings.append, level="WARNING")

    try:
        record = _check(session, names=("front",), mp4_index_uri=manifest_uri)
    finally:
        logger.remove(sink_id)

    assert _timestamp_sources(record)[str(session / "front.mp4")] == "container_pts"
    assert any("mp4-index artifact for" in warning for warning in warnings)


def test_a_session_that_cannot_be_listed_is_reported_rather_than_raised(tmp_path: pathlib.Path) -> None:
    """Raising would abort the dataset and discard every session already measured."""
    missing = tmp_path / "absent"

    record = processing.check_session(
        {"session_path": str(missing)}, config=_config(missing), run_id=RUN_ID, created_at=CREATED_AT
    )

    assert record["listing_failed"] is True
    assert "absent" in str(record["incomplete"])
    assert (record["expected_sensor_inputs"], record["measured_sensor_inputs"]) == (2, 0)
    # One row, and only one: nothing under the session was measured.
    rows = _rows(record)
    assert set(rows) == {store_schema.SESSION_DATASET}
    row = _session_row(record)
    assert "could not be listed" in str(row["error"])
    assert (row["num_expected_sensor_inputs"], row["num_measured_sensor_inputs"]) == (2, 0)


@pytest.mark.parametrize("broken", ["unreadable", "corrupt"])
def test_a_file_that_cannot_be_read_leaves_its_session_incomplete_with_no_sensor_rows(
    session: pathlib.Path,
    unreachable_video: Callable[[pathlib.Path], pathlib.Path],
    broken: str,
) -> None:
    """Any read error stops the session: nothing is recorded per sensor, and the session row says why."""
    rear = session / "rear.mp4"
    if broken == "unreadable":
        rear.unlink()
        unreachable_video(rear)
    else:
        rear.write_bytes(b"not a video")

    record = _check(session)

    assert record["listing_failed"] is False
    assert record["incomplete"]
    assert (record["measured_sensor_inputs"], record["failed_metrics"]) == (0, 0)
    assert set(_rows(record)) == {store_schema.SESSION_DATASET}
    row = _session_row(record)
    assert row["error"] == record["incomplete"]
    assert (row["num_expected_sensor_inputs"], row["num_measured_sensor_inputs"]) == (2, 0)


def _check_and_commit(
    session: pathlib.Path,
    *,
    created_at: datetime.datetime,
    thresholds: dict[str, Any] | None = None,
    mp4_index_uri: str,
) -> dict[str, object]:
    """Measure one session and commit its rows the way the pipeline driver does; each call is its own run."""
    config = _config(session, names=("a", "b", "c"), thresholds=thresholds, mp4_index_uri=mp4_index_uri)
    run_id = store.new_run_id()
    record = processing.check_session(
        {"session_path": str(session)}, config=config, run_id=run_id, created_at=created_at
    )
    root = str(config.output.store_root)
    for dataset, rows in _rows(record).items():
        store.append_rows(rows, store.join(root, dataset), store_schema.DATASET_SCHEMAS[dataset], None)
    store.commit_run(
        root,
        run_id=run_id,
        created_at=created_at,
        tool="data-integrity",
        session_path=None,
        thresholds=config.checks.thresholds.to_thresholds(),
        num_streams=int(record["measured_sensor_inputs"]),
        storage_options=None,
    )
    return record


@pytest.fixture
def offset_rig(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
    sensor_timeline: Callable[..., pathlib.Path],
) -> tuple[pathlib.Path, pathlib.Path]:
    """Three cameras that each look healthy, one of them recording two seconds late."""
    rig = tmp_path / "rig"
    rig.mkdir()
    for name, start_ns in (
        ("a.mp4", _SENSOR_EPOCH_NS),
        ("b.mp4", _SENSOR_EPOCH_NS),
        ("c.mp4", _SENSOR_EPOCH_NS + 2_000_000_000),
    ):
        (rig / name).write_bytes(h264_video(frames=30))
        manifest = sensor_timeline(rig / name, frames=30, start_ns=start_ns)
    return rig, manifest


def _deny_camera(monkeypatch: pytest.MonkeyPatch, video: pathlib.Path) -> None:
    """Inject an access failure at lookup; indexed checks do not open media."""
    original = Mp4IndexLookup.indexed_video_for

    def _indexed_video_for(lookup: Mp4IndexLookup, source: str, *, media_size_bytes: int | None = None) -> object:
        if source == str(video):
            message = f"access denied: {source}"
            raise PermissionError(message)
        return original(lookup, source, media_size_bytes=media_size_bytes)

    monkeypatch.setattr(Mp4IndexLookup, "indexed_video_for", _indexed_video_for)


def test_a_rerun_that_cannot_read_a_camera_cannot_turn_a_failed_session_into_a_pass(
    offset_rig: tuple[pathlib.Path, pathlib.Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The complete run fails the session on the late camera; a rerun that cannot read it measures nothing.

    Judged over the two aligned cameras alone the group would pass, so the rerun must
    leave the session INCOMPLETE rather than record that.
    """
    rig, manifest = offset_rig
    root = str(rig.parent / "di-store")
    first = _check_and_commit(rig, mp4_index_uri=str(manifest), created_at=_EARLIER)
    assert first["failed_session_metrics"] > 0
    assert store.session_rollup(root)["status"] == "FAIL"

    with monkeypatch.context() as denied:
        _deny_camera(denied, rig / "c.mp4")
        rerun = _check_and_commit(rig, mp4_index_uri=str(manifest), created_at=_LATER)

    assert (rerun["measured_sensor_inputs"], rerun["failed_session_metrics"]) == (0, 0)
    assert "access denied" in str(rerun["incomplete"])
    (session_row,) = store.read_sessions(root)
    assert (session_row["num_expected_sensor_inputs"], session_row["num_measured_sensor_inputs"]) == (3, 0)
    assert [entry["status"] for entry in store.session_rollup(root)["sessions"]] == ["INCOMPLETE"]
    assert not [row for row in store.read_streams(root) if row["run_id"] == session_row["run_id"]]


def test_a_complete_run_after_an_incomplete_one_restores_the_verdict(
    offset_rig: tuple[pathlib.Path, pathlib.Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that reads every camera again decides the session, and no run's history is lost."""
    rig, manifest = offset_rig
    root = str(rig.parent / "di-store")
    _check_and_commit(rig, mp4_index_uri=str(manifest), created_at=_EARLIER)
    with monkeypatch.context() as denied:
        _deny_camera(denied, rig / "c.mp4")
        _check_and_commit(rig, mp4_index_uri=str(manifest), created_at=_LATER)
    assert store.session_rollup(root)["status"] == "INCOMPLETE"

    _check_and_commit(rig, mp4_index_uri=str(manifest), created_at=_LATEST)

    assert store.session_rollup(root)["status"] == "FAIL"
    history = store.read_sessions(root, latest=False)
    assert sorted(row["num_measured_sensor_inputs"] for row in history) == [0, 3, 3]


def test_a_complete_run_under_another_policy_cannot_vouch_for_an_earlier_runs_verdicts(
    offset_rig: tuple[pathlib.Path, pathlib.Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session's verdicts must come from the run that wrote its newest row."""
    rig, manifest = offset_rig
    root = str(rig.parent / "di-store")
    _check_and_commit(rig, mp4_index_uri=str(manifest), created_at=_EARLIER)
    with monkeypatch.context() as denied:
        _deny_camera(denied, rig / "c.mp4")
        _check_and_commit(rig, mp4_index_uri=str(manifest), created_at=_LATER)
    other_policy = {"max_gaps": 99}
    _check_and_commit(rig, mp4_index_uri=str(manifest), created_at=_LATEST, thresholds=other_policy)

    default = store.policy_id(_config(rig).checks.thresholds.to_thresholds())
    other = store.policy_id(_config(rig, thresholds=other_policy).checks.thresholds.to_thresholds())
    assert [entry["status"] for entry in store.session_rollup(root, policy=default)["sessions"]] == ["INCOMPLETE"]
    assert [entry["status"] for entry in store.session_rollup(root, policy=other)["sessions"]] == ["FAIL"]


def test_every_record_carries_every_column(session: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """One Arrow type per column across blocks, which is why ``incomplete`` is "" and not None."""
    measured = _check(session)
    unlistable = processing.check_session(
        {"session_path": str(tmp_path / "absent")},
        config=_config(tmp_path / "absent"),
        run_id=RUN_ID,
        created_at=CREATED_AT,
    )

    assert set(measured) == set(unlistable)
    assert {type(value) for value in (measured["incomplete"], unlistable["incomplete"])} == {str}
    assert {type(value) for value in (measured["listing_failed"], unlistable["listing_failed"])} == {bool}
    assert measured["incomplete"] == ""


def test_a_session_yields_the_rows_of_every_sensor_it_holds(session: pathlib.Path) -> None:
    """One task covers the whole session: a row per sensor input, its metrics and the group's."""
    record = _check(session)
    rows = _rows(record)

    assert (record["expected_sensor_inputs"], record["measured_sensor_inputs"]) == (2, 2)
    assert len(rows[store_schema.STREAM_DATASET]) == 2
    assert len(rows[store_schema.EVALUATION_DATASET]) == 2 * NUM_METRICS
    assert sum(len(rows[store_schema.metric_dataset_path(spec.name)]) for spec in CAMERA_INSTRUMENTS) == 2 * NUM_METRICS
    assert {row["group_name"] for row in rows[store_schema.SESSION_EVALUATION_DATASET]} == {"rig"}
    row = _session_row(record)
    assert (row["error"], row["unresolved_sensor_names"]) == (None, [])


def test_a_failing_session_metric_is_counted_in_the_record(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
    sensor_timeline: Callable[..., pathlib.Path],
) -> None:
    """The counter the driver sums into the run summary, which no store row states."""
    ragged = tmp_path / "ragged"
    ragged.mkdir()
    for name, frames in (("front.mp4", 30), ("rear.mp4", 60)):
        (ragged / name).write_bytes(h264_video(frames=frames))
        manifest = sensor_timeline(ragged / name, frames=frames)

    record = _check(ragged, mp4_index_uri=str(manifest), thresholds={"max_non_overlap_percent": 0.0})
    verdicts = {
        row["metric_name"]: row["check_status"] for row in _rows(record)[store_schema.SESSION_EVALUATION_DATASET]
    }

    assert record["failed_metrics"] == 0
    assert record["failed_session_metrics"] == 1
    assert verdicts["multi_sensor_overlap"] == EvaluationStatus.FAIL.value


def test_every_row_carries_the_runs_identity_and_its_session(session: pathlib.Path) -> None:
    """One run id across the invocation, one session path on every row of it."""
    for dataset_rows in _rows(_check(session)).values():
        for row in dataset_rows:
            assert row["run_id"] == RUN_ID
            assert row["session_path"] == str(session)
            assert row["created_at"] == CREATED_AT


def test_an_empty_session_is_incomplete_with_only_its_session_row(tmp_path: pathlib.Path) -> None:
    """An empty session is a fact about the input, not a failure of the task, and it is not measured."""
    empty = tmp_path / "empty"
    empty.mkdir()
    record = _check(empty)
    rows = _rows(record)

    assert record["incomplete"] == "the session holds no files"
    assert (record["listing_failed"], record["measured_sensor_inputs"]) == (False, 0)
    assert set(rows) == {store_schema.SESSION_DATASET}
    row = _session_row(record)
    assert (row["error"], row["timestamp_source"]) == ("the session holds no files", None)
    for spec in SESSION_INSTRUMENTS:
        assert store_schema.session_metric_dataset_path(spec.name) not in rows


def test_the_configured_attempt_budget_reaches_the_retry(
    session: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``execution.session_attempts`` is the retry knob, and it is not decorative."""
    opened: list[str] = []

    def _timeout(source: str, *_a: object, **_k: object) -> AbstractContextManager[object]:
        opened.append(source)
        msg = "read timed out"
        raise TimeoutError(msg)

    monkeypatch.setattr(session_runner, "open_sensor", _timeout)
    monkeypatch.setattr(session_runner.time, "sleep", lambda _s: None)

    record = _check(session, session_attempts=5)

    assert opened == [str(session / "front.mp4")] * 5
    assert record["incomplete"] == "read timed out"


def test_the_payload_names_only_datasets_the_driver_can_write(session: pathlib.Path) -> None:
    """The payload's keys and the schemas they are written under are one contract."""
    assert set(_rows(_check(session))) <= set(store_schema.DATASET_SCHEMAS)


def test_a_session_missing_its_gps_is_incomplete_and_names_it(session: pathlib.Path) -> None:
    """The Ray stage reaches the CLI's verdict: configured GPS that is absent leaves the session incomplete."""
    record = _check(session, gps_glob="recorder-*/gps.mcap")

    assert record["incomplete"] == "sensor 'gps': missing"
    assert (record["expected_sensor_inputs"], record["measured_sensor_inputs"]) == (3, 0)
    row = _session_row(record)
    assert (row["unresolved_sensor_names"], row["unresolved_reasons"]) == (["gps"], [MISSING])


def test_a_glob_matching_two_cameras_is_ambiguous(session: pathlib.Path) -> None:
    """``*.mp4`` names both files, so neither is measured under one name."""
    record = _check(session, names=("camera",), glob="*.mp4")

    assert record["incomplete"] == "sensor 'camera': ambiguous"
    assert _session_row(record)["unresolved_reasons"] == ["ambiguous"]


def test_an_empty_session_stays_empty_when_gps_is_configured(tmp_path: pathlib.Path) -> None:
    """A wrong session path must still count as empty, not as a session missing its GPS."""
    empty = tmp_path / "empty"
    empty.mkdir()

    record = _check(empty, gps_glob="recorder-*/gps.mcap")

    assert record["incomplete"] == "the session holds no files"
    assert _session_row(record)["unresolved_sensor_names"] == []


def test_a_session_leaves_files_under_a_nested_session_to_it(
    session: pathlib.Path, h264_video: Callable[..., bytes]
) -> None:
    """A recursive glob would match the nested session's camera too; the record's ``nested`` keeps it out."""
    child = session / "child"
    child.mkdir()
    (child / "front.mp4").write_bytes(h264_video())
    config = _config(session, names=("front",))
    recursive = config.model_copy(
        update={
            "sources": {"front_files": config.sources["front_files"].model_copy(update={"glob": ("**/front.mp4",)})}
        }
    )

    alone = processing.check_session(
        {"session_path": str(session)}, config=recursive, run_id=RUN_ID, created_at=CREATED_AT
    )
    parent = processing.check_session(
        {"session_path": str(session), "nested": [str(child)]}, config=recursive, run_id=RUN_ID, created_at=CREATED_AT
    )

    assert alone["incomplete"] == "sensor 'front': ambiguous"
    assert set(_stream_rows(parent)) == {str(session / "front.mp4")}
