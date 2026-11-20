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
"""Tests for the mp4-index Ray Data driver, including index artifact reuse end to end.

``process_one_video`` is tested directly (no Ray) in ``test_processing.py``. ``run_config`` is
tested here: the reconciliation/skip-known-failure paths without starting Ray at all (pre-seeded
tables), and the real dispatch/publish/error-log paths through a real small local Ray Data run --
covering discovery, container_kind-declared dispatch, and a video whose artifact is already
present but whose manifest row is not, run against a media file whose boxes were since corrupted
at the same size: if the run still succeeds, its boxes were never read.

``input.container_kind`` is a whole-run declaration, not a per-video fact, so a single
``run_config`` call here only ever targets one container shape -- there is no "mixed corpus in
one run" scenario to test.
"""

import os
import pathlib
from datetime import UTC, datetime
from typing import Any, Self

import lance  # type: ignore[import-untyped]
import pyarrow as pa  # type: ignore[import-untyped]
import pytest
import ray

from cosmos_curator.core.utils import environment
from cosmos_curator.next.recipes.mp4_index import config, pipeline
from cosmos_curator.next.recipes.mp4_index.contracts import (
    ERROR_SCHEMA,
    INDEXER_PYAV,
    RECORD_SCHEMA_VERSION,
    VIDEO_MANIFEST_SCHEMA,
    derive_session_and_camera,
    make_session_camera_id,
    make_video_id,
)
from cosmos_curator.next.recipes.mp4_index.processing import process_one_video
from cosmos_curator.next.utils import lance_fragment_recovery
from cosmos_curator.next.utils.lance_utils import LANCE_DATA_STORAGE_VERSION
from tests.cosmos_curator.next.recipes.mp4_index._record_fixtures import artifact_record, artifact_row
from tests.cosmos_curator.sensors.containers.mp4 import _box_fixtures as bf


def _write_synthetic_nonfragmented_mp4(path: pathlib.Path, *, frame_count: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    moov_box = bf.synthetic_moov(frame_count=frame_count, keyframe_index=0, ctts_offset=None)
    path.write_bytes(bf.synthetic_nonfragmented_mp4(moov_box, frame_count=frame_count))


def _write_synthetic_fragmented_mp4(path: pathlib.Path) -> None:
    """Write a real, byte-accurate fragmented file -- fragment_table.py's own parser must accept it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    moov_box = bf.synthetic_fragmented_moov()
    buf = bf.ftyp_box() + moov_box
    for i in range(3):
        buf += bf.pack_moof(bf.real_traf(decode_time=i, data_offset=32, sample_size=100, is_keyframe=i == 0))
        buf += bf.pack_box("mdat", b"video-bytes" * 20)
    path.write_bytes(buf)


def _publish_manifest_row(manifest_row: dict[str, object], manifest_lance_uri: str) -> None:
    """Stage and commit one manifest row directly, bypassing Ray entirely -- pre-seeds a table."""
    table = pa.Table.from_pylist([manifest_row], schema=VIDEO_MANIFEST_SCHEMA)
    lance_fragment_recovery.open_or_create_table(
        uri=manifest_lance_uri,
        storage_profile="default",
        schema=VIDEO_MANIFEST_SCHEMA,
        data_storage_version=LANCE_DATA_STORAGE_VERSION,
        kind="mp4-index",
    )
    candidate = lance_fragment_recovery.write_row_fragment(
        table,
        uri=manifest_lance_uri,
        storage_profile="default",
        schema=VIDEO_MANIFEST_SCHEMA,
        id_column="video_id",
        data_storage_version=LANCE_DATA_STORAGE_VERSION,
    )
    assert candidate is not None
    lance_fragment_recovery.append_row_fragment(
        candidate,
        uri=manifest_lance_uri,
        storage_profile="default",
        schema=VIDEO_MANIFEST_SCHEMA,
        id_column="video_id",
        kind="mp4-index",
        operation="append-video",
        data_storage_version=LANCE_DATA_STORAGE_VERSION,
        attempts=1,
    )


def _publish_error_row(errors_lance_uri: str, *, video_id: str, error_type: str = "BoxNotFoundError") -> None:
    """Stage one ERROR_SCHEMA row directly -- pre-seeds a known-failure table for a test."""
    table = pa.Table.from_pylist(
        [
            {
                "video_id": video_id,
                "media_location": "s3://unused/unused.mp4",
                "error_type": error_type,
                "error_message": "pre-seeded for a test",
                "attempted_at": datetime.now(UTC),
            }
        ],
        schema=ERROR_SCHEMA,
    )
    lance.write_dataset(table, errors_lance_uri, mode="create", data_storage_version=LANCE_DATA_STORAGE_VERSION)


def _resolved_config(
    tmp_path: pathlib.Path, *, container_kind: str = "nonfragmented", **execution_overrides: object
) -> config.ResolvedMp4IndexConfig:
    return config.ResolvedMp4IndexConfig.model_validate(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {
                "path_prefix": str(tmp_path / "input"),
                "globs": ["*/unit-*/*.mp4"],
                "container_kind": container_kind,
            },
            "output": {"path": str(tmp_path / "output")},
            "execution": {"session_id_path_depth": 2, **execution_overrides},
        }
    )


def test_run_config_reports_no_sources_without_starting_ray(tmp_path: pathlib.Path) -> None:
    """An empty discovery result returns immediately -- no Ray cluster needed for a no-op run."""
    (tmp_path / "input" / "sess-a" / "unit-00").mkdir(parents=True)
    cfg = _resolved_config(tmp_path)

    summary = pipeline.run_config(cfg)

    assert summary == {
        "videos_discovered": 0,
        "videos_already_extracted": 0,
        "videos_skipped_known_failure": 0,
        "videos_extracted": 0,
        "videos_failed": 0,
        "manifest_lance_uri": str(tmp_path / "output" / "manifest.lance"),
        "errors_lance_uri": str(tmp_path / "output" / "errors.lance"),
        "indices_built": [],
        "error_indices_built": [],
    }


def test_run_config_skips_already_committed_videos_without_starting_ray(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A video already in manifest.lance is excluded before Ray ever starts -- the actual work-skip."""
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)

    manifest_lance_uri = str(tmp_path / "output" / "manifest.lance")
    video_id = make_video_id(str(media_path))
    source_session_id, camera_key = derive_session_and_camera(str(media_path), session_id_path_depth=2)
    cfg = _resolved_config(tmp_path)
    _publish_manifest_row(
        {
            "video_id": video_id,
            "source_session_id": source_session_id,
            "camera_key": camera_key,
            "session_camera_id": make_session_camera_id(source_session_id, camera_key),
            "media_location": str(media_path),
            "media_size_bytes": media_path.stat().st_size,
            "source_width": 640,
            "source_height": 480,
            "source_frame_rate": 30.0,
            "source_frame_count": 1,
            "source_duration_ns": 1_000_000_000,
            "source_video_codec": "h264",
            "index_location": str(tmp_path / "output" / "index" / "unused.mp4.index.arrow"),
            "container_kind": "nonfragmented",
            "record_schema_version": RECORD_SCHEMA_VERSION,
            "extraction_contract_id": cfg.extraction_contract_id(indexer=INDEXER_PYAV),
        },
        manifest_lance_uri,
    )

    def _fail_if_called() -> None:
        msg = "Ray must not start when every candidate is already committed"
        raise AssertionError(msg)

    monkeypatch.setattr(pipeline, "ensure_ray_initialized", _fail_if_called)

    summary = pipeline.run_config(cfg)

    assert summary["videos_discovered"] == 1
    assert summary["videos_already_extracted"] == 1
    assert summary["videos_extracted"] == 0
    assert summary["videos_failed"] == 0
    assert lance.dataset(manifest_lance_uri).count_rows() == 1


def test_run_config_skips_known_failures_by_default_without_starting_ray(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A video with a prior errors.lance row is excluded before Ray starts -- skip_known_failures defaults true."""
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)

    errors_lance_uri = str(tmp_path / "output" / "errors.lance")
    _publish_error_row(errors_lance_uri, video_id=make_video_id(str(media_path)))

    def _fail_if_called() -> None:
        msg = "Ray must not start when every remaining candidate has a known failure"
        raise AssertionError(msg)

    monkeypatch.setattr(pipeline, "ensure_ray_initialized", _fail_if_called)

    cfg = _resolved_config(tmp_path)
    summary = pipeline.run_config(cfg)

    assert summary["videos_discovered"] == 1
    assert summary["videos_skipped_known_failure"] == 1
    assert summary["videos_extracted"] == 0
    assert summary["videos_failed"] == 0
    assert lance.dataset(errors_lance_uri).count_rows() == 1


def test_discover_rows_finds_a_video_under_a_file_uri_path_prefix(tmp_path: pathlib.Path) -> None:
    """A file:// path_prefix discovers the same video a bare local path would, not zero silently.

    Without config-time normalization, is_remote_path("file://...") is False, so discovery
    runs pathlib.Path("file://...").rglob("*") -- a literal, nonexistent relative path that
    silently yields nothing, no error, just a run that discovers (and extracts) 0 videos.
    """
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)

    input_cfg = config.Mp4IndexInputConfig.model_validate(
        {
            "path_prefix": f"file://{tmp_path / 'input'}",
            "globs": ["*/unit-*/*.mp4"],
            "container_kind": "nonfragmented",
        }
    )
    assert input_cfg.path_prefix == str(tmp_path / "input")  # normalized away from file:// at config resolution

    rows = pipeline.discover_rows(input_cfg, storage_profile="default", log_prefix="mp4-index")

    assert len(rows) == 1
    assert rows[0]["media_location"] == str(media_path)


def test_run_config_raises_on_two_video_ids_sharing_one_session_camera_id(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two distinct video_ids deriving the same session_camera_id fail the whole run before Ray starts.

    session_id_path_depth=2 ignores any directory above it -- "batch1/sess-a/unit-00/camera.mp4"
    and "batch2/sess-a/unit-00/camera.mp4" derive identical (source_session_id, camera_key), so
    they'd otherwise publish two "success" manifest rows with ambiguous session/camera ownership,
    and a separate index root would map both to one artifact path. Caught upfront instead, since both video_ids are
    fully known on the driver from path strings alone -- no I/O, no Ray needed to detect it.
    """
    first_path = tmp_path / "input" / "batch1" / "sess-a" / "unit-00" / "camera.mp4"
    second_path = tmp_path / "input" / "batch2" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(first_path)
    _write_synthetic_nonfragmented_mp4(second_path)

    def _fail_if_called() -> None:
        msg = "Ray must not start when a session_camera_id collision is detected"
        raise AssertionError(msg)

    monkeypatch.setattr(pipeline, "ensure_ray_initialized", _fail_if_called)

    cfg = config.ResolvedMp4IndexConfig.model_validate(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {
                "path_prefix": str(tmp_path / "input"),
                "globs": ["*/*/unit-*/*.mp4"],
                "container_kind": "nonfragmented",
            },
            "output": {"path": str(tmp_path / "output")},
            "execution": {"session_id_path_depth": 2},
        }
    )

    with pytest.raises(pipeline.SessionCameraIdCollisionError, match="sess-a/unit-00/camera"):
        pipeline.run_config(cfg)


@pytest.mark.integration
def test_run_config_raises_on_a_session_camera_id_collision_against_an_already_committed_video(
    tmp_path: pathlib.Path, curator_io_cluster: None
) -> None:
    """A new candidate deriving an already-committed session_camera_id under a different video_id is refused.

    Two runs over disjoint batch prefixes can derive the same (source_session_id, camera_key) --
    and therefore the same separate-root artifact path -- for two genuinely different
    video_ids. The in-batch check alone misses this: the second run's own candidate set has no
    internal collision, only a collision against history.
    """
    del curator_io_cluster
    first_path = tmp_path / "input" / "batch1" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(first_path)
    first_cfg = config.ResolvedMp4IndexConfig.model_validate(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {
                "path_prefix": str(tmp_path / "input" / "batch1"),
                "globs": ["*/unit-*/*.mp4"],
                "container_kind": "nonfragmented",
            },
            "output": {"path": str(tmp_path / "output")},
            "execution": {"session_id_path_depth": 2},
        }
    )
    first = pipeline.run_config(first_cfg)
    assert first["videos_extracted"] == 1

    second_path = tmp_path / "input" / "batch2" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(second_path)
    second_cfg = config.ResolvedMp4IndexConfig.model_validate(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {
                "path_prefix": str(tmp_path / "input" / "batch2"),
                "globs": ["*/unit-*/*.mp4"],
                "container_kind": "nonfragmented",
            },
            "output": {"path": str(tmp_path / "output")},
            "execution": {"session_id_path_depth": 2},
        }
    )

    with pytest.raises(pipeline.SessionCameraIdCollisionError, match="sess-a/unit-00/camera"):
        pipeline.run_config(second_cfg)


@pytest.mark.integration
def test_run_config_end_to_end_over_a_real_local_ray_data_run_nonfragmented(
    tmp_path: pathlib.Path, curator_io_cluster: None
) -> None:
    """A real (local) Ray Data run declared non-fragmented: an artifact with moov, a frame index, and metadata.

    Depends on ``curator_io_cluster`` because ``run_config`` reserves ``curator_io`` unconditionally;
    without it, an integration test elsewhere in this directory that starts Ray first without that
    resource would leave this test's own dispatch unable to schedule (Ray stays up for the session).
    """
    del curator_io_cluster
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)

    cfg = _resolved_config(tmp_path, container_kind="nonfragmented")
    summary = pipeline.run_config(cfg)

    assert summary["videos_discovered"] == 1
    assert summary["videos_extracted"] == 1
    assert summary["videos_failed"] == 0
    assert summary["indices_built"] == ["video_id", "media_location", "session_camera_id"]
    assert lance.dataset(summary["manifest_lance_uri"]).count_rows() == 1
    assert lance.dataset(summary["errors_lance_uri"]).count_rows() == 0

    row = lance.dataset(summary["manifest_lance_uri"]).to_table().to_pylist()[0]
    assert row["video_id"] == make_video_id(str(media_path))
    assert row["container_kind"] == "nonfragmented"
    assert row["index_location"] == str(tmp_path / "output" / "index" / "sess-a" / "unit-00" / "camera.mp4.index.arrow")
    frame_table, metadata_row = artifact_record(row)
    assert frame_table.num_rows == 1
    assert row["source_width"] == metadata_row["width"]
    assert row["source_video_codec"] == metadata_row["codec_name"]
    assert artifact_row(row["index_location"])["moofs"] == []


@pytest.mark.integration
def test_run_config_end_to_end_over_a_real_local_ray_data_run_fragmented(
    tmp_path: pathlib.Path, curator_io_cluster: None
) -> None:
    """A real (local) Ray Data run declared fragmented: its artifact holds the moov and every moof.

    Depends on ``curator_io_cluster``; see the nonfragmented test above for why.
    """
    del curator_io_cluster
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_fragmented_mp4(media_path)

    cfg = _resolved_config(tmp_path, container_kind="fragmented")
    summary = pipeline.run_config(cfg)

    assert summary["videos_discovered"] == 1
    assert summary["videos_extracted"] == 1
    assert summary["videos_failed"] == 0
    assert lance.dataset(summary["manifest_lance_uri"]).count_rows() == 1

    row = lance.dataset(summary["manifest_lance_uri"]).to_table().to_pylist()[0]
    assert row["video_id"] == make_video_id(str(media_path))
    assert row["container_kind"] == "fragmented"
    stored = artifact_row(row["index_location"])
    assert stored["moov_bytes"]
    assert len(stored["moofs"]) == 3


@pytest.mark.integration
def test_run_config_rerun_reconciles_and_extracts_nothing_new(tmp_path: pathlib.Path, curator_io_cluster: None) -> None:
    """A second run against the same config extracts nothing new -- the single most important correctness check.

    Depends on ``curator_io_cluster``; see the nonfragmented test above for why.
    """
    del curator_io_cluster
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)
    cfg = _resolved_config(tmp_path)

    first = pipeline.run_config(cfg)
    second = pipeline.run_config(cfg)

    assert first["videos_extracted"] == 1
    assert second["videos_extracted"] == 0
    assert second["videos_already_extracted"] == 1
    assert lance.dataset(first["manifest_lance_uri"]).count_rows() == 1


@pytest.mark.integration
def test_run_config_a_failing_video_lands_in_the_error_log(tmp_path: pathlib.Path, curator_io_cluster: None) -> None:
    """A video with no moov box fails cleanly through the real Ray path and is recorded in errors.lance.

    Depends on ``curator_io_cluster``; see the nonfragmented test above for why.
    """
    del curator_io_cluster
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    media_path.parent.mkdir(parents=True)
    media_path.write_bytes(bf.pack_box("ftyp", b"isom") + bf.pack_box("mdat", b"data"))  # no moov

    cfg = _resolved_config(tmp_path)
    summary = pipeline.run_config(cfg)

    assert summary["videos_extracted"] == 0
    assert summary["videos_failed"] == 1
    assert lance.dataset(summary["manifest_lance_uri"]).count_rows() == 0

    errors = lance.dataset(summary["errors_lance_uri"]).to_table().to_pylist()
    assert len(errors) == 1
    assert errors[0]["error_type"] == "BoxNotFoundError"
    assert errors[0]["video_id"] == make_video_id(str(media_path))
    assert summary["error_indices_built"] == ["video_id", "error_type"]


@pytest.mark.integration
def test_run_config_reuses_an_already_written_artifact(tmp_path: pathlib.Path, curator_io_cluster: None) -> None:
    """A video whose artifact already exists, but whose manifest row does not, is never re-extracted.

    The media file's boxes are corrupted at the same size after its artifact is written, so if the
    run tried to refetch moov it would fail with BoxNotFoundError. The run instead succeeds.

    Depends on ``curator_io_cluster``; see the nonfragmented test above for why.
    """
    del curator_io_cluster
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(media_path, frame_count=5)

    cfg = _resolved_config(tmp_path)
    video_id = make_video_id(str(media_path))
    row = {"video_id": video_id, "media_location": str(media_path)}
    assert process_one_video(row, config=cfg)["status"] == "success"
    prefix = bf.ftyp_box()
    media_path.write_bytes(prefix + bf.pack_box("mdat", bytes(media_path.stat().st_size - len(prefix) - 8)))

    summary = pipeline.run_config(cfg)

    assert summary["videos_discovered"] == 1
    assert summary["videos_extracted"] == 1
    assert summary["videos_failed"] == 0
    row = lance.dataset(summary["manifest_lance_uri"]).to_table().to_pylist()[0]
    assert row["video_id"] == video_id
    assert row["source_frame_count"] == 5
    frames, _metadata = artifact_record(row)
    assert frames.num_rows == 5


def test_run_config_fails_before_discovery_when_the_index_root_is_not_writable(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unwritable separate root fails the run before any source is listed or processed."""

    def deny(*_args: object, **_kwargs: object) -> None:
        msg = "write denied"
        raise PermissionError(msg)

    def unexpected_discovery(*_args: object, **_kwargs: object) -> None:
        pytest.fail("discovery must not run when the index root is not writable")

    monkeypatch.setattr(pipeline, "write_media", deny)
    monkeypatch.setattr(pipeline, "discover_rows", unexpected_discovery)

    with pytest.raises(pipeline.IndexRootNotWritableError, match=r"output/index.*write denied"):
        pipeline.run_config(_resolved_config(tmp_path))


def test_index_root_write_probe_leaves_nothing_behind(tmp_path: pathlib.Path) -> None:
    """The probe proves the root is writable and is then removed, so runs leave no debris."""
    config = _resolved_config(tmp_path)

    pipeline._require_writable_index_root(config)

    assert config.output.index_root is not None
    assert list(pathlib.Path(config.output.index_root).iterdir()) == []


def test_an_index_root_probe_that_cannot_be_removed_does_not_fail_the_run(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """Write access is already proven, so a refused delete is reported rather than refusing the run."""
    config = _resolved_config(tmp_path)

    def deny(*_args: object, **_kwargs: object) -> None:
        msg = "delete denied"
        raise PermissionError(msg)

    monkeypatch.setattr(pipeline, "remove_object", deny)

    pipeline._require_writable_index_root(config)

    assert config.output.index_root is not None
    [leftover] = pathlib.Path(config.output.index_root).iterdir()
    assert leftover.name.startswith(".mp4-index-preflight-")
    assert "left a write probe behind" in capfd.readouterr().err


def test_empty_summary_shape() -> None:
    """A no-op summary carries the discovered/already/skipped counts and zeroed extraction fields."""
    summary = pipeline._empty_summary(
        manifest_lance_uri="s3://x/manifest.lance",
        errors_lance_uri="s3://x/errors.lance",
        discovered=5,
        already=2,
        skipped=1,
    )

    assert summary == {
        "videos_discovered": 5,
        "videos_already_extracted": 2,
        "videos_skipped_known_failure": 1,
        "videos_extracted": 0,
        "videos_failed": 0,
        "manifest_lance_uri": "s3://x/manifest.lance",
        "errors_lance_uri": "s3://x/errors.lance",
        "indices_built": [],
        "error_indices_built": [],
    }


class _CapturingDataset:
    """A minimal fake Ray Dataset: records .map()'s own kwargs, chains every other call to itself.

    No real Ray cluster needed -- the same style video-transcode's own test_pipeline.py uses to
    assert on a dispatch call's kwargs without depending on cluster-resource state (which a real
    integration-marked Ray run would make this test sensitive to Ray already being initialized
    without curator_io by an earlier test in the same session).
    """

    def __init__(self) -> None:
        self.map_function: Any = None
        self.map_kwargs: dict[str, Any] = {}

    def map(self, *_args: Any, **kwargs: Any) -> Self:  # noqa: ANN401
        self.map_kwargs = kwargs
        return self

    def repartition(self, *_args: Any, **_kwargs: Any) -> Self:  # noqa: ANN401
        return self

    def map_batches(self, function: Any, *_args: Any, **kwargs: Any) -> Self:  # noqa: ANN401
        if "resources" in kwargs:
            self.map_function = function
            self.map_kwargs = kwargs
        return self

    def iter_batches(self, *_args: Any, **_kwargs: Any) -> list[Any]:  # noqa: ANN401
        return []


@pytest.mark.parametrize(
    ("cpu_count", "io_override", "expected_slots"),
    [(64, None, 64.0), (64, "7", 7.0), (None, None, float(environment.DEFAULT_CURATOR_IO_SLOTS_PER_NODE))],
)
def test_run_config_requests_one_curator_io_slot_per_actor(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_count: int | None,
    io_override: str | None,
    expected_slots: float,
) -> None:
    """Local IO capacity follows CPUs unless overridden; each actor reserves one slot."""
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)

    fake_dataset = _CapturingDataset()
    init_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", lambda **kwargs: init_calls.append(kwargs))
    monkeypatch.setattr(os, "process_cpu_count", lambda: cpu_count)
    if io_override is None:
        monkeypatch.delenv(environment.CURATOR_IO_SLOTS_PER_NODE_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(environment.CURATOR_IO_SLOTS_PER_NODE_ENV_VAR, io_override)
    monkeypatch.setattr(ray.data, "from_items", lambda *_args, **_kwargs: fake_dataset)

    cfg = _resolved_config(tmp_path)
    pipeline.run_config(cfg)

    assert init_calls == [{"local_resources": {environment.CURATOR_IO_RESOURCE_NAME: expected_slots}}]
    assert fake_dataset.map_kwargs["resources"] == {environment.CURATOR_IO_RESOURCE_NAME: 1.0}
    assert fake_dataset.map_kwargs["memory"] == 512 * 1024**2
    assert fake_dataset.map_function is pipeline._ProcessOneVideo
    assert fake_dataset.map_kwargs["fn_constructor_kwargs"] == {"config": cfg, "extension_factory": None}


@pytest.mark.integration
def test_run_config_partial_failure_in_one_batch_commits_successes_and_logs_the_rest(
    tmp_path: pathlib.Path, curator_io_cluster: None
) -> None:
    """One dispatch with a mix of outcomes: the good video lands in the manifest, the bad one in the error log."""
    del curator_io_cluster
    good_path = tmp_path / "input" / "sess-a" / "unit-00" / "good.mp4"
    bad_path = tmp_path / "input" / "sess-b" / "unit-00" / "bad.mp4"
    _write_synthetic_nonfragmented_mp4(good_path)
    bad_path.parent.mkdir(parents=True)
    bad_path.write_bytes(bf.pack_box("ftyp", b"isom") + bf.pack_box("mdat", b"data"))  # no moov

    cfg = _resolved_config(tmp_path)
    summary = pipeline.run_config(cfg)

    assert summary["videos_extracted"] == 1
    assert summary["videos_failed"] == 1

    manifest_rows = lance.dataset(summary["manifest_lance_uri"]).to_table().to_pylist()
    assert [row["video_id"] for row in manifest_rows] == [make_video_id(str(good_path))]

    error_rows = lance.dataset(summary["errors_lance_uri"]).to_table().to_pylist()
    assert len(error_rows) == 1
    assert error_rows[0]["video_id"] == make_video_id(str(bad_path))


@pytest.mark.integration
def test_run_config_all_rows_fail_leaves_the_manifest_empty_and_skips_its_index_rebuild(
    tmp_path: pathlib.Path, curator_io_cluster: None
) -> None:
    """extracted=0: the manifest index rebuild is skipped (nothing to index), but the error log still gets both."""
    del curator_io_cluster
    first_path = tmp_path / "input" / "sess-a" / "unit-00" / "bad1.mp4"
    second_path = tmp_path / "input" / "sess-b" / "unit-00" / "bad2.mp4"
    for path in (first_path, second_path):
        path.parent.mkdir(parents=True)
        path.write_bytes(bf.pack_box("ftyp", b"isom") + bf.pack_box("mdat", b"data"))  # no moov

    cfg = _resolved_config(tmp_path)
    summary = pipeline.run_config(cfg)

    assert summary["videos_extracted"] == 0
    assert summary["videos_failed"] == 2
    assert summary["indices_built"] == []
    assert summary["error_indices_built"] == ["video_id", "error_type"]
    assert lance.dataset(summary["manifest_lance_uri"]).count_rows() == 0
    assert lance.dataset(summary["errors_lance_uri"]).count_rows() == 2


@pytest.mark.integration
def test_run_config_skips_a_known_failure_and_still_dispatches_new_work(
    tmp_path: pathlib.Path, curator_io_cluster: None
) -> None:
    """A known-failure video is skipped by reconciliation while a new candidate in the same run still dispatches."""
    del curator_io_cluster
    known_bad_path = tmp_path / "input" / "sess-a" / "unit-00" / "bad.mp4"
    known_bad_path.parent.mkdir(parents=True)
    known_bad_path.write_bytes(bf.pack_box("ftyp", b"isom") + bf.pack_box("mdat", b"data"))
    _publish_error_row(str(tmp_path / "output" / "errors.lance"), video_id=make_video_id(str(known_bad_path)))

    new_path = tmp_path / "input" / "sess-b" / "unit-00" / "good.mp4"
    _write_synthetic_nonfragmented_mp4(new_path)

    cfg = _resolved_config(tmp_path)
    summary = pipeline.run_config(cfg)

    assert summary["videos_discovered"] == 2
    assert summary["videos_skipped_known_failure"] == 1
    assert summary["videos_extracted"] == 1

    manifest_rows = lance.dataset(summary["manifest_lance_uri"]).to_table().to_pylist()
    assert [row["video_id"] for row in manifest_rows] == [make_video_id(str(new_path))]


@pytest.mark.integration
def test_run_config_retries_a_file_not_found_known_failure_even_with_skip_known_failures_true(
    tmp_path: pathlib.Path, curator_io_cluster: None
) -> None:
    """A video whose only prior failure is FileNotFoundError (e.g. a since-fixed bucket) is dispatched again."""
    del curator_io_cluster
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    _write_synthetic_nonfragmented_mp4(media_path)
    _publish_error_row(
        str(tmp_path / "output" / "errors.lance"),
        video_id=make_video_id(str(media_path)),
        error_type="FileNotFoundError",
    )

    cfg = _resolved_config(tmp_path)
    summary = pipeline.run_config(cfg)

    assert summary["videos_skipped_known_failure"] == 0
    assert summary["videos_extracted"] == 1
    manifest_rows = lance.dataset(summary["manifest_lance_uri"]).to_table().to_pylist()
    assert [row["video_id"] for row in manifest_rows] == [make_video_id(str(media_path))]


@pytest.mark.integration
def test_run_config_retries_a_known_failure_when_skip_known_failures_is_false(
    tmp_path: pathlib.Path, curator_io_cluster: None
) -> None:
    """skip_known_failures=False dispatches a previously-failed video again instead of reconciling it away."""
    del curator_io_cluster
    media_path = tmp_path / "input" / "sess-a" / "unit-00" / "camera.mp4"
    media_path.parent.mkdir(parents=True)
    media_path.write_bytes(bf.pack_box("ftyp", b"isom") + bf.pack_box("mdat", b"data"))  # no moov -- fails

    cfg = _resolved_config(tmp_path)
    first = pipeline.run_config(cfg)
    assert first["videos_failed"] == 1

    _write_synthetic_nonfragmented_mp4(media_path)  # fix the file so a retry actually succeeds
    retry_cfg = _resolved_config(tmp_path, skip_known_failures=False)
    second = pipeline.run_config(retry_cfg)

    assert second["videos_skipped_known_failure"] == 0
    assert second["videos_extracted"] == 1
    manifest_rows = lance.dataset(second["manifest_lance_uri"]).to_table().to_pylist()
    assert [row["video_id"] for row in manifest_rows] == [make_video_id(str(media_path))]
