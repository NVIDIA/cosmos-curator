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

"""Consume real mp4-index output without a Ray cluster or a second video index."""

import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import attrs
import av
import lance
import numpy as np
import pytest
from pydantic import ValidationError

from cosmos_curator.core.sensors.sensors import streaming_camera_sensor
from cosmos_curator.next.recipes.mp4_index.config import ResolvedMp4IndexConfig
from cosmos_curator.next.recipes.mp4_index.contracts import make_video_id
from cosmos_curator.next.recipes.mp4_index.processing import process_one_video
from cosmos_curator.next.recipes.multimodal_split import plan, processing
from cosmos_curator.next.recipes.multimodal_split.config import (
    MultimodalSplitInputConfig,
    ResolvedMultimodalSplitConfig,
)
from cosmos_curator.next.recipes.multimodal_split.identities import make_split_contract_digest
from cosmos_curator.next.recipes.multimodal_split.index_input import indexed_timeline, timeline_sha256
from cosmos_curator.next.recipes.multimodal_split.reports import InputDataError
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from tests.cosmos_curator.next.recipes.mp4_index._record_fixtures import expanded_row, write_index_rows

from .conftest import (
    DEVICE_ORIGIN_NS,
    selected_source_timestamps,
    sensor_plans,
    split_sensor,
)


@pytest.fixture
def indexed_camera(tmp_path: Path, make_session: Callable[..., Path]) -> tuple[Path, dict[str, Any], Path]:
    """Index a real camera using the producer, then expose its manifest row for fault injection."""
    session = make_session(tmp_path / "sessions", "session-000", frames=60, sensor_timestamps=False)
    media = session / "camera/front.mp4"
    config = ResolvedMp4IndexConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "mp4-index",
            "input": {"uris": [str(media)], "container_kind": "nonfragmented"},
            "output": {"path": str(tmp_path / "index")},
        }
    )
    result = process_one_video({"video_id": make_video_id(str(media)), "media_location": str(media)}, config=config)
    assert result["status"] == "success"
    return session, expanded_row(result), tmp_path / "index/manifest.lance"


def _write_manifest(row: dict[str, Any], manifest: Path, *, duplicate: bool = False) -> None:
    write_index_rows([row] * (2 if duplicate else 1), str(manifest), mode="create")


def _config(
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    session: Path,
    manifest: Path,
    *,
    timestamp_field: str | None = None,
    whole_session: bool = False,
) -> ResolvedMultimodalSplitConfig:
    config = make_config(session.parent, session.parent.parent / "clips", whole_session=whole_session)
    data = config.model_dump(mode="json")
    data["input"]["mp4_index_uri"] = str(manifest)
    if timestamp_field is not None:
        data["sensors"]["front"]["time_axis"]["field"] = timestamp_field
    return ResolvedMultimodalSplitConfig.model_validate(data)


def _plan(session: Path, config: ResolvedMultimodalSplitConfig) -> list[dict[str, Any]]:
    return sensor_plans({"source_session_id": session.name, "session_uri": str(session)}, config=config)


def _forbid_direct_index(*_args: object, **_kwargs: object) -> None:
    pytest.fail("indexed planning and decoding must not index the source container")


def test_manifest_config_validates_locations(tmp_path: Path) -> None:
    """Accept a manifest location using the same storage rules as other inputs."""
    config = MultimodalSplitInputConfig(input_path_prefix=str(tmp_path), mp4_index_uri=str(tmp_path / "manifest.lance"))
    assert config.mp4_index_uri == str(tmp_path / "manifest.lance")
    with pytest.raises(ValidationError):
        MultimodalSplitInputConfig(input_path_prefix=str(tmp_path), mp4_index_uri="https://example.com/index")


@pytest.mark.parametrize("manifest", [{}, {"mp4_index_uri": None}])
def test_input_index_is_required_even_with_legacy_timestamps(tmp_path: Path, manifest: dict[str, Any]) -> None:
    """A source sidecar cannot make an omitted or null manifest valid."""
    np.save(tmp_path / "front.mp4.timestamps.npy", np.array([1, 2], dtype=np.int64))
    with pytest.raises(ValidationError, match="mp4_index_uri"):
        MultimodalSplitInputConfig.model_validate({"input_path_prefix": str(tmp_path), **manifest})


@pytest.mark.parametrize("sidecar", ["absent", "valid", "malformed"])
def test_indexed_eof_drives_planning_and_playable_clips(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    sidecar: str,
) -> None:
    """Use indexed EOF through real decoding without external timestamp inputs."""
    session, row, manifest = indexed_camera
    # Deprecated input files must not affect indexed EOF reads.
    times = [DEVICE_ORIGIN_NS + round(i * 1e9 / 30) for i in range(60)]
    for frame, timestamp in zip(row["frames"], times, strict=True):
        frame["eof_ns"] = timestamp
    if sidecar == "valid":
        np.save(session / "camera/front.mp4.timestamps.npy", np.asarray(times, dtype=np.int64))
    elif sidecar == "malformed":
        (session / "camera/front.mp4.timestamps.npy").write_bytes(b"broken sidecar")
    _write_manifest(row, manifest)
    monkeypatch.setattr(np, "load", _forbid_direct_index)
    monkeypatch.setattr("cosmos_curator.core.sensors.sensors.streaming_camera_sensor.index_video", _forbid_direct_index)
    config = _config(make_config, session, manifest)
    plans = _plan(session, config)
    assert len(plans) == 1
    assert plans[0]["timeline_sha256"] == timeline_sha256(np.asarray(times, dtype=np.int64))
    assert plans[0]["spans"][0]["timestamp_source"] == "sensor"
    outcomes = split_sensor(plans[0], config=config)
    assert len(outcomes) == 2
    assert all(item["status"] == "success" for item in outcomes)
    for item in outcomes:
        with av.open(item["media_location"]) as container:
            assert len(list(container.decode(video=0))) == 30
    assert not list(Path(config.output.path).rglob("*.npy"))


@pytest.mark.parametrize("field", ["eof_ns", "moe_ns", "sof_ns", "pts_ns", "edited_pts_ns"])
def test_selected_camera_clock_drives_planning_decoding_and_provenance(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    field: str,
) -> None:
    """Every supported clock must survive the Arrow plan and drive actual frame delivery."""
    session, row, manifest = indexed_camera
    offsets = {"eof_ns": 0, "sof_ns": -1_000_000, "moe_ns": -2_000_000}
    ticks_per_frame = row["frames"][1]["dts_ticks"]
    row["metadata"]["elst_bytes"] = struct.pack(">I4sIIIihh", 28, b"elst", 0, 1, 2000, ticks_per_frame, 1, 0)
    for i, frame in enumerate(row["frames"]):
        frame["composition_offset_ticks"] = ticks_per_frame
        for column, offset in offsets.items():
            frame[column] = DEVICE_ORIGIN_NS + round(i * 1e9 / 30) + offset
    _write_manifest(row, manifest)
    config = _config(
        make_config,
        session,
        manifest,
        timestamp_field=field,
        whole_session=True,
    )

    plans = _plan(session, config)

    assert len(plans) == 1
    assert plans[0]["timestamp_field"] == field
    start_ns = DEVICE_ORIGIN_NS + offsets[field] if field in offsets else 0
    if field == "pts_ns":
        start_ns = (
            ticks_per_frame * 1_000_000_000 * row["metadata"]["time_base_num"] // row["metadata"]["time_base_den"]
        )
    assert plans[0]["spans"][0]["start_ns"] == start_ns
    outcomes = split_sensor(plans[0], config=config)
    assert len(outcomes) == 1
    assert all(outcome["status"] == "success" for outcome in outcomes)
    for outcome in outcomes:
        with av.open(outcome["media_location"]) as container:
            assert len(list(container.decode(video=0))) == 60
        selected = np.asarray(selected_source_timestamps(outcome))
        assert selected[0] == outcome["start_ns"]


def test_invalid_preferred_camera_clock_does_not_fall_back(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """A complete but non-monotonic preferred clock is a data error."""
    session, row, manifest = indexed_camera
    for i, frame in enumerate(row["frames"]):
        frame["eof_ns"] = DEVICE_ORIGIN_NS + round(i * 1e9 / 30)
        frame["moe_ns"] = DEVICE_ORIGIN_NS - i
    _write_manifest(row, manifest)
    config = _config(make_config, session, manifest, timestamp_field="moe_ns")

    assert _plan(session, config) == []


def test_indexed_windows_continue_after_a_partial_encode_failure(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Indexed clips share one decode pass and preserve the next window after an encoder failure."""
    session, row, manifest = indexed_camera
    times = [DEVICE_ORIGIN_NS + round(i * 1e9 / 30) for i in range(60)]
    for frame, timestamp in zip(row["frames"], times, strict=True):
        frame["eof_ns"] = timestamp
    _write_manifest(row, manifest)
    config = _config(make_config, session, manifest)
    planned = _plan(session, config)[0]
    real_encode = processing.encode_frames_to_path
    encode_calls = 0

    def fail_first_clip(frames: object, path: Path, **kwargs: object) -> int:
        nonlocal encode_calls
        encode_calls += 1
        if encode_calls == 1:
            for index, _frame in enumerate(frames):  # type: ignore[call-overload]
                if index == 5:
                    msg = "encoder failed"
                    raise InputDataError(msg)
            return 0
        return real_encode(frames, path, **kwargs)  # type: ignore[arg-type]

    decoder = Mock(wraps=CpuVideoDecoder)
    monkeypatch.setattr(processing, "CpuVideoDecoder", decoder)
    monkeypatch.setattr(streaming_camera_sensor, "index_video", _forbid_direct_index)
    monkeypatch.setattr(processing, "encode_frames_to_path", fail_first_clip)

    outcomes = split_sensor(planned, config=config)

    assert [outcome["status"] for outcome in outcomes] == ["failure", "success"]
    assert selected_source_timestamps(outcomes[1]) == times[30:]
    assert decoder.call_count == 2
    assert encode_calls == 2
    assert "Failed session" in capfd.readouterr().err


def test_index_without_eof_refuses_deprecated_sidecar(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """An obsolete external artifact cannot substitute for missing indexed EOF."""
    session, row, manifest = indexed_camera
    np.save(session / "camera/front.mp4.timestamps.npy", np.array([DEVICE_ORIGIN_NS], dtype=np.int64))
    _write_manifest(row, manifest)
    assert _plan(session, _config(make_config, session, manifest)) == []


@pytest.mark.parametrize(
    "fault", ["missing", "duplicate", "stale_size", "stale_schema", "partial_eof", "unordered_eof", "count"]
)
def test_invalid_index_is_a_sensor_failure(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    fault: str,
) -> None:
    """Reject incomplete, ambiguous, or stale indexed inputs before splitting."""
    session, row, manifest = indexed_camera
    if fault == "missing":
        row["media_location"] += ".other"
    elif fault == "stale_size":
        row["media_size_bytes"] += 1
    elif fault == "stale_schema":
        row["record_schema_version"] -= 1
    elif fault == "partial_eof":
        row["frames"][0]["eof_ns"] = DEVICE_ORIGIN_NS
    elif fault == "unordered_eof":
        for frame in row["frames"]:
            frame["eof_ns"] = DEVICE_ORIGIN_NS
    elif fault == "count":
        row["frames"].pop()
    _write_manifest(row, manifest, duplicate=fault == "duplicate")
    config = _config(make_config, session, manifest)
    if fault == "stale_schema":
        with pytest.raises(ValueError, match="record_schema_version"):
            _plan(session, config)
        return
    assert _plan(session, config) == []
    assert list((Path(config.output.path) / "errors").rglob("*.json"))


@pytest.mark.parametrize("whole_session", [False, True])
def test_duplicate_only_camera_timeline_is_a_sensor_failure(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    *,
    whole_session: bool,
) -> None:
    """Reject a camera with no timestamp progression before planning common coverage."""
    session, row, manifest = indexed_camera
    for frame in row["frames"]:
        frame["eof_ns"] = DEVICE_ORIGIN_NS
    _write_manifest(row, manifest)
    config = _config(make_config, session, manifest, whole_session=whole_session)

    uris, timelines, fields, failures = plan.open_cameras(
        session.name, str(session), ["camera/front.mp4"], config=config, storage_profile="default"
    )

    assert not uris
    assert not timelines
    assert not fields
    (failure,) = failures
    assert failure["sensor_key"] == "front"
    assert failure["stage"] == "open_sensor"
    assert failure["category"] == "InputDataError"
    assert "camera timeline has multiple frames with identical timestamps" in failure["message"]


@pytest.mark.parametrize("timestamps", [(100,), (100, 100, 200), (100, 200, 200)])
def test_camera_timeline_preserves_single_frames_and_partial_duplicates(
    tmp_path: Path, make_session: Callable[..., Path], timestamps: tuple[int, ...]
) -> None:
    """A single frame or repeated timestamps with positive coverage remain valid."""
    session = make_session(tmp_path / "sessions", "session-000", frames=len(timestamps), sensor_timestamps=False)
    with (session / "camera/front.mp4").open("rb") as source:
        indexed = index_video(source)
    frames = attrs.evolve(indexed.frame_index, eof_ns=np.asarray(timestamps, dtype=np.int64))

    timeline, field = indexed_timeline(frames, indexed.metadata, time_axis=TimeAxis("eof_ns", "camera_clock"))

    assert field == "eof_ns"
    np.testing.assert_array_equal(timeline, timestamps)


def test_index_input_changes_recovery_contract(
    indexed_camera: tuple[Path, dict[str, Any], Path], make_config: Callable[..., ResolvedMultimodalSplitConfig]
) -> None:
    """Changing timeline inputs must not reconcile old episodes as equivalent."""
    session, _, manifest = indexed_camera
    original = make_config(session.parent, session.parent.parent / "clips")
    indexed = _config(make_config, session, manifest)
    assert make_split_contract_digest(indexed) != make_split_contract_digest(original)


@pytest.mark.parametrize("clock", ["eof", "pts"])
def test_indexed_timeline_follows_presentation_order(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    clock: str,
) -> None:
    """Reordered samples must label frames in presentation order rather than inheriting DTS order."""
    session, row, manifest = indexed_camera
    # Decode samples 0, 1, 2 present as 1, 2, 0; later samples retain their order.
    presentation_rank = [2, 0, 1, *range(3, 60)]
    ticks_per_frame = row["frames"][1]["dts_ticks"] - row["frames"][0]["dts_ticks"]
    for sample, (frame, rank) in enumerate(zip(row["frames"], presentation_rank, strict=True)):
        frame["composition_offset_ticks"] = (rank - sample + 2) * ticks_per_frame
        if clock == "eof":
            frame["eof_ns"] = DEVICE_ORIGIN_NS + round(rank * 1e9 / 30)
    _write_manifest(row, manifest)
    config = _config(make_config, session, manifest, timestamp_field="pts_ns" if clock == "pts" else "eof_ns")
    plans = _plan(session, config)
    assert len(plans) == 1
    times = plan.open_cameras(
        session.name, str(session), ["camera/front.mp4"], config=config, storage_profile="default"
    )[1]["front"]
    assert plans[0]["timeline_sha256"] == timeline_sha256(times)
    assert np.all(np.diff(times) > 0)
    if clock == "eof":
        assert times[0] == DEVICE_ORIGIN_NS
    else:
        assert abs(times[0] - round(2e9 / 30)) <= 1
    assert abs(times[1] - times[0] - round(1e9 / 30)) <= 1


def test_local_uri_matches_the_producers_normalized_media_location(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """The same indexed file must be found through file:// and plain path spellings."""
    session, row, manifest = indexed_camera
    for i, frame in enumerate(row["frames"]):
        frame["eof_ns"] = DEVICE_ORIGIN_NS + round(i * 1e9 / 30)
    _write_manifest(row, manifest)
    config = _config(make_config, session, manifest)
    data = config.model_dump(mode="json")
    data["input"]["input_path_prefix"] = session.parent.as_uri()
    data["input"]["mp4_index_uri"] = manifest.as_uri()
    config = ResolvedMultimodalSplitConfig.model_validate(data)
    plans = sensor_plans({"source_session_id": session.name, "session_uri": session.as_uri()}, config=config)
    assert plans[0]["spans"][0]["start_ns"] == DEVICE_ORIGIN_NS


def test_missing_configured_manifest_fails_before_ray_or_media_writes(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid explicit input is a run error, detected before starting distributed work."""
    from cosmos_curator.next.recipes.multimodal_split import pipeline  # noqa: PLC0415

    config = _config(make_config, tmp_path / "sessions/session-000", tmp_path / "missing.lance")
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", _forbid_direct_index)
    with pytest.raises(FileNotFoundError, match="Configured mp4-index manifest"):
        pipeline.run_config(config)
    assert not (Path(config.output.path) / "sessions").exists()
    assert lance.dataset(pipeline.resolve_bindings(config).uri).count_rows() == 0


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_indexed_session_publishes_lance_episodes(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Exercise indexed planning through Ray Data, publication, and a canonical Lance read."""
    from cosmos_curator.next.recipes.multimodal_split.pipeline import run_config  # noqa: PLC0415

    session, row, manifest = indexed_camera
    for i, frame in enumerate(row["frames"]):
        frame["eof_ns"] = DEVICE_ORIGIN_NS + round(i * 1e9 / 30)
    _write_manifest(row, manifest)
    config = _config(make_config, session, manifest)
    summary = run_config(config)
    assert summary["episodes_newly_published"] == 2
    assert summary["failures"] == 0
    episodes = lance.dataset(str(Path(config.output.path) / "episodes.lance")).to_table()
    assert episodes.num_rows == 2
    assert set(episodes["timestamp_source"].to_pylist()) == {"sensor"}


@pytest.mark.parametrize("supported", [False, True])
def test_eof_input_requires_supported_playback_edits(
    indexed_camera: tuple[Path, dict[str, Any], Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    *,
    supported: bool,
) -> None:
    """Index construction rejects unsupported edits; supported shifts leave EOF unchanged."""
    session, row, manifest = indexed_camera
    row["metadata"]["elst_bytes"] = (
        struct.pack(">I4sIIIihh", 28, b"elst", 0, 1, 1000, 30, 1, 0) if supported else b"unsupported playback edit"
    )
    for i, frame in enumerate(row["frames"]):
        frame["eof_ns"] = DEVICE_ORIGIN_NS + round(i * 1e9 / 30)
    _write_manifest(row, manifest)
    config = _config(make_config, session, manifest)
    plans = _plan(session, config)
    if not supported:
        assert plans == []
        assert list((Path(config.output.path) / "errors").rglob("*.json"))
        return
    assert plans[0]["spans"][0]["start_ns"] == DEVICE_ORIGIN_NS
    assert plans[0]["spans"][0]["timestamp_source"] == "sensor"
