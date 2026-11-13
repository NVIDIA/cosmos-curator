# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Episode failures remain results, including when diagnostic storage is unavailable."""

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pyarrow as pa
import pytest
import tenacity
from botocore.exceptions import ClientError, EndpointConnectionError

from cosmos_curator.next.recipes.multimodal_split import output_index, pipeline, processing, publication, split, storage
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.plan import PLANNING_RESULT_SCHEMA, group_episode_plans, span_planner

from .conftest import LocalPipeline


@pytest.fixture
def episode_plans(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]]]:
    """Plan two short episodes and disable retry sleeps."""
    root = tmp_path / "input"
    session = make_session(root, "session", frames=60)
    config = make_config(root, tmp_path / "output")
    monkeypatch.setattr(storage, "_STORAGE_RETRY_WAIT", tenacity.wait_none())
    return config, span_planner({"source_session_id": "session", "session_uri": str(session)}, config=config)


def test_manifest_outage_exhausts_only_that_episode_and_preserves_a_retryable_result(
    episode_plans: tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """An exhausted manifest write leaves one failed result and allows its sibling to complete."""
    config, plans = episode_plans
    original = split.write_clip_manifest
    attempts = 0

    def unavailable_first_episode(*args: object, **kwargs: object) -> None:
        nonlocal attempts
        if args[1] == plans[0]["episode"]["clip_id"]:
            attempts += 1
            raise EndpointConnectionError(endpoint_url="https://unavailable.example")
        original(*args, **kwargs)

    monkeypatch.setattr(split, "write_clip_manifest", unavailable_first_episode)
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA))
    )
    failed, complete = result.to_pylist()

    assert attempts == 3
    assert failed["assembly_status"] == "dropped"
    assert failed["episode_id"] == plans[0]["episode_id"]
    assert failed["source_session_id"] == "session"
    assert json.loads(failed["failures_json"])[0]["category"] == "EndpointConnectionError"
    assert complete["assembly_status"] == "complete"
    assert not list(Path(config.output.path).glob("errors/**/*.json"))

    publication.write_episode_reports(result, output_path=config.output.path, storage_profile="default")
    report = json.loads(next(Path(config.output.path).glob("errors/**/*.json")).read_text())
    assert report["episode_id"] == plans[0]["episode_id"]
    assert report["failures"][0]["stage"] == "upload_sensor"
    assert "Storage operation failed" in capfd.readouterr().err


def test_transient_camera_read_is_retried_instead_of_becoming_a_data_failure(
    episode_plans: tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A transport failure during sensor setup retries the episode without writing a failure report."""
    config, plans = episode_plans
    original = processing.open_range_reader
    calls = 0

    def interrupted_once(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise EndpointConnectionError(endpoint_url="https://unavailable.example")
        return original(*args, **kwargs)

    monkeypatch.setattr(processing, "open_range_reader", interrupted_once)
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans[:1], schema=PLANNING_RESULT_SCHEMA))
    )
    assert calls == 2
    assert result["assembly_status"].to_pylist() == ["complete"]
    assert result["failures_json"].to_pylist() == [None]
    assert "Storage operation failed" in capfd.readouterr().err


def test_permanent_upload_errors_are_not_retried(
    episode_plans: tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A permanent storage error does not consume a transient retry budget."""
    config, plans = episode_plans
    denied = ClientError({"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")
    write = Mock(side_effect=denied)
    monkeypatch.setattr(split, "write_clip_manifest", write)
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans[:1], schema=PLANNING_RESULT_SCHEMA))
    )
    assert result["assembly_status"].to_pylist() == ["dropped"]
    assert "AccessDenied" in result["failures_json"][0].as_py()
    assert write.call_count == 1
    assert "Failed session" in capfd.readouterr().err


def test_lost_camera_commit_response_reuses_the_receipt_without_reencoding(
    episode_plans: tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """An ambiguous successful write is resolved using the committed camera receipt."""
    config, plans = episode_plans
    original = output_index.lance.LanceDataset.commit
    encoder = Mock(wraps=processing.encode_frames_to_path)

    def lose_response(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401 -- inject a lost commit response
        original(*args, **kwargs)
        message = "commit response lost"
        raise OSError(message)

    monkeypatch.setattr(output_index.lance.LanceDataset, "commit", lose_response)
    monkeypatch.setattr(processing, "encode_frames_to_path", encoder)
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans[:1], schema=PLANNING_RESULT_SCHEMA))
    )
    assert result["assembly_status"].to_pylist() == ["complete"]
    encoder.assert_called_once()
    assert "Failed session" not in capfd.readouterr().err


def test_report_publication_waits_for_storage_without_repeating_episode_processing(
    episode_plans: tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Error-report outages retry publication while retaining the materialized failed result."""
    config, plans = episode_plans
    monkeypatch.setattr(split, "write_clip_manifest", Mock(side_effect=ConnectionRefusedError("offline")))
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans[:1], schema=PLANNING_RESULT_SCHEMA))
    )
    original = publication.write_sensor_errors
    calls = 0

    def unavailable_twice(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401 -- transparent report spy
        nonlocal calls
        calls += 1
        if calls < 3:
            message = "offline"
            raise ConnectionRefusedError(message)
        original(*args, **kwargs)

    monkeypatch.setattr(publication, "write_sensor_errors", unavailable_twice)
    assert (
        publication.write_episode_reports(result, output_path=config.output.path, storage_profile="default") == result
    )
    assert calls == 3
    assert len(list(Path(config.output.path).glob("errors/**/*.json"))) == 1
    assert "Storage operation failed" in capfd.readouterr().err


def test_failed_camera_retains_the_other_cameras_artifact_and_accounting(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """An exhausted sensor retry preserves successful siblings without publishing a partial episode."""
    root = tmp_path / "input"
    session = make_session(root, "session", frames=30)
    make_session(root, "session", frames=30, uri_pattern="camera/left.mp4")
    config = make_config(root, tmp_path / "output", cameras={"front": "camera/front.mp4", "left": "camera/left.mp4"})
    plans = span_planner({"source_session_id": "session", "session_uri": str(session)}, config=config)
    original = processing.open_range_reader
    calls = 0

    def unavailable_left(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401 -- inject a sensor-specific outage
        nonlocal calls
        if str(args[0]).endswith("left.mp4"):
            calls += 1
            raise EndpointConnectionError(endpoint_url="https://unavailable.example")
        return original(*args, **kwargs)

    monkeypatch.setattr(processing, "open_range_reader", unavailable_left)
    monkeypatch.setattr(storage, "_STORAGE_RETRY_WAIT", tenacity.wait_none())
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA))
    )
    row = result.to_pylist()[0]
    assert calls == 3
    assert row["assembly_status"] == "dropped"
    assert row["camera_media"] is None
    assert row["camera_clips_written"] == 1
    assert row["camera_clip_bytes"] == next(Path(config.output.path).rglob("front.mp4")).stat().st_size
    assert json.loads(row["failures_json"])[0]["sensor_key"] == "left"
    assert "Storage operation failed" in capfd.readouterr().err


def test_storage_wait_does_not_swallow_cancellation() -> None:
    """An unbounded publication wait still propagates cancellation immediately."""
    operation = Mock(side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        storage.retry_storage(operation, attempts=None)
    operation.assert_called_once()


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_manifest_outage_preserves_the_failure_and_publishes_the_other_episode(
    episode_plans: tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Real Ray execution publishes the healthy episode after the other exhausts its storage retries."""
    config, plans = episode_plans
    failed_clip = plans[0]["episode"]["clip_id"]

    class UnavailableSplitter(pipeline.EpisodeSplitter):
        def __call__(self, batch: pa.Table) -> Iterator[pa.Table]:
            original = split.write_clip_manifest
            original_wait = storage._STORAGE_RETRY_WAIT

            def unavailable(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401 -- inject an actor-local outage
                if args[1] == failed_clip:
                    message = "controlled storage outage"
                    raise ConnectionRefusedError(message)
                original(*args, **kwargs)

            split.write_clip_manifest = unavailable
            storage._STORAGE_RETRY_WAIT = tenacity.wait_none()
            try:
                yield from super().__call__(batch)
            finally:
                split.write_clip_manifest = original
                storage._STORAGE_RETRY_WAIT = original_wait

    monkeypatch.setattr(pipeline, "EpisodeSplitter", UnavailableSplitter)
    summary = pipeline.run_config(config)
    assert summary["episodes_planned"] == 2
    assert summary["episodes_newly_published"] == 1
    assert summary["episodes_dropped"] == 1
    assert summary["failures_by_category"] == {"ConnectionRefusedError": 1}
    report = json.loads(next(Path(config.output.path).glob("errors/**/*.json")).read_text())
    assert report["episode_id"] == plans[0]["episode_id"]
    assert "controlled storage outage" in capfd.readouterr().err
