# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Episode failures preserve completed media and keep infrastructure errors retryable."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pyarrow as pa
import pytest
import tenacity
from botocore.exceptions import ClientError, EndpointConnectionError

from cosmos_curator.next.recipes.multimodal_split import output_index, pipeline, processing, split, storage
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.plan import PLANNING_RESULT_SCHEMA, group_episode_plans, span_planner
from tests.cosmos_curator.next.recipes.mp4_index._record_fixtures import read_index_rows, write_index_rows

from .conftest import LocalPipeline, input_manifest_uri


def test_empty_camera_interval_fails_only_its_episode(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A camera gap cannot borrow neighboring frames or abort valid sibling episodes."""
    root = tmp_path / "input"
    session = make_session(root, "session", frames=90)
    rows = read_index_rows(str(input_manifest_uri(root)))
    frames = rows[0]["frames"]
    start = frames[0]["eof_ns"]
    for frame in frames[30:60]:
        frame["eof_ns"] = start + 2_000_000_000
    write_index_rows(rows, str(input_manifest_uri(root)))
    config = make_config(root, tmp_path / "output")
    plans = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA))
    )
    assert result["assembly_status"].to_pylist() == ["complete", "dropped", "complete"]
    assert "Camera has no frames in the episode interval" in result["failures_json"][1].as_py()
    assert "Failed session" in capfd.readouterr().err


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
    with pytest.raises(EndpointConnectionError):
        LocalPipeline(config=config)(group_episode_plans(pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA)))
    assert attempts == 3
    assert not list(Path(config.output.path).glob("errors/**/*.json"))
    monkeypatch.setattr(split, "write_clip_manifest", original)
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA))
    )
    assert result["assembly_status"].to_pylist() == ["complete", "complete"]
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
    with pytest.raises(ClientError, match="AccessDenied"):
        LocalPipeline(config=config)(
            group_episode_plans(pa.Table.from_pylist(plans[:1], schema=PLANNING_RESULT_SCHEMA))
        )
    assert write.call_count == 1
    assert not list(Path(config.output.path).glob("errors/**/*.json"))

    assert "Failed session" not in capfd.readouterr().err


def test_lost_index_upload_response_reuses_encoded_media(
    episode_plans: tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Retry a lost index-upload response without re-encoding."""
    config, plans = episode_plans
    original = output_index.write_if_absent
    lost = False
    encoder = Mock(wraps=processing.encode_frames_to_path)

    def lose_response(location: str, *args: Any, **kwargs: Any) -> bool:  # noqa: ANN401 -- publication boundary
        nonlocal lost
        created = original(location, *args, **kwargs)
        if location.endswith(".arrow") and not lost:
            lost = True
            raise EndpointConnectionError(endpoint_url="https://lost-response.example")
        return created

    monkeypatch.setattr(output_index, "write_if_absent", lose_response)
    monkeypatch.setattr(processing, "encode_frames_to_path", encoder)
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans[:1], schema=PLANNING_RESULT_SCHEMA))
    )
    assert result["assembly_status"].to_pylist() == ["complete"]
    encoder.assert_called_once()
    assert lost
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
    with pytest.raises(EndpointConnectionError):
        LocalPipeline(config=config)(group_episode_plans(pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA)))
    assert calls == 3
    assert next(Path(config.output.path).rglob("front.mp4")).stat().st_size > 0
    monkeypatch.setattr(processing, "open_range_reader", original)
    result = LocalPipeline(config=config)(
        group_episode_plans(pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA))
    )
    assert result["assembly_status"].to_pylist() == ["complete"]
    assert "Storage operation failed" in capfd.readouterr().err


def test_storage_wait_does_not_swallow_cancellation() -> None:
    """An unbounded publication wait still propagates cancellation immediately."""
    operation = Mock(side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        storage.retry_storage(operation, attempts=None)
    operation.assert_called_once()


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_manifest_outage_prevents_completion_and_the_next_run_recovers(
    episode_plans: tuple[ResolvedMultimodalSplitConfig, list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Infrastructure failure remains retryable; a later run publishes both episodes without terminal errors."""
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
    with pytest.raises(pipeline.ray.exceptions.RayTaskError, match="controlled storage outage"):
        pipeline.run_config(config)
    assert not list(Path(config.output.path).glob("errors/**/*.json"))
    monkeypatch.setattr(pipeline, "EpisodeSplitter", processing.EpisodeSplitter)
    summary = pipeline.run_config(config)
    assert summary["episodes_newly_published"] == 2
    assert summary["episodes_dropped"] == 0
    assert summary["failures"] == 0
    assert "Multimodal split finished" in capfd.readouterr().err
