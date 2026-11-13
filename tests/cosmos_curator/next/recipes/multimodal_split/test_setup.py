# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Actor setup reuse preserves bounded memory, validation, and storage retries."""

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pytest
import tenacity
from botocore.exceptions import EndpointConnectionError

from cosmos_curator.core.utils.storage.s3_client import S3Client
from cosmos_curator.next.recipes.mp4_index import index_lookup
from cosmos_curator.next.recipes.multimodal_split import setup, storage
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.plan import PLANNING_RESULT_SCHEMA, group_episode_plans, span_planner

from .conftest import LocalPipeline


@pytest.fixture
def planned_session(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> tuple[ResolvedMultimodalSplitConfig, pa.Table]:
    """Two episodes from one camera."""
    session = make_session(tmp_path / "input", "session", frames=60)
    config = make_config(session.parent, tmp_path / "output")
    plans = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)
    return config, pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA)


def test_actor_reuses_manifest_camera_inputs_and_contract_across_calls(
    planned_session: tuple[ResolvedMultimodalSplitConfig, pa.Table], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated episodes reuse setup while producing independent complete results."""
    config, plans = planned_session
    open_index = Mock(wraps=setup.Mp4IndexLookup.open_required)
    read_moov = Mock(wraps=index_lookup.read_bytes)
    digest = Mock(wraps=setup.make_split_contract_digest)
    monkeypatch.setattr(setup.Mp4IndexLookup, "open_required", open_index)
    monkeypatch.setattr(index_lookup, "read_bytes", read_moov)
    monkeypatch.setattr(setup, "make_split_contract_digest", digest)

    actor = LocalPipeline(config=config)
    open_index.assert_not_called()
    for i in range(2):
        assert actor(group_episode_plans(plans.slice(i, 1)))["assembly_status"].to_pylist() == ["complete"]

    open_index.assert_called_once_with(config.input.mp4_index_uri, storage_profile="default")
    read_moov.assert_called_once()
    digest.assert_called_once()
    digest.assert_called_with(config)
    assert actor.setup.camera.cache_info().hits == 1
    assert actor.setup.camera.cache_info().currsize == 1


def test_actor_clients_share_connections_without_sharing_write_permissions(
    planned_session: tuple[ResolvedMultimodalSplitConfig, pa.Table], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse is local to the actor, profile, backend, and write permission."""
    config, _ = planned_session
    factory = Mock(side_effect=lambda uri, **_k: None if uri.startswith("file://") else Mock(spec=S3Client))
    monkeypatch.setattr(setup, "get_storage_client", factory)
    resources = setup.EpisodeSetup(config, storage_profile="selected")
    read = resources.client("s3://source/a.mp4")
    assert resources.client("s3://source/b.mp4") is read
    other_backend = resources.client("s3://output/a.moov")
    assert other_backend is not read
    write = resources.client("s3://output/clip.json", overwrite=True)
    assert resources.client("s3://output/another.json", overwrite=True) is write
    assert write is not other_backend
    assert resources.client("file:///recordings/local.mp4") is None
    assert resources.client("/recordings/local.mp4") is None
    another_actor = setup.EpisodeSetup(config, storage_profile="selected")
    assert another_actor.client("s3://source/a.mp4") is not read
    assert factory.call_count == 5
    assert [call.kwargs for call in factory.call_args_list] == [
        {"profile_name": "selected", "can_overwrite": False},
        {"profile_name": "selected", "can_overwrite": False},
        {"profile_name": "selected", "can_overwrite": True},
        {"profile_name": "selected", "can_overwrite": False},
        {"profile_name": "selected", "can_overwrite": False},
    ]


def test_failed_lazy_setup_is_retried_without_poisoning_the_actor(
    planned_session: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Failed setup leaves no cached failure and uses the sensor retry policy."""
    config, plans = planned_session
    index = setup.Mp4IndexLookup.open_required(config.input.mp4_index_uri)
    factory = Mock(side_effect=[EndpointConnectionError(endpoint_url="https://unavailable.example"), index])
    monkeypatch.setattr(setup.Mp4IndexLookup, "open_required", factory)
    monkeypatch.setattr(storage, "_STORAGE_RETRY_WAIT", tenacity.wait_none())

    actor = LocalPipeline(config=config)
    assert actor(group_episode_plans(plans))["assembly_status"].to_pylist() == ["complete", "complete"]
    assert factory.call_count == 2
    assert actor.setup.camera.cache_info().currsize == 1
    assert "Storage operation failed" in capfd.readouterr().err


def test_failed_client_construction_is_not_cached(
    planned_session: tuple[ResolvedMultimodalSplitConfig, pa.Table], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed client build does not replace future attempts with a cached failure."""
    config, _ = planned_session
    client = Mock(spec=S3Client)
    factory = Mock(side_effect=[EndpointConnectionError(endpoint_url="https://unavailable.example"), client])
    monkeypatch.setattr(setup, "get_storage_client", factory)
    resources = setup.EpisodeSetup(config, storage_profile="selected")
    with pytest.raises(EndpointConnectionError):
        resources.client("s3://source/camera.mp4")
    assert resources.client("s3://source/camera.mp4") is client
    assert resources.client("s3://source/camera.mp4") is client
    assert factory.call_count == 2


@pytest.mark.parametrize("changed", ["size", "timeline", "manifest"])
def test_cached_camera_still_rejects_changed_source_or_plan(
    planned_session: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    capfd: pytest.CaptureFixture[str],
    changed: str,
) -> None:
    """Cache hits preserve source-size and planned-timeline validation."""
    config, plans = planned_session
    actor = LocalPipeline(config=config)
    assert actor(group_episode_plans(plans.slice(0, 1)))["assembly_status"].to_pylist() == ["complete"]
    plan = plans.slice(1, 1).to_pylist()[0]
    camera = plan["sources"][0]
    if changed == "size":
        with Path(camera["sensor_uri"]).open("ab") as file:
            file.write(b"replacement bytes")
        expected = "size is stale"
    elif changed == "timeline":
        camera["timeline_sha256"] = "0" * 64
        expected = "timestamps changed"
    else:
        camera["mp4_index_uri"] += ".different"
        expected = "different mp4-index manifest"
    result = actor(group_episode_plans(pa.Table.from_pylist([plan], schema=PLANNING_RESULT_SCHEMA))).to_pylist()[0]
    assert result["assembly_status"] == "dropped"
    assert expected in json.loads(result["failures_json"])[0]["message"]
    assert actor.setup.camera.cache_info().currsize == 1
    if changed == "size":
        assert "index is stale" in capfd.readouterr().err


def test_camera_cache_evicts_inputs_beyond_one_rig(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Changing sessions cannot grow camera metadata without a bound."""
    root = tmp_path / "input"
    sessions = [make_session(root, name, frames=60) for name in ("first", "second")]
    config = make_config(root, tmp_path / "output")
    plans = [span_planner({"source_session_id": s.name, "session_uri": str(s)}, config=config) for s in sessions]
    actor = LocalPipeline(config=config)
    for plan in (plans[0][0], plans[1][0], plans[0][1]):
        assert actor(group_episode_plans(pa.Table.from_pylist([plan], schema=PLANNING_RESULT_SCHEMA)))[
            "assembly_status"
        ].to_pylist() == ["complete"]
        assert actor.setup.camera.cache_info().currsize == 1
    assert actor.setup.camera.cache_info().misses == 3
