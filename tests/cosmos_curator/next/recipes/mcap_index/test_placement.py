# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCAP artifact destinations, replay protection, and destination-specific transport."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.next.recipes.mcap_index import pipeline, processing
from cosmos_curator.next.recipes.mcap_index.config import ResolvedMcapIndexConfig
from cosmos_curator.next.recipes.mcap_index.discovery import discover_items
from cosmos_curator.next.recipes.mcap_index.processing import IndexMcapFiles
from cosmos_curator.next.recipes.mp4_index.placement import index_artifact_location


@pytest.mark.parametrize(
    ("mode", "root", "nested"),
    [
        ("separate_root", None, None),
        ("separate_root", "/other/indexes", "derived"),
        ("beside_source", None, None),
        ("beside_source", None, "index"),
    ],
)
def test_artifact_paths_follow_mp4_options(
    config: ResolvedMcapIndexConfig, mode: str, root: str | None, nested: str | None
) -> None:
    """The same placement settings produce the same session-relative path mapping for either file type."""
    raw = config.model_dump(mode="json")
    raw["output"]["index_placement"] = {"mode": mode, "root": root, "optional_path": nested}
    selected = ResolvedMcapIndexConfig.resolve_data(raw)
    uri = "s3://recordings/data/session/recorder/gps.mcap"
    assert index_artifact_location(
        uri, root=selected.output.index_root, optional_path=nested, session_id_path_depth=2
    ) == (
        (root or f"{config.output.path}/index")
        + "/session/"
        + (f"{nested}/" if nested else "")
        + "recorder/gps.mcap.index.arrow"
        if mode == "separate_root"
        else "s3://recordings/data/session/" + (f"{nested}/" if nested else "") + "recorder/gps.mcap.index.arrow"
    )


@pytest.mark.parametrize(
    "placement",
    [
        {"mode": "beside_source", "root": "/elsewhere"},
        {"mode": "unknown"},
        {"optional_path": "../escape"},
        {"optional_path": "/absolute"},
        {"optional_path": "a//b"},
    ],
)
def test_invalid_placement_is_refused(config: ResolvedMcapIndexConfig, placement: dict[str, object]) -> None:
    """Conflicting roots and path traversal cannot escape the selected session layout."""
    raw = config.model_dump(mode="json")
    raw["output"]["index_placement"] = placement
    with pytest.raises(ValidationError):
        ResolvedMcapIndexConfig.resolve_data(raw)


def test_sources_cannot_collide_at_a_separate_root(config: ResolvedMcapIndexConfig) -> None:
    """Two source roots with the same session-relative name must fail before workers write."""
    raw = config.model_dump(mode="json")
    raw["input"] = {"uris": ["s3://one/session/unit/gps.mcap", "s3://two/session/unit/gps.mcap"]}
    with pytest.raises(ValueError, match="same index artifact"):
        discover_items(ResolvedMcapIndexConfig.resolve_data(raw))


@pytest.mark.parametrize("mode", ["separate_root", "beside_source"])
def test_real_publication_and_replay_use_the_selected_layout(config: ResolvedMcapIndexConfig, mode: str) -> None:
    """Artifacts land at configured paths and are reused without rebuilding on replay."""
    raw = config.model_dump(mode="json")
    raw["output"]["index_placement"] = {"mode": mode, "optional_path": "index"}
    selected = ResolvedMcapIndexConfig.resolve_data(raw)
    items = discover_items(selected)
    actor = IndexMcapFiles(selected)
    results = actor(items)
    for row in results.to_pylist():
        if row["index_uri"] is None:
            continue
        source = Path(row["source_uri"])
        session = source.parents[1]
        base = session if mode == "beside_source" else Path(config.output.path) / "index" / session.name
        assert Path(row["index_uri"]) == base / "index" / source.parent.name / (source.name + ".index.arrow")
        assert Path(row["index_uri"]).is_file()
    with patch.object(processing, "build_mcap_index", side_effect=AssertionError("rebuilt completed artifact")):
        assert actor(items).equals(results)


def test_remote_artifacts_use_their_own_storage_client(config: ResolvedMcapIndexConfig) -> None:
    """A local catalog can publish indexes to a separately configured remote backend."""
    selected = ResolvedMcapIndexConfig.resolve_data(
        config.model_dump(mode="json"), overrides=["output.index_placement.root=s3://indexes/derived"]
    )
    client = Mock(spec=StorageClient)
    with (
        patch.object(processing, "get_storage_client", return_value=client) as factory,
        patch.object(processing, "read_media_if_present", return_value=None) as read,
        patch.object(processing, "write_if_absent", return_value=True) as write,
    ):
        results = IndexMcapFiles(selected)(discover_items(selected))
    assert results["error_stage"].null_count == 2
    assert factory.call_count == 1
    assert all(
        call.args[0].startswith("s3://indexes/derived/") and call.kwargs["client"] is client
        for call in read.call_args_list
    )
    assert all(
        call.args[0].startswith("s3://indexes/derived/") and call.kwargs["client"] is client
        for call in write.call_args_list
    )


def test_actor_controls_reach_ray(config: ResolvedMcapIndexConfig) -> None:
    """Resource and pool options affect the processing graph without starting Ray in a unit test."""
    selected = ResolvedMcapIndexConfig.resolve_data(
        config.model_dump(mode="json"),
        overrides=[
            "execution.min_actors=2",
            "execution.max_actors=4",
            "execution.actor_memory_gb=null",
            "execution.num_cpus=2.0",
        ],
    )
    scope = Mock()
    with patch.object(pipeline.ray.data, "ActorPoolStrategy") as pool:
        pipeline.index_files(scope, selected)
    pool.assert_called_once_with(min_size=2, max_size=4, max_tasks_in_flight_per_actor=1)
    options = scope.read.return_value.map_batches.call_args.kwargs
    assert options["num_cpus"] == 2.0
    assert options["memory"] is None
    assert "max_restarts" not in options
    assert "max_task_retries" not in options
    scope.write.assert_called_once_with(scope.read.return_value.map_batches.return_value)


def test_source_clients_are_reused_per_backend(config: ResolvedMcapIndexConfig) -> None:
    """A second bucket cannot inherit the first bucket's source client."""
    first, second = Mock(spec=StorageClient), Mock(spec=StorageClient)
    for client in (first, second):
        client.stat.return_value.size_bytes = 42
        client.stat.return_value.etag = "revision"
    with patch.object(processing, "get_storage_client", side_effect=[first, second]) as factory:
        actor = IndexMcapFiles(config)
        assert actor._source_stat("s3://one/session/unit/gps.mcap") == (42, "revision")
        assert actor._source_stat("s3://two/session/unit/gps.mcap") == (42, "revision")
        actor._source_stat("s3://one/session/unit/imu.mcap")
    assert factory.call_count == 2
    assert first.stat.call_count == 2
    assert second.stat.call_count == 1


def test_runtime_covers_the_artifact_backend_and_timeout(config: ResolvedMcapIndexConfig) -> None:
    """Separate output storage gets credentials and the configured stall timeout reaches Ray Data."""
    selected = ResolvedMcapIndexConfig.resolve_data(
        config.model_dump(mode="json"),
        overrides=[
            "output.index_placement.root=s3://indexes/derived",
            "execution.no_progress_timeout_s=123.0",
        ],
    )
    bindings = Mock()
    with (
        patch.object(pipeline, "ensure_ray_initialized") as initialize,
        patch.object(pipeline, "configure_ray_data_progress"),
        patch.object(pipeline, "configure_ray_data_eager_actor_autoscaling"),
        patch.object(pipeline, "configure_ray_data_stability") as stability,
    ):
        pipeline.start_ray(bindings, selected)
    bindings.storage_env_vars.assert_called_once_with(*selected.input.uris, "s3://indexes/derived")
    initialize.assert_called_once_with(runtime_env_vars=bindings.storage_env_vars.return_value)
    stability.assert_called_once_with(disable_high_memory_detector=False, no_progress_timeout_s=123.0)
