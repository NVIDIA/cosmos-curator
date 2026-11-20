# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native checkpoint and publication recovery with real media and fresh drivers."""

import shutil
from collections.abc import Callable
from functools import partial
from pathlib import Path

import lance
import pyarrow as pa
import pytest
import ray

from cosmos_curator.next.append import execution
from cosmos_curator.next.append.attempts import reconcile_and_select_attempt
from cosmos_curator.next.recipes.multimodal_split import pipeline, recovery
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from tests.cosmos_curator.next.append.fresh_cluster import assert_fresh_cluster_resume, checkpoint_first_item
from tests.cosmos_curator.next.append.helpers import publish_attempt
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver, start_local_cluster
from tests.cosmos_curator.next.recipes.multimodal_split.conftest import extend_source_index, input_manifest_uri
from tests.cosmos_curator.next.recipes.multimodal_split.test_conformance import pass_recipe

_MODULE = "tests.cosmos_curator.next.recipes.multimodal_split.test_recovery_integration"


def exercise_native_resume(config_json: str, table: str, phase: str) -> None:
    """Qualify one phase of each actual processing graph, including an entirely filtered restart."""
    config = ResolvedMultimodalSplitConfig.model_validate_json(config_json)
    log = Path(config.output.path) / f"{table}-work.txt"
    original = pipeline.plan_episodes_batch if table == "session_results" else pipeline.read_session_results

    def record_work(items, **kwargs):  # noqa: ANN001, ANN003, ANN202 -- Ray worker probe
        with log.open("a") as stream:
            stream.writelines(f"{item}\n" for item in items["source_id"].to_pylist())
        return original(items, **kwargs)

    recipe = pass_recipe(table)
    if table == "session_results":
        pipeline.plan_episodes_batch = record_work
        process = pipeline.process_sessions
    else:
        pipeline.read_session_results = record_work
        parent = lance.dataset(recovery.table_uri(config, "session_results"))
        process = partial(pipeline.process_catalog, parent=parent)
    if phase == "checkpoint":
        checkpoint_first_item(recipe, config, process=process, num_cpus=4)
        return
    final_run = recipe.pipeline.run_config

    def without_sources(tuned: ResolvedMultimodalSplitConfig):  # noqa: ANN202 -- harness callback
        # The filtered restart must not read sources; the clean-run comparison that follows does.
        sources = [Path(config.input.input_path_prefix), Path(config.input.mp4_index_uri)]
        if config.input.mcap_index_uri is not None:
            sources.append(Path(config.input.mcap_index_uri))
        hidden = [source.with_name(f"{source.name}.hidden") for source in sources]
        for source, target in zip(sources, hidden, strict=True):
            source.rename(target)
        try:
            return final_run(tuned)
        finally:
            for source, target in zip(sources, hidden, strict=True):
                target.rename(source)

    recipe.pipeline.run_config = without_sources
    assert_fresh_cluster_resume(
        recipe,
        config,
        process=process,
        num_cpus=4,
        work_logs=lambda: {"process": log.read_text().splitlines()},
    )


def exercise_publication(config_json: str, boundary: str) -> None:
    """Crash after a table commit, retaining its workspace, then recover in a new driver."""
    config = ResolvedMultimodalSplitConfig.model_validate_json(config_json)
    original = execution.publish_append

    def publish(attempt):  # noqa: ANN001, ANN202 -- publisher fault injection
        if attempt.selection.num_rows and attempt.bindings.uri.endswith(f"/{boundary}.lance"):
            assert attempt.workspace is not None
            # Keep only the manifest and marker after canonical commit, as interrupted cleanup can.
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(type(attempt.workspace), "cleanup", lambda *_args, **_kwargs: False)
                original(attempt)
            shutil.rmtree(Path(attempt.workspace.results))
            message = f"after {boundary} commit"
            raise ConnectionError(message)
        return original(attempt)

    execution.publish_append = publish
    if boundary == "resume":

        def forbidden(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202 -- replay guard
            message = "Completed session must not plan or split again"
            raise AssertionError(message)

        pipeline.plan_episodes_batch = forbidden
        pipeline.EpisodeSplitter = forbidden
    try:
        start_local_cluster(4)
        if boundary in {"session_results", "episodes", "errors"}:
            with pytest.raises(ConnectionError, match=f"after {boundary} commit"):
                pipeline.run_config(config)
        else:
            pipeline.run_config(config)
    finally:
        ray.shutdown()


def _seed_parent(config: ResolvedMultimodalSplitConfig) -> None:
    items = pipeline.discover_sessions(config)
    splitter = pipeline.EpisodeSplitter(config=config)
    results = []
    for index in range(items.num_rows):
        plans = pipeline.plan_episodes_batch(items.slice(index, 1), config=config)
        results.append(recovery.assemble_session(pa.concat_tables(list(splitter(plans)))))
    attempt = reconcile_and_select_attempt(pipeline.resolve_bindings(config), lambda: items)
    publish_attempt(attempt, pa.concat_tables(results))


@pytest.mark.integration
@pytest.mark.parametrize("table", ["session_results", "episodes", "errors"])
def test_native_append_graph_recovers_on_a_fresh_cluster(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    table: str,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Checkpoint filtering skips completed sessions before either media or metadata work."""
    root = tmp_path / "input"
    for name in ("a", "b"):
        session = make_session(root, name, frames=60)
        make_ego_mcap(session)
        extend_source_index(str(input_manifest_uri(root)), frames=90)
    config = make_config(root, tmp_path / "output", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    if table != "session_results":
        _seed_parent(config)
        assert "Failed session" in capfd.readouterr().err
    for phase in ("checkpoint", "resume"):
        run_in_fresh_driver(f"{_MODULE}:exercise_native_resume", config.model_dump_json(), table, phase)
    dataset = lance.dataset(pipeline.resolve_bindings(config, table=table).uri)
    assert dataset.count_rows() == {"session_results": 2, "episodes": 4, "errors": 2}[table]


@pytest.mark.integration
@pytest.mark.parametrize("boundary", ["session_results", "episodes", "errors"])
def test_fresh_driver_recovers_after_commit_and_partial_cleanup(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    boundary: str,
) -> None:
    """Canonical parents and catalogs survive lost completion/cleanup without replaying media."""
    root = tmp_path / "input"
    make_session(root, "s", frames=60)
    extend_source_index(str(input_manifest_uri(root)), frames=90)
    config = make_config(root, tmp_path / "output")
    run_in_fresh_driver(f"{_MODULE}:exercise_publication", config.model_dump_json(), "clean")
    reference = {
        name: lance.dataset(recovery.table_uri(config, name)).to_table()
        for name in ("session_results", "episodes", "errors")
    }
    Path(config.output.path).rename(tmp_path / "reference")
    run_in_fresh_driver(f"{_MODULE}:exercise_publication", config.model_dump_json(), boundary)
    assert lance.dataset(recovery.table_uri(config, "session_results")).count_rows() == 1
    run_in_fresh_driver(f"{_MODULE}:exercise_publication", config.model_dump_json(), "resume")
    run_in_fresh_driver(f"{_MODULE}:exercise_publication", config.model_dump_json(), "resume")
    for name, expected in reference.items():
        actual = lance.dataset(recovery.table_uri(config, name)).to_table()
        assert actual.schema == expected.schema
        key = {"session_results": "source_id", "episodes": "episode_id", "errors": "error_id"}[name]
        assert sorted(actual.to_pylist(), key=lambda row: row[key]) == sorted(
            expected.to_pylist(), key=lambda row: row[key]
        )
