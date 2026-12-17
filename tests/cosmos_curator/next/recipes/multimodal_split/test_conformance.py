# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each publication pass obeys the standard append contract."""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

import lance
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from cosmos_curator.next.recipes.multimodal_split import pipeline, recovery, reports
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.discovery import discover_candidate_sessions
from cosmos_curator.next.recipes.multimodal_split.plan import plan_episodes_batch
from cosmos_curator.next.recipes.multimodal_split.processing import EpisodeSplitter
from tests.cosmos_curator.next.append.conformance import AppendConformance, RecipeUnderTest
from tests.cosmos_curator.next.recipes.multimodal_split.conftest import extend_source_index, input_manifest_uri


def pass_recipe(table: str) -> RecipeUnderTest:
    """Drive one production append pass through the shared qualification harness."""
    module = ModuleType(f"multimodal_split_{table}")
    module.run_append = pipeline.run_append

    def discover(config: ResolvedMultimodalSplitConfig) -> pa.Table:
        if table == "session_results":
            return pipeline.discover_sessions(config)
        return pipeline.discover_catalog(lance.dataset(recovery.table_uri(config, "session_results")), table=table)

    def run_config(config: ResolvedMultimodalSplitConfig) -> dict[str, Any]:
        if table == "session_results":
            process = partial(pipeline.process_sessions, config=config)
        else:
            parent = lance.dataset(recovery.table_uri(config, "session_results"))
            process = partial(pipeline.process_catalog, parent=parent, config=config)
        return module.run_append(
            pipeline.resolve_bindings(config, table=table),
            partial(discover, config),
            start_ray=partial(pipeline.start_ray, config=config),
            process=process,
        ).summary()

    module.run_config = run_config
    return RecipeUnderTest(
        pipeline=module,
        resolve_bindings=partial(pipeline.resolve_bindings, table=table),
        discover=discover,
        retune=lambda config: config.model_copy(
            update={"execution": config.execution.model_copy(update={"read_buffer_bytes": 12345})}
        ),
        recontract=lambda config: config.model_copy(
            update={"clip": config.clip.model_copy(update={"duration_s": 2.0})}
        ),
    )


@pytest.fixture(scope="module")
def _base_config(
    tmp_path_factory: pytest.TempPathFactory,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> ResolvedMultimodalSplitConfig:
    """Create three mixed sessions, one empty session and one planning error."""
    base = tmp_path_factory.mktemp("multimodal_split_conformance")
    root = base / "input"
    for index in range(3):
        session = make_session(root, f"s{index}", frames=60)
        make_ego_mcap(session)
        extend_source_index(str(input_manifest_uri(root)), frames=90)
    for index, planning_error in enumerate((False, True)):
        session = make_session(root, f"e{index}", frames=5)
        make_ego_mcap(session)
        if planning_error:
            (session / "camera/front.mp4").unlink()
    return make_config(root, base / "output", mcap_sensors={"ego": "ego/egotrajectory.mcap"})


@pytest.fixture(scope="module")
def _session_results(_base_config: ResolvedMultimodalSplitConfig) -> pa.Table:
    """Split all five sessions once for the three publication passes."""
    sessions = discover_candidate_sessions(_base_config.input)
    splitter = EpisodeSplitter(config=_base_config)
    parents = []
    with patch.object(reports.logger, "warning") as mock_warning:
        for index in range(sessions.num_rows):
            plans = plan_episodes_batch(sessions.slice(index, 1), config=_base_config)
            parents.append(recovery.assemble_session(pa.concat_tables(list(splitter(plans)))))
    assert any("Failed session" in str(call.args[0]) for call in mock_warning.call_args_list)
    combined = pa.concat_tables(parents).cast(recovery.SESSION_RESULT_SCHEMA)
    assert sorted(combined["status"].to_pylist()) == ["complete"] * 3 + ["empty", "planning_error"]
    return combined


@pytest.fixture(params=["session_results", "episodes", "errors"])
def table(request: pytest.FixtureRequest) -> str:
    """Qualify each native append pass independently."""
    return request.param


@pytest.fixture
def results(table: str, _session_results: pa.Table) -> pa.Table:
    """Only the three complete sessions have rows for both catalogs."""
    if table == "session_results":
        return _session_results
    return _session_results.filter(pc.equal(_session_results["status"], "complete"))


@pytest.fixture
def config(
    tmp_path: Path,
    table: str,
    _base_config: ResolvedMultimodalSplitConfig,
    results: pa.Table,
) -> ResolvedMultimodalSplitConfig:
    """Give each test a fresh Lance workspace with shared read-only media."""
    output = _base_config.output.model_copy(update={"path": str(tmp_path / "output")})
    resolved = _base_config.model_copy(update={"output": output})
    if table != "session_results":
        lance.write_dataset(results, recovery.table_uri(resolved, "session_results"))
    return resolved


@pytest.fixture
def recipe(table: str) -> RecipeUnderTest:
    """Drive the same callbacks used by the complete recipe."""
    return pass_recipe(table)


class TestMultimodalSplitConformance(AppendConformance):
    """Qualify session, episode, and error publication using real Lance."""
