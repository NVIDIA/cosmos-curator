# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each publication pass obeys the standard append contract."""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_split import pipeline, recovery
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


@pytest.fixture(params=["session_results", "episodes", "errors"])
def table(request: pytest.FixtureRequest) -> str:
    """Qualify each native append pass independently."""
    return request.param


@pytest.fixture
def config(
    tmp_path: Path,
    table: str,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
) -> ResolvedMultimodalSplitConfig:
    """Supply real mixed outcomes, including empty and planning-error sessions."""
    root = tmp_path / "input"
    for index in range(3):
        session = make_session(root, f"s{index}", frames=60)
        make_ego_mcap(session)
        extend_source_index(str(input_manifest_uri(root)), frames=90)
    if table == "session_results":
        for index, planning_error in enumerate((False, True)):
            session = make_session(root, f"e{index}", frames=5)
            make_ego_mcap(session)
            if planning_error:
                (session / "camera/front.mp4").unlink()
    config = make_config(root, tmp_path / "output", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    sessions = discover_candidate_sessions(config.input)
    splitter = EpisodeSplitter(config=config)
    parents = []
    for index in range(sessions.num_rows):
        plans = plan_episodes_batch(sessions.slice(index, 1), config=config)
        parents.append(recovery.assemble_session(pa.concat_tables(list(splitter(plans)))))
    combined = pa.concat_tables(parents)
    fixture_uri = recovery.table_uri(config, "fixture_results" if table == "session_results" else "session_results")
    lance.write_dataset(combined, fixture_uri)
    assert "Failed session" in capfd.readouterr().err
    return config


@pytest.fixture
def results(config: ResolvedMultimodalSplitConfig, table: str) -> pa.Table:
    """Reuse canonical fixture parents as checkpoint results."""
    fixture_uri = recovery.table_uri(config, "fixture_results" if table == "session_results" else "session_results")
    return lance.dataset(fixture_uri).to_table().cast(recovery.SESSION_RESULT_SCHEMA)


@pytest.fixture
def recipe(table: str) -> RecipeUnderTest:
    """Drive the same callbacks used by the complete recipe."""
    return pass_recipe(table)


class TestMultimodalSplitConformance(AppendConformance):
    """Qualify session, episode, and error publication using real Lance."""
