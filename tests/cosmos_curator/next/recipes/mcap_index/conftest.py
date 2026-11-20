# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local canonical protobuf recordings and shared append conformance bindings."""

from pathlib import Path

import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.mcap_index import pipeline
from cosmos_curator.next.recipes.mcap_index.bindings import resolve_bindings
from cosmos_curator.next.recipes.mcap_index.config import ResolvedMcapIndexConfig
from cosmos_curator.next.recipes.mcap_index.discovery import discover_items
from cosmos_curator.next.recipes.mcap_index.pipeline_kind import PIPELINE_KIND
from cosmos_curator.next.recipes.mcap_index.processing import IndexMcapFiles
from tests.cosmos_curator.next.append.conformance import RecipeUnderTest
from tests.cosmos_curator.sensors.test_sensor import _recording


@pytest.fixture
def config(tmp_path: Path) -> ResolvedMcapIndexConfig:
    """Create a populated MCAP, empty channels, and a malformed source."""
    sources = tmp_path / "sources"
    sources.mkdir()
    for name, times in (("measurements", (10, 20, 30, 40)), ("empty", ())):
        with _recording(indexed=True, times=times)[0] as source:
            (sources / f"{name}.mcap").write_bytes(source.getvalue())
    (sources / "bad.mcap").write_bytes(b"not an MCAP")
    raw = PIPELINE_KIND.template_payload()["config"]
    raw["input"] = {"uris": [str(path) for path in sorted(sources.glob("*.mcap"))]}
    raw["output"] = {"path": str(tmp_path / "output")}
    raw["execution"] = {
        "min_actors": 1,
        "max_actors": 2,
        "num_cpus": 0.5,
        "actor_memory_gb": 0.25,
        "rows_per_checkpoint": 1,
        "rows_per_fragment": 2,
    }
    return ResolvedMcapIndexConfig.resolve_data(raw)


@pytest.fixture
def results(config: ResolvedMcapIndexConfig) -> pa.Table:
    """Process real local artifacts for all three source outcomes."""
    return IndexMcapFiles(config)(discover_items(config))


def _retune(config: ResolvedMcapIndexConfig) -> ResolvedMcapIndexConfig:
    return ResolvedMcapIndexConfig.resolve_data(
        config.model_dump(mode="json"), overrides=["execution.max_actors=1", "execution.rows_per_checkpoint=2"]
    )


def _recontract(config: ResolvedMcapIndexConfig) -> ResolvedMcapIndexConfig:
    return ResolvedMcapIndexConfig.resolve_data(config.model_dump(mode="json"), overrides=["index.indexing_version=2"])


RECIPE = RecipeUnderTest(
    pipeline=pipeline,
    resolve_bindings=resolve_bindings,
    discover=discover_items,
    retune=_retune,
    recontract=_recontract,
)


@pytest.fixture
def recipe() -> RecipeUnderTest:
    """Drive the recipe through its own publication and discovery functions."""
    return RECIPE
