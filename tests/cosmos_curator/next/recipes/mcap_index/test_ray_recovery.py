# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Actual MCAP indexing resumes durable checkpoints after a fresh driver/cluster restart."""

from pathlib import Path
from typing import NoReturn

import lance
import pyarrow as pa
import pytest
import ray

from cosmos_curator.next.append import commit
from cosmos_curator.next.recipes.mcap_index import pipeline
from cosmos_curator.next.recipes.mcap_index.config import ResolvedMcapIndexConfig
from cosmos_curator.next.recipes.mcap_index.contracts import RESULT_SCHEMA
from cosmos_curator.next.recipes.mcap_index.discovery import discover_items
from cosmos_curator.next.recipes.mcap_index.processing import IndexMcapFiles
from cosmos_curator.sensors.containers.mcap.index_artifact import read_index_artifact
from tests.cosmos_curator.next.append.fresh_cluster import assert_fresh_cluster_resume, checkpoint_first_item
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver, start_local_cluster
from tests.cosmos_curator.next.recipes.mcap_index.conftest import RECIPE


class _LoggedIndexer(IndexMcapFiles):
    def __call__(self, batch: pa.Table) -> pa.Table:
        with Path(self.config.output.path).parent.joinpath("indexed.txt").open("a") as stream:
            stream.write("\n".join(batch["source_id"].to_pylist()) + "\n")
        return super().__call__(batch)


def assert_restart(config_json: str, phase: str) -> None:
    """Run the shared restart scenario with real file staging, indexing, and artifact writes."""
    config = ResolvedMcapIndexConfig.model_validate_json(config_json)
    log = Path(config.output.path).parent / "indexed.txt"
    pipeline.IndexMcapFiles = _LoggedIndexer

    if phase == "checkpoint":
        checkpoint_first_item(RECIPE, config, process=pipeline.index_files, num_cpus=4)
        return
    summary = assert_fresh_cluster_resume(
        RECIPE,
        config,
        process=pipeline.index_files,
        work_logs=lambda: {"index": log.read_text().splitlines() if log.exists() else []},
        num_cpus=4,
    )
    assert (summary["selected_items"], summary["appended_rows"], summary["errors"]) == (3, 3, 1)


@pytest.mark.integration
@pytest.mark.parametrize("placement", ["separate_root", "beside_source"])
def test_fresh_cluster_restart(config: ResolvedMcapIndexConfig, placement: str) -> None:
    """Completed files are filtered before source access on a replacement cluster."""
    config = ResolvedMcapIndexConfig.resolve_data(
        config.model_dump(mode="json"), overrides=[f"output.index_placement.mode={placement}"]
    )
    for phase in ("checkpoint", "resume"):
        run_in_fresh_driver(f"{__name__}:assert_restart", config.model_dump_json(), phase)


def _interrupt_commit(*_args: object, **_kwargs: object) -> NoReturn:
    msg = "injected driver loss before Lance commit"
    raise RuntimeError(msg)


def _unexpected(*_args: object, **_kwargs: object) -> NoReturn:
    msg = "recovery repeated discovery or media work"
    raise AssertionError(msg)


def run_publication_attempt(config_json: str, phase: str) -> None:
    """Run one attempt with a separate driver/head and no state retained by the next attempt."""
    config = ResolvedMcapIndexConfig.model_validate_json(config_json)
    start_local_cluster(4, io_slots=0)
    try:
        if phase == "interrupt":
            pipeline.IndexMcapFiles = _LoggedIndexer
            commit.commit_append = _interrupt_commit
            with pytest.raises(RuntimeError, match="injected driver loss"):
                pipeline.run_config(config)
        else:
            pipeline.index_files = _unexpected
            pipeline.discover_items = _unexpected
            summary = pipeline.run_config(config)
            assert (summary["selected_items"], summary["appended_rows"], summary["errors"]) == (3, 3, 1)
            assert summary["cleanup_complete"] is True
    finally:
        ray.shutdown()


@pytest.mark.integration
@pytest.mark.parametrize("placement", ["separate_root", "beside_source"])
def test_new_driver_recovers_publication_without_sources(config: ResolvedMcapIndexConfig, placement: str) -> None:
    """A new driver publishes staged results even when source files are no longer available."""
    config = ResolvedMcapIndexConfig.resolve_data(
        config.model_dump(mode="json"), overrides=[f"output.index_placement.mode={placement}"]
    )
    reference = ResolvedMcapIndexConfig.resolve_data(
        config.model_dump(mode="json"), overrides=[f"output.path={Path(config.output.path).parent / 'reference'}"]
    )
    expected = IndexMcapFiles(reference)(discover_items(reference)).to_pylist()
    reference_artifacts = {row["source_id"]: row["index_uri"] for row in expected if row["index_uri"] is not None}
    for row in expected:
        if row["index_uri"] is not None and row["index_uri"].startswith(reference.output.path + "/"):
            row["index_uri"] = config.output.path + row["index_uri"].removeprefix(reference.output.path)
    run_in_fresh_driver(f"{__name__}:run_publication_attempt", config.model_dump_json(), "interrupt")
    assert lance.dataset(config.output.manifest_lance_uri).count_rows() == 0
    log = Path(config.output.path).parent / "indexed.txt"
    indexed = sorted(log.read_text().splitlines())
    assert len(indexed) == 3
    for uri in config.input.uris:
        Path(uri).unlink()
    run_in_fresh_driver(f"{__name__}:run_publication_attempt", config.model_dump_json(), "resume")
    assert sorted(log.read_text().splitlines()) == indexed
    rows = lance.dataset(config.output.manifest_lance_uri).to_table()
    assert sorted(rows["source_id"].to_pylist()) == indexed
    assert len(set(rows["source_id"].to_pylist())) == 3
    order = [("source_id", "ascending")]
    assert rows.schema.remove_metadata().equals(RESULT_SCHEMA, check_metadata=True)
    assert rows.sort_by(order).equals(
        pa.Table.from_pylist(expected, schema=RESULT_SCHEMA).sort_by(order), check_metadata=False
    )
    for row in rows.to_pylist():
        if row["index_uri"] is not None:
            restored = read_index_artifact(Path(row["index_uri"]).read_bytes())
            clean = read_index_artifact(Path(reference_artifacts[row["source_id"]]).read_bytes())
            assert restored.table.equals(clean.table, check_metadata=True)
