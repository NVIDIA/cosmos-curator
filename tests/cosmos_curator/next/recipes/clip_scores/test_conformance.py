# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the clip-score field set against the shared enrichment contract."""

from pathlib import Path

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment.inputs import EnrichmentInput, open_enrichment_input
from cosmos_curator.next.recipes.clip_scores import pipeline
from cosmos_curator.next.recipes.clip_scores.bindings import resolve_bindings
from cosmos_curator.next.recipes.clip_scores.config import ResolvedClipScoresConfig
from tests.cosmos_curator.next.enrichment.conformance import EnrichmentConformance, RecipeUnderTest


@pytest.fixture
def config(tmp_path: Path) -> ResolvedClipScoresConfig:
    """Bind synthetic completed-transcode spans to one score group."""
    return ResolvedClipScoresConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "clip-scores",
            "input": {"media_root": str(tmp_path / "media")},
            "scorers": [{"kind": "blockiness", "name": "blocking", "sample_fps": 2.0}],
        }
    )


def _retune(config: ResolvedClipScoresConfig) -> ResolvedClipScoresConfig:
    return ResolvedClipScoresConfig.resolve_data(config.model_dump(), overrides=["execution.rows_per_checkpoint=1"])


def _recontract(config: ResolvedClipScoresConfig) -> ResolvedClipScoresConfig:
    data = config.model_dump(mode="json")
    blockiness = [scorer for scorer in data["scorers"] if scorer["kind"] == "blockiness"]
    if blockiness:
        for scorer in blockiness:
            scorer["sample_fps"] = 4.0
    else:
        # A scorer name changes the result contract without changing a fixed sampling rate.
        for scorer in data["scorers"]:
            scorer["name"] += "_recontracted"
    return ResolvedClipScoresConfig.resolve_data(data)


@pytest.fixture
def recipe() -> RecipeUnderTest:
    """Drive the recipe through its public binding and run entry points."""
    return RecipeUnderTest(pipeline, resolve_bindings, _retune, _recontract)


@pytest.mark.parametrize("mixed", [False, True], ids=["aesthetic-only", "aesthetic-first"])
def test_recontract_preserves_aesthetic_sampling(
    config: ResolvedClipScoresConfig, recipe: RecipeUnderTest, *, mixed: bool
) -> None:
    """Change the score contract without changing the fixed aesthetic sampling rate."""
    data = config.model_dump(mode="json")
    aesthetic = {"kind": "aesthetic", "name": "aesthetic", "sample_fps": 1.0}
    data["scorers"] = [aesthetic, *data["scorers"]] if mixed else [aesthetic]
    original = ResolvedClipScoresConfig.resolve_data(data)

    changed = recipe.recontract(original)

    expected_fps = {"aesthetic": 1.0, "blockiness": 4.0} if mixed else {"aesthetic": 1.0}
    assert {scorer.kind: scorer.sample_fps for scorer in changed.scorers} == expected_fps
    assert resolve_bindings(changed).spec.result_contract != resolve_bindings(original).spec.result_contract


@pytest.fixture
def enrichment_input(config: ResolvedClipScoresConfig) -> EnrichmentInput:
    """Use two fragments of ready spans with the exact schema enrichment protects."""
    bindings = resolve_bindings(config)
    spans = [
        {
            "source_id": "source",
            "source_uri": "/data/source.mp4",
            "stream_index": 0,
            "span_id": f"span-{index}",
            "transcode_contract_id": "transcode-v1",
            "clip_id": f"clip-{index}",
            "clip_uri": f"/data/clip-{index}.mp4",
            "clip_size_bytes": 1,
            "clip_duration_ns": 1_000_000_000,
        }
        for index in range(4)
    ]
    lance.write_dataset(
        pa.Table.from_pylist(spans, schema=bindings.spec.input_fields),
        bindings.uri,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )
    return open_enrichment_input(bindings)


@pytest.fixture
def dataset(enrichment_input: EnrichmentInput) -> lance.LanceDataset:
    """Return the pinned table used by shared conformance cases."""
    return enrichment_input.dataset


@pytest.fixture
def results(enrichment_input: EnrichmentInput) -> pa.Table:
    """Stage canonical score values at the original fragment addresses."""
    spec = enrichment_input.bindings.spec
    contract = spec.result_contract["scorers"]["clip_score_blocking"]
    rows = [
        {
            "fragment_id": fragment.fragment_id,
            "row_offset": offset,
            "clip_id": clip_id,
            "clip_score_blocking": {"score": 0.25, "status": "ok", "contract_id": contract, "error_type": None},
        }
        for fragment in enrichment_input.dataset.get_fragments()
        for offset, clip_id in enumerate(fragment.to_table(columns=["clip_id"])["clip_id"].to_pylist())
    ]
    return pa.Table.from_pylist(rows, schema=spec.result_schema)


class TestClipScoresConformance(EnrichmentConformance):
    """Check publication, recovery identity, and refusal to commit incomplete work."""
