# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Population counts by embedding status, and the refusal of vectors from another video-embed contract.

Each fragment is counted as the run's tasks count it and the rows are totaled as the driver totals
them; the recipe runs end to end on a local Ray cluster in ``test_ray_pipeline``.
"""

import lance
import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.video_dedup import pipeline, processing
from cosmos_curator.next.recipes.video_dedup.config import ResolvedVideoDedupConfig
from cosmos_curator.next.recipes.video_dedup.contracts import DedupContract
from tests.cosmos_curator.next.recipes.video_dedup.conftest import (
    build_corpus,
    embedded_row,
    success_metadata,
    write_clips,
)


def _population(dataset: lance.LanceDataset, contract: DedupContract) -> pipeline.Population:
    fragment_ids = tuple(fragment.fragment_id for fragment in dataset.get_fragments())
    counts = processing.count_fragments(
        pa.table({"fragment_id": pa.array(fragment_ids, type=pa.int64())}),
        uri=dataset.uri,
        version=int(dataset.version),
        storage_profile="default",
        status_column=contract.status_column,
        digest_column=contract.digest_column,
        embedding_digest=contract.embedding.digest,
    )
    return pipeline.population_from_counts(fragment_ids, counts.to_pylist(), contract)


def test_count_population(config: ResolvedVideoDedupConfig, contract: DedupContract) -> None:
    """Counts cover clips with an ID; pending is whatever has no terminal embedding."""
    corpus = build_corpus(contract.embedding, groups=2, copies=2, singles=5)
    dataset = write_clips(config, corpus.rows, rows_per_fragment=4)
    population = _population(dataset, contract)
    assert (population.clip_rows, population.claimed_rows, population.failed_rows, population.pending_rows) == (
        11,
        9,
        1,
        1,
    )
    assert population.fragment_ids == tuple(fragment.fragment_id for fragment in dataset.get_fragments())
    assert sum(population.claimed_by_fragment().values()) == population.claimed_rows


def test_count_population_of_an_empty_table(config: ResolvedVideoDedupConfig, contract: DedupContract) -> None:
    """An empty table counts zero."""
    population = _population(write_clips(config, [], rows_per_fragment=4), contract)
    assert (population.clip_rows, population.claimed_rows, population.pending_rows) == (0, 0, 0)


def test_foreign_embedding_contract_is_refused(config: ResolvedVideoDedupConfig, contract: DedupContract) -> None:
    """Vectors from another video-embed contract would share a cosine space without a shared meaning."""
    spec = contract.embedding
    row = embedded_row(spec, "clip-0", np.ones(spec.dimension, dtype=np.float32))
    row[spec.metadata_field] = success_metadata(spec, contract_digest="0" * 64)
    with pytest.raises(ValueError, match="different video-embed contract"):
        _population(write_clips(config, [row], rows_per_fragment=4), contract)
