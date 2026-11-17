# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Ray Data transforms, called directly on real Lance tables without a Ray runtime."""

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from cosmos_curator.next.core.lance_datasource import LanceFragmentDatasource
from cosmos_curator.next.recipes.video_dedup import clustering, processing, publication
from cosmos_curator.next.recipes.video_dedup.config import ResolvedVideoDedupConfig
from cosmos_curator.next.recipes.video_dedup.contracts import EPS_LADDER, DedupContract, dedup_array
from tests.cosmos_curator.next.recipes.video_dedup.conftest import (
    build_corpus,
    embedded_row,
    write_clips,
)


def _pinned(dataset: lance.LanceDataset, contract: DedupContract) -> dict[str, object]:
    return {
        "uri": dataset.uri,
        "version": int(dataset.version),
        "storage_profile": "default",
        "status_column": contract.status_column,
    }


def _counts(dataset: lance.LanceDataset, contract: DedupContract) -> pa.Table:
    return processing.count_fragments(
        pa.table({"fragment_id": [fragment.fragment_id for fragment in dataset.get_fragments()]}),
        **_pinned(dataset, contract),  # type: ignore[arg-type]
        digest_column=contract.digest_column,
        embedding_digest=contract.embedding.digest,
    )


def _claimed(dataset: lance.LanceDataset, contract: DedupContract) -> dict[int, int]:
    counts = _counts(dataset, contract)
    return dict(zip(counts["fragment_id"].to_pylist(), counts["claimed"].to_pylist(), strict=True))


def _sample(dataset: lance.LanceDataset, contract: DedupContract, *, sample_rows: int) -> pa.Table:
    allocation = clustering.allocate_sample(_claimed(dataset, contract), sample_rows=sample_rows, seed=7)
    return processing.sample_fragments(
        pa.table({"fragment_id": list(allocation), "sample_rows": list(allocation.values())}),
        **_pinned(dataset, contract),  # type: ignore[arg-type]
        vector_field=contract.embedding.vector_field,
        dimension=contract.embedding.dimension,
        seed=7,
    )


def _routed(dataset: lance.LanceDataset, contract: DedupContract, centroids: np.ndarray) -> pa.Table:
    datasource = LanceFragmentDatasource(
        dataset,
        fragment_ids=[fragment.fragment_id for fragment in dataset.get_fragments()],
        schema=processing.read_schema(contract),
        storage_profile="default",
        batch_size=16,
        id_column="clip_id",
    )
    dimension = contract.embedding.dimension
    return pa.concat_tables(
        processing.route_rows(
            batch,
            status_column=contract.status_column,
            vector_field=contract.embedding.vector_field,
            dimension=dimension,
            schema=processing.routed_schema(dimension, contract.input_fields.field("clip_id")),
            centroids=centroids,
        )
        for task in datasource.get_read_tasks(3)
        for batch in task()
    )


@pytest.fixture
def dataset(config: ResolvedVideoDedupConfig, contract: DedupContract) -> lance.LanceDataset:
    """Write a small corpus over several fragments and register the dedup column."""
    write_clips(config, build_corpus(contract.embedding, groups=4, copies=2, singles=20).rows, rows_per_fragment=10)
    return publication.register_field(publication.publication_bindings(config, contract))


def test_count_fragments_counts_clips_by_embedding_status(dataset: lance.LanceDataset, contract: DedupContract) -> None:
    """Counts cover clips with an ID, fragment by fragment; the source outcome has none."""
    counts = _counts(dataset, contract)
    assert counts["fragment_id"].to_pylist() == [fragment.fragment_id for fragment in dataset.get_fragments()]
    totals = {name: sum(counts[name].to_pylist()) for name in ("clip_rows", "claimed", "failed", "foreign_contract")}
    # 4 groups x 2 copies + 20 singles succeeded; one clip is pending and one failed.
    assert totals == {"clip_rows": 30, "claimed": 28, "failed": 1, "foreign_contract": 0}


def test_sample_reads_unit_vectors_of_claimed_clips_only(dataset: lance.LanceDataset, contract: DedupContract) -> None:
    """A sample as large as the table takes every claimed clip; a smaller one an exact, seeded subset."""
    everything = _sample(dataset, contract, sample_rows=1_000)
    assert everything.num_rows == 28
    vectors = np.stack(everything.column(processing.VECTOR).to_numpy(zero_copy_only=False))
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    table = dataset.to_table(columns=["clip_id", contract.status_column], with_row_address=True)
    claimed = {
        (int(address) >> 32, int(address) & 0xFFFFFFFF)
        for address, status in zip(
            table.column("_rowaddr").to_pylist(), table.column(contract.status_column).to_pylist(), strict=True
        )
        if status == "success"
    }
    sampled = set(zip(everything["fragment_id"].to_pylist(), everything["row_offset"].to_pylist(), strict=True))
    assert sampled == claimed
    part = _sample(dataset, contract, sample_rows=9)
    assert part.num_rows == 9
    assert part.equals(_sample(dataset, contract, sample_rows=9))
    assert set(zip(part["fragment_id"].to_pylist(), part["row_offset"].to_pylist(), strict=True)) <= sampled


def test_route_assigns_claimed_clips_and_keys_the_rest_by_fragment(
    dataset: lance.LanceDataset, contract: DedupContract
) -> None:
    """Claimed clips go to their nearest centroid; pending and failed clips to their fragment's group."""
    centroids = processing.fit_table(
        _sample(dataset, contract, sample_rows=1_000), clusters=3, epochs=5, seed=7, device="cpu"
    ).vectors
    routed = _routed(dataset, contract, centroids)
    assert routed.num_rows == 30
    rows = routed.to_pylist()
    claimed = [row for row in rows if row["clip_id"].startswith("clip-g") or row["clip_id"].startswith("clip-s")]
    unclaimed = [row for row in rows if row not in claimed]
    assert {row["clip_id"] for row in unclaimed} == {"clip-pending", "clip-failed"}
    for row in unclaimed:
        assert row[processing.GROUP_KEY] == -(row["fragment_id"] + 1)
        assert row[processing.VECTOR] is None
        assert row[processing.CENTROID_SIMILARITY] is None
    vectors = np.asarray([row[processing.VECTOR] for row in claimed], dtype=np.float32)
    labels, similarity = clustering.assign_clusters(vectors, centroids)
    assert [row[processing.GROUP_KEY] for row in claimed] == labels.tolist()
    np.testing.assert_allclose([row[processing.CENTROID_SIMILARITY] for row in claimed], similarity, atol=1e-6)


def test_route_rejects_success_without_a_vector(config: ResolvedVideoDedupConfig, contract: DedupContract) -> None:
    """A successful embedding without a vector breaks video-embed's contract and fails the run."""
    spec = contract.embedding
    row = embedded_row(spec, "clip-0", np.ones(spec.dimension, dtype=np.float32)) | {spec.vector_field: None}
    dataset = write_clips(config, [row], rows_per_fragment=10)
    with pytest.raises(ValueError, match="must have a vector"):
        _routed(dataset, contract, np.eye(1, spec.dimension, dtype=np.float32))


def test_dedup_group_marks_duplicates_and_passes_unclaimed_groups(
    dataset: lance.LanceDataset, contract: DedupContract
) -> None:
    """Each cluster becomes canonical results without vectors; unclaimed groups become NULL results."""
    routed = _routed(dataset, contract, np.eye(1, contract.embedding.dimension, dtype=np.float32))
    results = [
        processing.dedup_group(
            routed.filter(pc.equal(routed[processing.GROUP_KEY], key)),
            eps=0.01,
            device="cpu",
            result_schema=contract.spec.result_schema,
        )
        for key in pc.unique(routed[processing.GROUP_KEY]).to_pylist()
    ]
    combined = pa.concat_tables(results)
    assert combined.schema.equals(contract.spec.result_schema, check_metadata=True)
    verdicts = dict(zip(combined["clip_id"].to_pylist(), combined[contract.field_name].to_pylist(), strict=True))
    assert verdicts["clip-pending"] is None
    assert verdicts["clip-failed"] is None
    for group in range(4):
        pair = [verdicts[f"clip-g{group:03d}-{copy}"] for copy in range(2)]
        assert sorted(verdict["duplicate"] for verdict in pair) == [False, True]
    assert not any(verdicts[f"clip-s{index:04d}"]["duplicate"] for index in range(20))
    for result in results:
        processing_batches = result.to_batches()
        for batch in processing_batches:
            contract.spec.validate_batch(batch.select(["clip_id", contract.field_name]))


def test_dedup_group_rejects_mixed_groups(dataset: lance.LanceDataset, contract: DedupContract) -> None:
    """A group spanning two keys would compare clips no partition placed together."""
    routed = _routed(dataset, contract, np.eye(2, contract.embedding.dimension, dtype=np.float32))
    with pytest.raises(ValueError, match="exactly one group_key"):
        processing.dedup_group(routed, eps=0.01, device="cpu", result_schema=contract.spec.result_schema)


def test_verdict_counts(contract: DedupContract) -> None:
    """Counts include unclaimed rows, and the ladder re-applies the rule at each eps."""
    structs = dedup_array(
        claimed=np.asarray([True, True, True, False]),
        duplicate=np.asarray([False, True, True, False]),
        nearest_similarity=np.asarray([np.nan, 0.9995, 0.991, np.nan], dtype=np.float32),
        nearest_clip_id=[None, "a", "a", None],
        cluster_id=np.zeros(4, dtype=np.int32),
        centroid_similarity=np.zeros(4, dtype=np.float32),
    )
    batch = pa.table({contract.field_name: structs})
    (counts,) = processing.verdict_counts(batch, field_name=contract.field_name, eps=0.01).to_pylist()
    assert counts["rows"] == 4
    assert counts["claimed"] == 3
    assert counts["duplicates"] == 2
    assert [counts[f"duplicates_at_{eps}"] for eps in EPS_LADDER] == [1, 1, 1, 2, 2, 2, 2]
