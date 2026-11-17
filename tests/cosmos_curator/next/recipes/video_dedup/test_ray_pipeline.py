# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the real Ray Data plan on CPU: sample, fit task, routing, per-cluster groups, and publication.

These are the recipe's end-to-end tests; the transforms they compose have unit tests of their own.
"""

from collections.abc import Callable
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import ray

from cosmos_curator.next.core.lance_transactions import CONTRACT_DIGEST_KEY, KIND_KEY
from cosmos_curator.next.enrichment.commit import PreparedFragment
from cosmos_curator.next.enrichment.contracts import owned_fields
from cosmos_curator.next.enrichment.execution import FIELD_KEY
from cosmos_curator.next.recipes.video_dedup import pipeline, publication
from cosmos_curator.next.recipes.video_dedup.config import ResolvedVideoDedupConfig
from cosmos_curator.next.recipes.video_dedup.contracts import DedupContract, resolve_contract
from tests.cosmos_curator.next.recipes.video_dedup.conftest import (
    assert_corpus_results,
    assert_equivalent_results,
    build_corpus,
    dedup_config,
    embedded_row,
    failed_row,
    pending_row,
    results_by_id,
    source_outcome_row,
    write_clips,
)

pytestmark = pytest.mark.integration


def test_recipe_publishes_on_a_local_cluster(
    ray_local: None, config: ResolvedVideoDedupConfig, contract: DedupContract
) -> None:
    """One survivor per group, NULL for unclaimed clips, provenance, untouched inputs, and a deterministic rerun."""
    del ray_local
    corpus = build_corpus(contract.embedding)
    written = write_clips(config, corpus.rows, rows_per_fragment=37)
    summary = pipeline.run_config(config)
    results = results_by_id(config)
    assert_corpus_results(corpus, results)
    duplicates = sum(len(group) - 1 for group in corpus.groups)
    assert summary["clip_rows"] == len(corpus.rows) - 1  # the source outcome has no clip
    assert summary["claimed_rows"] == summary["clip_rows"] - 2  # one pending, one failed
    assert (summary["pending_embedding_rows"], summary["failed_embedding_rows"]) == (1, 1)
    assert summary["duplicate_rows"] == duplicates
    assert summary["kept_rows"] == summary["claimed_rows"] - duplicates
    assert summary["duplicates_by_eps"]["0.01"] == duplicates
    assert summary["clusters"] >= 1
    assert summary["fit_rows"] == summary["claimed_rows"]  # fewer claimed clips than fit_sample_rows: all are fit
    assert summary["clips_lance_version"] == written.version + 2  # field registration, then one result commit
    assert list(summary["phase_seconds"]) == ["count", "fit", "dedup", "publication"]
    assert None not in summary["phase_seconds"].values()
    # The statistics describe the dedup plan. On CPU, Ray's default shuffle runs the dedup function in its
    # reduce tasks, one per partition, whose time comes from the workers.
    dedup = summary["processing_stats"]["operators"][-1]
    assert dedup["operator"].endswith("MapBatches(dedup_group)"), dedup
    assert (dedup["rows_in"], dedup["rows_out"]) == (summary["clip_rows"], summary["clip_rows"])
    assert dedup["tasks"] > 1
    assert dedup["task_time_s"] > 0
    published = lance.dataset(config.input.clips_lance_uri)
    properties = published.read_transaction(published.version).transaction_properties
    assert properties[KIND_KEY] == "video-dedup"
    assert properties[FIELD_KEY] == contract.field_name
    assert properties[CONTRACT_DIGEST_KEY] == contract.digest
    # Inputs and their files are untouched.
    before = written.to_table(columns=contract.input_fields.names)
    assert published.to_table(columns=contract.input_fields.names).equals(before)

    rerun = pipeline.run_config(config)
    assert_equivalent_results(results_by_id(config), results)
    assert rerun["clips_lance_version"] == summary["clips_lance_version"] + 1


@pytest.mark.parametrize("fit_sample_rows", [1, 50])
def test_sampled_fit_marks_one_survivor_per_group(ray_local: None, tmp_path: Path, fit_sample_rows: int) -> None:
    """With more claimed clips than the sample, the fit trains on an exact seeded draw and the rule still holds.

    One sampled clip still fits one centroid rather than failing the run.
    """
    del ray_local
    config = dedup_config(tmp_path, f"clustering.fit_sample_rows={fit_sample_rows}")
    corpus = build_corpus(resolve_contract(config).embedding)
    write_clips(config, corpus.rows, rows_per_fragment=37)
    summary = pipeline.run_config(config)
    assert summary["fit_rows"] == fit_sample_rows
    assert_corpus_results(corpus, results_by_id(config))


def test_rerun_rewrites_every_row_after_an_append(
    ray_local: None, config: ResolvedVideoDedupConfig, contract: DedupContract
) -> None:
    """Appended clips join the population; a copy of an existing clip becomes a duplicate of its group."""
    del ray_local
    spec = contract.embedding
    corpus = build_corpus(spec)
    write_clips(config, corpus.rows, rows_per_fragment=37)
    pipeline.run_config(config)
    original = next(row for row in corpus.rows if row["clip_id"] == corpus.groups[0][0])
    appended = [
        embedded_row(spec, "late-copy", np.asarray(original[spec.vector_field], dtype=np.float32)),
        pending_row(spec, "late-pending"),
        failed_row(spec, "late-failed"),
        source_outcome_row(spec),
    ]
    write_clips(config, appended, rows_per_fragment=37, mode="append")
    results = results_by_id(config)
    assert results["late-copy"] is None  # appended after the run, so unclaimed until the next one
    pipeline.run_config(config)
    results = results_by_id(config)
    # The copy ties its twin's retention key exactly, so clip_id order makes it the later of the two.
    assert results["late-copy"]["duplicate"]
    assert results["late-copy"]["nearest_clip_id"] == corpus.groups[0][0]
    assert results["late-pending"] is None
    assert results["late-failed"] is None
    assert_corpus_results(corpus, results)


def test_pending_only_table_publishes_null_results(
    ray_local: None, config: ResolvedVideoDedupConfig, contract: DedupContract
) -> None:
    """Without a successful embedding nothing is claimed, but the run still publishes every clip's NULL result."""
    del ray_local
    spec = contract.embedding
    written = write_clips(config, [pending_row(spec, "a"), failed_row(spec, "b")], rows_per_fragment=4)
    summary = pipeline.run_config(config)
    assert (summary["claimed_rows"], summary["clusters"]) == (0, 0)
    assert summary["clips_lance_version"] == written.version + 2  # field registration, then one result commit
    assert results_by_id(config) == {"a": None, "b": None}
    # Nothing claimed means no centroids to fit, but the dedup plan still runs to produce the NULL results.
    phases = summary["phase_seconds"]
    assert phases["fit"] is None
    assert None not in (phases["count"], phases["dedup"], phases["publication"])
    assert summary["processing_stats"] is not None


def test_concurrent_writer_of_other_columns_is_preserved(
    ray_local: None, config: ResolvedVideoDedupConfig, contract: DedupContract, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caption-style commit between preparation and commit is kept; stale fragments are re-prepared."""
    del ray_local
    corpus = build_corpus(contract.embedding)
    write_clips(config, corpus.rows, rows_per_fragment=37)
    prepare = publication.prepare_selected_fragments
    captioned: list[int] = []

    def prepare_then_caption(
        results: ray.data.Dataset,
        *,
        selected: tuple[int, ...],
        prepare_fragment: Callable[[pa.Table], pa.Table],
        memory_bytes: int,
    ) -> list[PreparedFragment]:
        prepared = prepare(results, selected=selected, prepare_fragment=prepare_fragment, memory_bytes=memory_bytes)
        if not captioned:
            captioned.append(_caption_first_fragment(config.input.clips_lance_uri))
        return prepared

    monkeypatch.setattr(publication, "prepare_selected_fragments", prepare_then_caption)
    pipeline.run_config(config)
    assert captioned
    assert_corpus_results(corpus, results_by_id(config))
    published = lance.dataset(config.input.clips_lance_uri)
    first = published.get_fragments()[0].to_table(columns=["clip_id", "caption_test"])
    assert set(first.filter(pc.is_valid(first["clip_id"])).column("caption_test").to_pylist()) == {"caption"}
    assert published.read_transaction(published.version).transaction_properties[KIND_KEY] == "video-dedup"


def _caption_first_fragment(uri: str) -> int:
    """Commit a caption to the first fragment as another column's writer would; return the new version."""
    caption = owned_fields(pa.schema([("caption_test", pa.string())]), owner="caption-test", field_set="caption_test")
    latest = lance.dataset(uri)
    latest.add_columns(caption)
    latest = lance.dataset(uri)
    fragment = latest.get_fragments()[0]
    ids = fragment.to_table(columns=["clip_id"]).column("clip_id")
    values = pa.table({"clip_id": ids, "caption_test": pa.array(["caption"] * len(ids))})
    metadata, fields = fragment.update_columns(values, left_on="clip_id", right_on="clip_id")
    committed = lance.LanceDataset.commit(
        latest.uri,
        lance.Transaction(
            read_version=latest.version,
            operation=lance.LanceOperation.Update(updated_fragments=[metadata], fields_modified=fields),
        ),
    )
    return int(committed.version)
