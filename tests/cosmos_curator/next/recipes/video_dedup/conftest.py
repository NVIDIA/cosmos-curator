# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small clip tables carrying video-embed's owned fields, and a corpus with known near-duplicates."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lance
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.video_dedup.config import ResolvedVideoDedupConfig, resolve_config_data
from cosmos_curator.next.recipes.video_dedup.contracts import DedupContract, resolve_contract
from cosmos_curator.next.recipes.video_embed.contracts import ModelSpec
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA

# 224p keeps vectors at 256 dimensions; the recipe treats every variant alike.
VARIANT = "224p"


def dedup_config(root: Path, *overrides: str) -> ResolvedVideoDedupConfig:
    """Resolve a CPU config with clusters small enough for a few hundred clips."""
    return resolve_config_data(
        {
            "schema_version": 1,
            "kind": "video-dedup",
            "input": {"media_root": str(root / "media")},
            "embedding": {"variant": VARIANT},
            "clustering": {"mean_cluster_rows": 40, "fit_sample_rows": 10_000, "seed": 7},
            "execution": {"device": "cpu", "lance_read_batch_size": 32, "publication_memory_gib": 0.25},
        },
        overrides=overrides,
    )


@pytest.fixture
def config(tmp_path: Path) -> ResolvedVideoDedupConfig:
    """Use local storage and the 224p field set."""
    return dedup_config(tmp_path)


@pytest.fixture
def contract(config: ResolvedVideoDedupConfig) -> DedupContract:
    """Resolve the same contract the recipe does."""
    return resolve_contract(config)


def success_metadata(spec: ModelSpec, **updates: Any) -> dict[str, Any]:  # noqa: ANN401
    """Return terminal video-embed metadata for a successful clip."""
    return {
        "embedding_schema_version": 1,
        "contract_digest": spec.digest,
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "status": "success",
        "error_type": None,
        "error_message": None,
    } | updates


def embedded_row(spec: ModelSpec, clip_id: str, vector: npt.NDArray[np.float32]) -> dict[str, Any]:
    """Return a clip whose embedding succeeded."""
    return {"clip_id": clip_id, spec.vector_field: vector.tolist(), spec.metadata_field: success_metadata(spec)}


def pending_row(spec: ModelSpec, clip_id: str) -> dict[str, Any]:
    """Return a clip video-embed has not reached."""
    return {"clip_id": clip_id, spec.vector_field: None, spec.metadata_field: None}


def failed_row(spec: ModelSpec, clip_id: str) -> dict[str, Any]:
    """Return a clip whose embedding is a terminal media error."""
    metadata = success_metadata(spec, status="error", error_type="MediaObjectError", error_message="missing")
    return {"clip_id": clip_id, spec.vector_field: None, spec.metadata_field: metadata}


def source_outcome_row(spec: ModelSpec) -> dict[str, Any]:
    """Return a video-cut source outcome: a row with no clip, outside every recipe's work set."""
    return {"clip_id": None, spec.vector_field: None, spec.metadata_field: None}


def clip_schema(spec: ModelSpec) -> pa.Schema:
    """Return the canonical clip identity plus video-embed's owned fields, as the recipe requires."""
    return pa.schema([CLIP_SCHEMA.field("clip_id"), *spec.fields])


def write_clips(
    config: ResolvedVideoDedupConfig, rows: Sequence[dict[str, Any]], *, rows_per_fragment: int, mode: str = "create"
) -> lance.LanceDataset:
    """Write ``rows`` in order, ``rows_per_fragment`` per fragment."""
    spec = resolve_contract(config).embedding
    return lance.write_dataset(
        pa.Table.from_pylist(list(rows), schema=clip_schema(spec)),
        config.input.clips_lance_uri,
        mode=mode,
        max_rows_per_file=rows_per_fragment,
        data_storage_version="2.2",
    )


@dataclass(frozen=True)
class Corpus:
    """Clips with known near-duplicate groups.

    Attributes:
        rows: Clip rows in write order, embedded unless listed below.
        groups: Clip IDs of each near-duplicate group; members are pairwise above 0.999 cosine.
        singles: Clip IDs with no near-duplicate.
        pending: Clips without an embedding yet.
        failed: Clips whose embedding failed.

    """

    rows: tuple[dict[str, Any], ...]
    groups: tuple[tuple[str, ...], ...]
    singles: tuple[str, ...]
    pending: tuple[str, ...]
    failed: tuple[str, ...]


def build_corpus(
    spec: ModelSpec, *, groups: int = 12, copies: int = 3, singles: int = 120, prefix: str = "clip", seed: int = 0
) -> Corpus:
    """Mix near-duplicate groups, unrelated singles, unclaimed clips, and source outcomes, shuffled."""
    rng = np.random.default_rng(seed)
    dimension = spec.dimension
    centers = rng.standard_normal((groups, dimension)).astype(np.float32)
    rows: list[dict[str, Any]] = []
    group_ids = []
    for group, center in enumerate(centers):
        members = []
        for copy in range(copies):
            vector = center + 0.002 * rng.standard_normal(dimension).astype(np.float32)
            clip_id = f"{prefix}-g{group:03d}-{copy}"
            rows.append(embedded_row(spec, clip_id, (vector / np.linalg.norm(vector)).astype(np.float32)))
            members.append(clip_id)
        group_ids.append(tuple(members))
    single_ids = []
    for index in range(singles):
        vector = rng.standard_normal(dimension).astype(np.float32)
        clip_id = f"{prefix}-s{index:04d}"
        rows.append(embedded_row(spec, clip_id, (vector / np.linalg.norm(vector)).astype(np.float32)))
        single_ids.append(clip_id)
    pending = (f"{prefix}-pending",)
    failed = (f"{prefix}-failed",)
    rows += [pending_row(spec, pending[0]), failed_row(spec, failed[0]), source_outcome_row(spec)]
    shuffled = tuple(rows[index] for index in rng.permutation(len(rows)))
    return Corpus(shuffled, tuple(group_ids), tuple(single_ids), pending, failed)


def results_by_id(config: ResolvedVideoDedupConfig) -> dict[str | None, dict[str, Any] | None]:
    """Read the published dedup struct for every row, keyed by clip ID."""
    field = resolve_contract(config).field_name
    table = lance.dataset(config.input.clips_lance_uri).to_table(columns=["clip_id", field])
    return {row["clip_id"]: row[field] for row in table.to_pylist()}


def assert_corpus_results(corpus: Corpus, results: dict[str | None, dict[str, Any] | None]) -> None:
    """Require one survivor per group, pointing duplicates inside their group, and NULL for unclaimed rows."""
    for group in corpus.groups:
        verdicts = [results[clip_id] for clip_id in group]
        assert all(verdict is not None for verdict in verdicts)
        assert sum(not verdict["duplicate"] for verdict in verdicts if verdict) == 1
        for verdict in verdicts:
            assert verdict is not None
            if verdict["duplicate"]:
                assert verdict["nearest_clip_id"] in group
                assert verdict["nearest_similarity"] > 0.99
    for clip_id in corpus.singles:
        verdict = results[clip_id]
        assert verdict is not None
        assert not verdict["duplicate"]
    for clip_id in (*corpus.pending, *corpus.failed, None):
        assert results[clip_id] is None


def assert_equivalent_results(
    left: dict[str | None, dict[str, Any] | None], right: dict[str | None, dict[str, Any] | None]
) -> None:
    """Require the same verdicts, neighbours, and clusters; cosines may differ by BLAS rounding."""
    assert left.keys() == right.keys()
    for clip_id, verdict in left.items():
        other = right[clip_id]
        if verdict is None or other is None:
            assert verdict is other, clip_id
            continue
        for name in ("duplicate", "nearest_clip_id", "cluster_id"):
            assert verdict[name] == other[name], (clip_id, name)
        for name in ("nearest_similarity", "centroid_similarity"):
            if verdict[name] is None or other[name] is None:
                assert verdict[name] is other[name], (clip_id, name)
            else:
                assert abs(verdict[name] - other[name]) <= 1e-6, (clip_id, name)
