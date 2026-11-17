# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The dedup field set, the inputs it is computed from, its result contract, and terminal-value validation.

One run owns one nullable struct column per video-embed variant, for ``336p``::

    dedup_cosmos_embed1_336p_v1: struct<
      duplicate:           bool not null     nearest_similarity > float32(1 - eps)
      nearest_similarity:  float32           max cosine to any EARLIER clip of its cluster
      nearest_clip_id:     string            the clip attaining it; NULL with the similarity
      cluster_id:          int32 not null    e-means cluster, meaningful only within one run
      centroid_similarity: float32 not null  the retention-order key
    >

A NULL struct means the run did not claim the clip: its embedding is pending or failed. A claimed
clip that is first in its cluster's retention order has no earlier clip, so both ``nearest_*``
values are NULL and it is never a duplicate. ``nearest_similarity`` does not depend on ``eps``, so
``nearest_similarity > float32(1 - e)`` re-applies the rule at any other threshold ``e`` without a
rerun. The threshold must be float32 too: a score equal to ``float32(1 - e)`` is kept, yet it can
lie on the other side of a float64 ``1 - e``; ``float32(0.99)`` exceeds ``0.99``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property, partial
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc

from cosmos_curator.next.enrichment.contracts import EnrichmentSpec, owned_fields
from cosmos_curator.next.recipes.video_dedup.config import ClusteringConfig, ResolvedVideoDedupConfig
from cosmos_curator.next.recipes.video_embed.contracts import ModelSpec, resolve_model_spec
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA
from cosmos_curator.next.utils.identity import canonical_digest

SCHEMA_VERSION = 1
OWNER = "video-dedup"
ID_COLUMN = "clip_id"
SUCCESS_STATUS = "success"
ERROR_STATUS = "error"
# Duplicate counts at these thresholds are reported, so one run is enough to choose eps.
EPS_LADDER = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
# Cosines of float32 unit vectors may round slightly past +-1.
_COSINE_TOLERANCE = 1e-3

DEDUP_TYPE = pa.struct(
    [
        pa.field("duplicate", pa.bool_(), nullable=False),
        pa.field("nearest_similarity", pa.float32()),
        pa.field("nearest_clip_id", pa.string()),
        pa.field("cluster_id", pa.int32(), nullable=False),
        pa.field("centroid_similarity", pa.float32(), nullable=False),
    ]
)


def duplicate_threshold(eps: float) -> np.float32:
    """Return ``1 - eps`` as the float32 a nearest similarity must strictly exceed.

    Scores are float32 and so is the threshold: a score equal to it is kept. Readers re-applying
    the rule must cast their threshold to float32 as well. A stored score equal to
    ``float32(1 - eps)`` can lie above the float64 ``1 - eps``, as ``float32(0.99)`` does, and
    would then read as a duplicate.
    """
    return np.float32(1.0 - eps)


@dataclass(frozen=True)
class DedupContract:
    """One deduplication of one video-embed field: the owned column, its inputs, and its rules."""

    embedding: ModelSpec
    clustering: ClusteringConfig
    eps: float

    @property
    def field_name(self) -> str:
        """Name the result after the embedding it deduplicates, as video-embed names its vectors."""
        return f"dedup_cosmos_embed1_{self.embedding.variant}_v{SCHEMA_VERSION}"

    @property
    def status_column(self) -> str:
        """Project only the embedding's terminal status out of its metadata struct."""
        return f"{self.embedding.metadata_field}.status"

    @property
    def digest_column(self) -> str:
        """Project only the video-embed contract digest out of the embedding's metadata struct."""
        return f"{self.embedding.metadata_field}.contract_digest"

    @property
    def threshold(self) -> np.float32:
        """The float32 similarity a duplicate's nearest earlier clip must exceed."""
        return duplicate_threshold(self.eps)

    @cached_property
    def input_fields(self) -> pa.Schema:
        """Clip identity plus video-embed's two owned fields, exactly as it registers them."""
        return pa.schema([CLIP_SCHEMA.field(ID_COLUMN), *self.embedding.fields])

    @cached_property
    def output_fields(self) -> pa.Schema:
        """The one owned struct column, nullable so a clip the run did not claim reads NULL."""
        return owned_fields(pa.schema([pa.field(self.field_name, DEDUP_TYPE)]), owner=OWNER, field_set=self.field_name)

    @cached_property
    def result_contract(self) -> dict[str, Any]:
        """Result-defining choices only; resources, device, and batching are excluded."""
        clustering = self.clustering
        return {
            "schema_version": SCHEMA_VERSION,
            "input": {
                "vector_field": self.embedding.vector_field,
                "embedding_contract_digest": self.embedding.digest,
                "eligible": "non-null clip_id with terminal success metadata under the embedding contract",
                "normalization": "float32 L2",
            },
            "clustering": {
                "algorithm": "faiss.contrib.e_means.Emeans(spherical=True)",
                "mean_cluster_rows": clustering.mean_cluster_rows,
                "fit_sample_rows": clustering.fit_sample_rows,
                "epochs": clustering.epochs,
                "seed": clustering.seed,
                "sample": "exactly min(eligible, fit_sample_rows) clips without replacement: a multivariate "
                "hypergeometric split over fragments in ID order from numpy default_rng(seed), then "
                "default_rng([seed, fragment_id]).choice within each fragment",
                "assignment": "float32 argmax of unit vector . unit centroid, lowest cluster id on ties",
            },
            "retention": {
                "order": ["centroid_similarity ascending", "clip_id ascending"],
                "candidates": "every strictly earlier clip of the cluster, duplicates included",
                "similarity": "float32 cosine",
                "nearest_tie": "earliest in retention order",
            },
            "eps": self.eps,
        }

    @cached_property
    def digest(self) -> str:
        """Name one deduplication independently of resources and placement."""
        return canonical_digest(self.result_contract)

    @cached_property
    def spec(self) -> EnrichmentSpec:
        """Declare the owned column to the shared enrichment publisher."""
        return EnrichmentSpec(
            id_column=ID_COLUMN,
            input_fields=self.input_fields,
            output_fields=self.output_fields,
            result_contract=self.result_contract,
            validate_batch=partial(validate_dedup_batch, field_name=self.field_name, eps=self.eps),
        )


def resolve_contract(config: ResolvedVideoDedupConfig) -> DedupContract:
    """Bind the configured variant to video-embed's pinned model contract."""
    return DedupContract(
        embedding=resolve_model_spec(config.embedding.variant),
        clustering=config.clustering,
        eps=config.dedup.eps,
    )


def dedup_array(  # noqa: PLR0913 -- one argument per struct child
    *,
    claimed: npt.NDArray[np.bool_],
    duplicate: npt.NDArray[np.bool_],
    nearest_similarity: npt.NDArray[np.float32],
    nearest_clip_id: Sequence[str | None],
    cluster_id: npt.NDArray[np.int32],
    centroid_similarity: npt.NDArray[np.float32],
) -> pa.StructArray:
    """Assemble result structs; NULL where unclaimed, and NULL ``nearest_*`` where the score is NaN.

    Non-nullable children keep the placeholder values they are given under a NULL struct,
    which Lance stores as written; nulls there would violate the child's declared nullability.
    """
    no_nearest = np.isnan(nearest_similarity)
    children = [
        pa.array(duplicate, type=pa.bool_()),
        pa.array(nearest_similarity, type=pa.float32(), mask=no_nearest),
        pa.array(nearest_clip_id, type=pa.string()),
        pa.array(cluster_id, type=pa.int32()),
        pa.array(centroid_similarity, type=pa.float32()),
    ]
    return pa.StructArray.from_arrays(children, fields=list(DEDUP_TYPE), mask=pa.array(~claimed))


def unclaimed_array(rows: int) -> pa.StructArray:
    """Return ``rows`` NULL results, for clips without a successful embedding."""
    return dedup_array(
        claimed=np.zeros(rows, dtype=np.bool_),
        duplicate=np.zeros(rows, dtype=np.bool_),
        nearest_similarity=np.full(rows, np.nan, dtype=np.float32),
        nearest_clip_id=[None] * rows,
        cluster_id=np.zeros(rows, dtype=np.int32),
        centroid_similarity=np.zeros(rows, dtype=np.float32),
    )


def _require(condition: bool, reason: str) -> None:  # noqa: FBT001 -- reads as an assertion
    if not condition:
        msg = f"Invalid video-dedup result: {reason}"
        raise ValueError(msg)


def _all(values: pa.Array) -> bool:
    return bool(np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.bool_).all())


def validate_dedup_batch(batch: pa.RecordBatch, *, field_name: str, eps: float) -> None:
    """Reject claimed results that are incomplete, out of range, or disagree with ``eps``.

    NULL results are terminal too: they mark clips the run did not claim. Values stay in
    Arrow rather than expanding into Python objects.
    """
    values = batch.column(field_name)
    claimed_mask = values.is_valid()
    if not pc.any(claimed_mask).as_py():
        return
    claimed = values.filter(claimed_mask)
    ids = batch.column(ID_COLUMN).filter(claimed_mask)

    def child(name: str) -> pa.Array:
        return pc.struct_field(claimed, name)

    duplicate, nearest, nearest_id = child("duplicate"), child("nearest_similarity"), child("nearest_clip_id")
    cluster_id, centroid = child("cluster_id"), child("centroid_similarity")
    _require(
        not (duplicate.null_count or cluster_id.null_count or centroid.null_count or ids.null_count),
        "claimed clips require an ID, a verdict, a cluster, and a centroid similarity",
    )
    _require(
        _all(pc.equal(nearest.is_null(), nearest_id.is_null())),
        "nearest_similarity and nearest_clip_id must be NULL together",
    )
    _require(not pc.any(pc.less(cluster_id, 0)).as_py(), "cluster IDs must be non-negative")
    for name, scores in (("centroid_similarity", centroid), ("nearest_similarity", nearest.drop_null())):
        cosines = np.asarray(scores.to_numpy(zero_copy_only=False), dtype=np.float32)
        _require(
            bool(np.isfinite(cosines).all() and (np.abs(cosines) <= 1.0 + _COSINE_TOLERANCE).all()),
            f"{name} must be a finite cosine",
        )
    expected = pc.fill_null(pc.greater(nearest, pa.scalar(duplicate_threshold(eps), pa.float32())), fill_value=False)
    _require(_all(pc.equal(expected, duplicate)), f"duplicate must equal nearest_similarity > 1 - {eps}")
    _require(not pc.any(pc.equal(nearest_id, ids)).as_py(), "a clip cannot be its own nearest earlier clip")
