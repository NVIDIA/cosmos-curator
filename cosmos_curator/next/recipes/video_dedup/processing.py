# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ray Data transforms: count clips, sample the fit set, route clips to clusters, and apply SemDeDup per cluster.

Every function here takes and returns Arrow tables and runs on workers; ``pipeline`` wires them into
one plan. Routed rows carry a ``group_key``: a claimed clip's cluster ID, or for a clip the run does
not claim, ``-(fragment_id + 1)``. Unclaimed rows therefore travel through the same ``groupby`` as
claimed ones, so the plan reads the table once, while no single group gathers every unclaimed clip.
"""

from typing import Any

import lance
import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import ray

from cosmos_curator.core.utils.storage.storage_utils import get_lance_storage_options
from cosmos_curator.next.core.lance_datasource import ROW_ADDRESS_FIELDS
from cosmos_curator.next.recipes.video_dedup import clustering, semdedup
from cosmos_curator.next.recipes.video_dedup.contracts import (
    EPS_LADDER,
    ERROR_STATUS,
    ID_COLUMN,
    SUCCESS_STATUS,
    DedupContract,
    dedup_array,
    duplicate_threshold,
    unclaimed_array,
)

GROUP_KEY = "group_key"
CENTROID_SIMILARITY = "centroid_similarity"
VECTOR = "vector"


def vector_type(dimension: int) -> pa.DataType:
    """Return the type of the unit vectors that routed rows and the fit sample carry."""
    return pa.list_(pa.float32(), dimension)


def sample_schema(dimension: int) -> pa.Schema:
    """Return the fit sample's schema: each clip's address, for a deterministic order, and unit vector."""
    return pa.schema([*ROW_ADDRESS_FIELDS, pa.field(VECTOR, vector_type(dimension), nullable=False)])


def read_schema(contract: DedupContract) -> pa.Schema:
    """Return the routing read's projection: ID, vector, the embedding's status alone, and row addresses."""
    return pa.schema(
        [
            contract.input_fields.field(ID_COLUMN),
            contract.input_fields.field(contract.embedding.vector_field),
            pa.field(contract.status_column, pa.string()),
            *ROW_ADDRESS_FIELDS,
        ]
    )


def routed_schema(dimension: int, id_field: pa.Field) -> pa.Schema:
    """Return the schema of every clip with an ID, keyed for the per-cluster ``groupby``."""
    return pa.schema(
        [
            *ROW_ADDRESS_FIELDS,
            id_field.with_nullable(nullable=False),
            pa.field(GROUP_KEY, pa.int64(), nullable=False),
            pa.field(CENTROID_SIMILARITY, pa.float32()),
            pa.field(VECTOR, vector_type(dimension)),
        ]
    )


def _with_status(
    ids: pa.Array | pa.ChunkedArray, status: pa.Array | pa.ChunkedArray, value: str
) -> npt.NDArray[np.bool_]:
    """Clips with an ID whose embedding status is ``value``."""
    marked = pc.and_(pc.is_valid(ids), pc.fill_null(pc.equal(status, value), fill_value=False))
    return np.asarray(marked.to_numpy(zero_copy_only=False), dtype=np.bool_)


def _successful(ids: pa.Array | pa.ChunkedArray, status: pa.Array | pa.ChunkedArray) -> npt.NDArray[np.bool_]:
    """Clips the run claims: an ID and a terminal ``success`` embedding."""
    return _with_status(ids, status, SUCCESS_STATUS)


def _matrix(vectors: pa.Array | pa.ChunkedArray, dimension: int) -> npt.NDArray[np.float32]:
    """Decode fixed-size vectors that must all be present into an ``(n, d)`` float32 matrix."""
    if vectors.null_count:
        msg = "Successful video embeddings must have a vector"
        raise ValueError(msg)
    flat = pc.list_flatten(vectors).to_numpy(zero_copy_only=False)
    return np.asarray(flat, dtype=np.float32).reshape(len(vectors), dimension)


def _vectors(matrix: npt.NDArray[np.float32], valid: npt.NDArray[np.bool_] | None = None) -> pa.Array:
    """Encode an ``(n, d)`` float32 matrix as fixed-size vectors, NULL where ``valid`` is false."""
    dimension = matrix.shape[1]
    mask = None if valid is None else pa.array(~valid)
    return pa.FixedSizeListArray.from_arrays(pa.array(matrix.reshape(-1), type=pa.float32()), dimension, mask=mask)


FRAGMENT_COUNTS_SCHEMA = pa.schema(
    [
        pa.field(name, pa.int64(), nullable=False)
        for name in ("fragment_id", "clip_rows", "claimed", "failed", "foreign_contract")
    ]
)


def _fragment(dataset: lance.LanceDataset, fragment_id: int) -> lance.LanceFragment:
    """Open one fragment of the pinned table."""
    fragment = dataset.get_fragment(fragment_id)
    if fragment is None:
        msg = f"Fragment {fragment_id} is absent at Lance version {dataset.version}"
        raise ValueError(msg)
    return fragment


def _claimed_rows(
    dataset: lance.LanceDataset, fragment_id: int, status_column: str
) -> tuple[lance.LanceFragment, npt.NDArray[np.bool_]]:
    """Open one pinned fragment and mark its claimed rows from the embedding status alone."""
    fragment = _fragment(dataset, fragment_id)
    status = fragment.to_table(columns=[ID_COLUMN, status_column])
    return fragment, _successful(status.column(ID_COLUMN), status.column(status_column))


def _pinned(uri: str, version: int, storage_profile: str) -> lance.LanceDataset:
    return lance.dataset(
        uri, version=version, storage_options=get_lance_storage_options(uri, profile_name=storage_profile)
    )


def count_fragments(  # noqa: PLR0913 -- serializable worker inputs
    batch: pa.Table,
    *,
    uri: str,
    version: int,
    storage_profile: str,
    status_column: str,
    digest_column: str,
    embedding_digest: str,
) -> pa.Table:
    """Count each listed fragment's clips by embedding status, reading the ID and two metadata subfields.

    ``claimed`` sizes the fragment's share of the fit sample. ``foreign_contract`` counts claimed
    clips whose vectors another video-embed contract produced, which the run refuses.
    """
    dataset = _pinned(uri, version, storage_profile)
    counts: dict[str, list[int]] = {name: [] for name in FRAGMENT_COUNTS_SCHEMA.names}
    for fragment_id in batch.column("fragment_id").to_pylist():
        table = _fragment(dataset, fragment_id).to_table(columns=[ID_COLUMN, status_column, digest_column])
        ids, status = table.column(ID_COLUMN), table.column(status_column)
        claimed = _successful(ids, status)
        other_contract = pc.fill_null(pc.not_equal(table.column(digest_column), embedding_digest), fill_value=False)
        counts["fragment_id"].append(int(fragment_id))
        counts["clip_rows"].append(len(ids) - ids.null_count)
        counts["claimed"].append(int(claimed.sum()))
        counts["failed"].append(int(_with_status(ids, status, ERROR_STATUS).sum()))
        counts["foreign_contract"].append(
            int((claimed & np.asarray(other_contract.to_numpy(zero_copy_only=False), dtype=np.bool_)).sum())
        )
    return pa.Table.from_pydict(counts, schema=FRAGMENT_COUNTS_SCHEMA)


def sample_fragments(  # noqa: PLR0913 -- serializable worker inputs
    batch: pa.Table,
    *,
    uri: str,
    version: int,
    storage_profile: str,
    status_column: str,
    vector_field: str,
    dimension: int,
    seed: int,
) -> pa.Table:
    """Draw each listed fragment's allocated share of the fit sample, reading only the sampled vectors.

    ``batch`` lists ``fragment_id`` and its ``sample_rows`` from ``clustering.allocate_sample``.
    Statuses are scanned to find claimed clips; vectors are fetched with Lance random access, so
    the sample costs a fraction of a full vector scan when it is small.
    """
    dataset = _pinned(uri, version, storage_profile)
    tables = []
    for fragment_id, rows in zip(
        batch.column("fragment_id").to_pylist(), batch.column("sample_rows").to_pylist(), strict=True
    ):
        fragment, claimed = _claimed_rows(dataset, fragment_id, status_column)
        offsets = clustering.sample_offsets(claimed, rows=rows, seed=seed, fragment_id=fragment_id)
        if not len(offsets):
            continue
        sampled = fragment.take(offsets.tolist(), columns=[vector_field]).column(vector_field)
        tables.append(
            pa.Table.from_arrays(
                [
                    pa.array(np.full(len(offsets), fragment_id, dtype=np.int64)),
                    pa.array(offsets),
                    _vectors(clustering.unit_rows(_matrix(sampled, dimension))),
                ],
                schema=sample_schema(dimension),
            )
        )
    return pa.concat_tables(tables) if tables else sample_schema(dimension).empty_table()


def fit_table(sample: pa.Table, *, clusters: int, epochs: int, seed: int, device: str) -> clustering.Centroids:
    """Train centroids on sampled rows in address order, so scheduling cannot change the fit."""
    ordered = sample.sort_by([("fragment_id", "ascending"), ("row_offset", "ascending")])
    vectors = ordered.column(VECTOR)
    return clustering.fit_centroids(
        _matrix(vectors, vectors.type.list_size), clusters=clusters, epochs=epochs, seed=seed, device=device
    )


def fit_sample(
    sample: list["ray.ObjectRef[pa.Table]"], *, clusters: int, epochs: int, seed: int, device: str
) -> clustering.Centroids:
    """Gather the sample's blocks in the fit task and train on them; the remote entry point."""
    if not sample:
        msg = "The fit sample is empty; raise clustering.fit_sample_rows"
        raise ValueError(msg)
    return fit_table(pa.concat_tables(ray.get(sample)), clusters=clusters, epochs=epochs, seed=seed, device=device)


def route_rows(  # noqa: PLR0913 -- serializable worker inputs
    batch: pa.Table,
    *,
    status_column: str,
    vector_field: str,
    dimension: int,
    schema: pa.Schema,
    centroids: "ray.ObjectRef[npt.NDArray[np.float32]] | npt.NDArray[np.float32]",
) -> pa.Table:
    """Normalize and assign each claimed clip to its nearest centroid; key the rest by fragment.

    ``centroids`` arrives as an ObjectRef: ``fn_kwargs`` are captured in the map closure rather
    than passed as task arguments, so Ray does not resolve it.
    """
    basis = ray.get(centroids) if isinstance(centroids, ray.ObjectRef) else centroids
    rows = batch.num_rows
    claimed = _successful(batch.column(ID_COLUMN), batch.column(status_column))
    group_key = -(np.asarray(batch.column("fragment_id").to_numpy(zero_copy_only=False), dtype=np.int64) + 1)
    similarity = np.zeros(rows, dtype=np.float32)
    unit = np.zeros((rows, dimension), dtype=np.float32)
    if claimed.any():
        unit[claimed] = clustering.unit_rows(_matrix(batch.column(vector_field).filter(pa.array(claimed)), dimension))
        labels, similarity[claimed] = clustering.assign_clusters(unit[claimed], basis)
        group_key[claimed] = labels
    return pa.Table.from_arrays(
        [
            batch.column("fragment_id"),
            batch.column("row_offset"),
            batch.column(ID_COLUMN),
            pa.array(group_key),
            pa.array(similarity, mask=~claimed),
            _vectors(unit, claimed),
        ],
        schema=schema,
    )


def dedup_group(group: pa.Table, *, eps: float, device: str, result_schema: pa.Schema) -> pa.Table:
    """Apply SemDeDup to one cluster, or emit NULL results for one fragment's unclaimed clips.

    The ``map_groups`` UDF: one call per ``group_key``. Returns canonical rows in
    ``result_schema``, with the vector dropped.
    """
    keys = pc.unique(group.column(GROUP_KEY)).to_pylist()
    if len(keys) != 1:
        # A mixed group would compare clips across clusters, producing verdicts no partition justifies.
        msg = f"One dedup group must hold exactly one {GROUP_KEY}, got {keys}"
        raise ValueError(msg)
    key = int(keys[0])
    if key < 0:
        results = unclaimed_array(group.num_rows)
    else:
        clip_ids = group.column(ID_COLUMN).to_pylist()
        similarity = np.asarray(group.column(CENTROID_SIMILARITY).to_numpy(zero_copy_only=False), dtype=np.float32)
        vectors = group.column(VECTOR)
        verdicts = semdedup.dedup_cluster(
            clip_ids,
            _matrix(vectors, vectors.type.list_size),
            similarity,
            threshold=duplicate_threshold(eps),
            device=device,
        )
        results = dedup_array(
            claimed=np.ones(group.num_rows, dtype=np.bool_),
            duplicate=verdicts.duplicate,
            nearest_similarity=verdicts.nearest_similarity,
            nearest_clip_id=[None if index < 0 else clip_ids[index] for index in verdicts.nearest_index.tolist()],
            cluster_id=np.full(group.num_rows, key, dtype=np.int32),
            centroid_similarity=similarity,
        )
    return pa.Table.from_arrays(
        [group.column("fragment_id"), group.column("row_offset"), group.column(ID_COLUMN), results],
        schema=result_schema,
    )


COUNT_COLUMNS = ("rows", "claimed", "duplicates", *(f"duplicates_at_{eps}" for eps in EPS_LADDER))


def verdict_counts(batch: pa.Table, *, field_name: str, eps: float) -> pa.Table:
    """Count one block's results: rows, claimed clips, duplicates, and duplicates along the eps ladder."""
    values = batch.column(field_name)
    nearest = pc.struct_field(values, "nearest_similarity").to_numpy(zero_copy_only=False)
    nearest = np.asarray(nearest, dtype=np.float32)
    counts: dict[str, Any] = {
        "rows": batch.num_rows,
        "claimed": batch.num_rows - values.null_count,
        "duplicates": int(np.sum(nearest > duplicate_threshold(eps))),
    }
    for ladder_eps in EPS_LADDER:
        counts[f"duplicates_at_{ladder_eps}"] = int(np.sum(nearest > duplicate_threshold(ladder_eps)))
    return pa.Table.from_pylist([counts], schema=pa.schema([(name, pa.int64()) for name in COUNT_COLUMNS]))
