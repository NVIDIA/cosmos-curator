# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deduplicate video-embed vectors: fit clusters, compare clips within them, and publish one update.

::

    clips.lance @ v, pinned
      |  driver: register the dedup column
      v
    count    each fragment's clips by embedding status; refuse vectors from another embedding contract
      v
    sample   split an exact-size uniform sample across fragments and Lance-take only the drawn vectors
      v
    fit      one task, one GPU: spherical e-means on the sample -> unit centroids
      v
    route    read clip_id, embedding status and vector; normalize claimed clips and assign
      |      each to its nearest centroid; key the rest by fragment
      v
    dedup    groupby(group_key).map_groups, one GPU per task: SemDeDup inside each cluster;
      |      unclaimed groups become NULL results; vectors are dropped here
      v
    materialize the narrow results and require exactly one per clip
      v
    publish  groupby(fragment_id): prepare column files on workers -> ONE Lance Update

Every run recomputes every verdict: nothing is checkpointed, and the commit is the only point at
which results become visible. A failed run publishes nothing and is rerun from the start.

The run summary times the count, fit (with its sample), dedup (through the result counts), and
publication phases, and reports Ray Data's statistics for the dedup plan.
"""

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import attrs
import lance
import numpy as np
import ray
from loguru import logger

from cosmos_curator.core.utils.pixi_runtime_envs import ray_data_gpu_runtime_env
from cosmos_curator.next.core.lance_datasource import LanceFragmentDatasource
from cosmos_curator.next.core.ray_runtime import configure_ray_data_progress, ensure_ray_initialized
from cosmos_curator.next.core.ray_stats import execution_stats
from cosmos_curator.next.core.run_report import RunTimer
from cosmos_curator.next.recipes.video_dedup import clustering, processing, publication
from cosmos_curator.next.recipes.video_dedup.config import Device, ResolvedVideoDedupConfig
from cosmos_curator.next.recipes.video_dedup.contracts import EPS_LADDER, ID_COLUMN, DedupContract, resolve_contract
from cosmos_curator.next.utils.arrow_utils import s3_compatibility_env_vars

# The fit and the per-cluster similarity import torch and faiss from this Pixi environment.
_GPU_ENV_NAME = "default"
# Fragments per counting or sampling task.
_FRAGMENTS_PER_TASK = 4
# Rows per dedup partition: one GPU task holds a partition's clips and vectors in host memory
# (about 3 KiB per 768-d clip) and scores its clusters one at a time.
_GROUP_PARTITION_ROWS = 250_000
_MIN_GROUP_PARTITIONS = 16
# The run's timed phases in order; registering the field and starting Ray are not timed.
_RUN_PHASES = ("count", "fit", "dedup", "publication")


@attrs.frozen
class Population:
    """The pinned table's clips by video-embed status; only clips with an ID are counted.

    Attributes:
        fragment_ids: Every fragment of the pinned table.
        fragment_claimed: Claimed clips per fragment, in ``fragment_ids`` order.
        clip_rows: Clips with an ID.
        failed_rows: Clips whose embedding is a terminal error.

    """

    fragment_ids: tuple[int, ...]
    fragment_claimed: tuple[int, ...]
    clip_rows: int
    failed_rows: int

    @property
    def claimed_rows(self) -> int:
        """Clips with a successful embedding, which the run deduplicates."""
        return sum(self.fragment_claimed)

    @property
    def pending_rows(self) -> int:
        """Clips whose embedding has no terminal result yet."""
        return self.clip_rows - self.claimed_rows - self.failed_rows

    def claimed_by_fragment(self) -> dict[int, int]:
        """Return each fragment's claimed clips, which size its share of the fit sample."""
        return dict(zip(self.fragment_ids, self.fragment_claimed, strict=True))


def _pinned_table(
    dataset: lance.LanceDataset, contract: DedupContract, config: ResolvedVideoDedupConfig
) -> dict[str, Any]:
    """Return the worker arguments that reopen the pinned table and read the embedding status."""
    return {
        "uri": dataset.uri,
        "version": int(dataset.version),
        "storage_profile": config.execution.storage_profile,
        "status_column": contract.status_column,
    }


def count_population(
    dataset: lance.LanceDataset, contract: DedupContract, config: ResolvedVideoDedupConfig
) -> Population:
    """Count every fragment's clips by embedding status with CPU tasks, before any vector is read."""
    fragment_ids = tuple(int(fragment.fragment_id) for fragment in dataset.get_fragments())
    if not fragment_ids:
        return population_from_counts(fragment_ids, [], contract)
    counts = (
        ray.data.from_items([{"fragment_id": fragment_id} for fragment_id in fragment_ids])
        .map_batches(
            processing.count_fragments,  # type: ignore[arg-type]
            batch_size=_FRAGMENTS_PER_TASK,
            batch_format="pyarrow",
            fn_kwargs=_pinned_table(dataset, contract, config)
            | {"digest_column": contract.digest_column, "embedding_digest": contract.embedding.digest},
        )
        .take_all()
    )
    return population_from_counts(fragment_ids, counts, contract)


def population_from_counts(
    fragment_ids: tuple[int, ...], counts: Sequence[Mapping[str, Any]], contract: DedupContract
) -> Population:
    """Total ``processing.count_fragments`` rows, one per fragment of ``fragment_ids``.

    Raises:
        ValueError: If a successful embedding was produced under a different video-embed contract;
            vectors from two contracts would share one cosine space without a shared meaning.

    """
    foreign = sum(int(row["foreign_contract"]) for row in counts)
    if foreign:
        msg = (
            f"{foreign} successful {contract.embedding.vector_field} value(s) were produced under a different "
            "video-embed contract; rerun video-embed into a new field before deduplicating"
        )
        raise ValueError(msg)
    claimed = {int(row["fragment_id"]): int(row["claimed"]) for row in counts}
    return Population(
        fragment_ids=fragment_ids,
        fragment_claimed=tuple(claimed[fragment_id] for fragment_id in fragment_ids),
        clip_rows=sum(int(row["clip_rows"]) for row in counts),
        failed_rows=sum(int(row["failed"]) for row in counts),
    )


def start_ray(config: ResolvedVideoDedupConfig) -> None:
    """Start Ray with the storage environment for the clip table."""
    execution = config.execution
    ensure_ray_initialized(
        runtime_env_vars=s3_compatibility_env_vars(
            config.input.clips_lance_uri, storage_profile=execution.storage_profile
        )
    )
    configure_ray_data_progress(progress=execution.progress)


def _device_resources(device: Device) -> dict[str, Any]:
    """Reserve one whole GPU per fit or dedup task, in the Pixi environment holding torch and faiss."""
    if device == "cuda":
        return {"num_gpus": 1, "runtime_env": ray_data_gpu_runtime_env(_GPU_ENV_NAME)}
    return {"num_gpus": 0}


def fit(
    dataset: lance.LanceDataset,
    contract: DedupContract,
    config: ResolvedVideoDedupConfig,
    population: Population,
) -> clustering.Centroids:
    """Draw an exact-size fit sample with CPU tasks and train spherical e-means on it in one task.

    The population's per-fragment counts split the sample on the driver, so it holds exactly
    ``min(claimed clips, fit_sample_rows)`` clips and is never empty.
    """
    settings, execution = config.clustering, config.execution
    requested = clustering.cluster_count(population.claimed_rows, settings.mean_cluster_rows)
    allocation = clustering.allocate_sample(
        population.claimed_by_fragment(), sample_rows=settings.fit_sample_rows, seed=settings.seed
    )
    sample = ray.data.from_items(
        [{"fragment_id": fragment_id, "sample_rows": rows} for fragment_id, rows in allocation.items() if rows]
    ).map_batches(
        processing.sample_fragments,  # type: ignore[arg-type]
        batch_size=_FRAGMENTS_PER_TASK,
        batch_format="pyarrow",
        fn_kwargs=_pinned_table(dataset, contract, config)
        | {
            "vector_field": contract.embedding.vector_field,
            "dimension": contract.embedding.dimension,
            "seed": settings.seed,
        },
    )
    # Keyword-only arguments read better than positional ones here, but Ray's stubs cannot type them.
    task = cast("Any", ray.remote)(processing.fit_sample).options(num_cpus=1, **_device_resources(execution.device))
    centroids: clustering.Centroids = ray.get(
        task.remote(
            sample.to_arrow_refs(),
            clusters=requested,
            epochs=settings.epochs,
            seed=settings.seed,
            device=execution.device,
        )
    )
    logger.info(
        "video-dedup: fit {} centroid(s) ({} requested) on {} sampled clip(s) with the {} kernels; {} revived",
        len(centroids.vectors),
        requested,
        centroids.sample_rows,
        centroids.assignment_backend,
        centroids.revived,
    )
    if centroids.sample_rows < requested:
        logger.warning(
            "video-dedup: the fit sample holds {} clip(s), fewer than the {} cluster(s) requested; "
            "raise clustering.fit_sample_rows or clustering.mean_cluster_rows",
            centroids.sample_rows,
            requested,
        )
    elif centroids.sample_rows < clustering.MIN_POINTS_PER_CENTROID * len(centroids.vectors):
        logger.warning(
            "video-dedup: only {:.1f} sampled clip(s) per centroid; centroids fit on so few clips are noisy",
            centroids.sample_rows / len(centroids.vectors),
        )
    return centroids


def deduplicate(
    dataset: lance.LanceDataset,
    contract: DedupContract,
    config: ResolvedVideoDedupConfig,
    population: Population,
    centroids: clustering.Centroids | None,
) -> ray.data.Dataset:
    """Build the plan from the pinned table to one canonical result row per clip."""
    execution = config.execution
    dimension = contract.embedding.dimension
    id_field = contract.input_fields.field(ID_COLUMN)
    basis = centroids.vectors if centroids is not None else np.empty((0, dimension), dtype=np.float32)
    rows = ray.data.read_datasource(
        LanceFragmentDatasource(
            dataset,
            fragment_ids=population.fragment_ids,
            schema=processing.read_schema(contract),
            storage_profile=execution.storage_profile,
            batch_size=execution.lance_read_batch_size,
            id_column=ID_COLUMN,
        )
    )
    routed = rows.map_batches(
        processing.route_rows,  # type: ignore[arg-type]
        batch_format="pyarrow",
        fn_kwargs={
            "status_column": contract.status_column,
            "vector_field": contract.embedding.vector_field,
            "dimension": dimension,
            "schema": processing.routed_schema(dimension, id_field),
            "centroids": ray.put(basis),
        },
    )
    # At most one group per cluster plus one per fragment of unclaimed clips.
    groups = len(basis) + len(population.fragment_ids)
    partitions = min(groups, max(_MIN_GROUP_PARTITIONS, math.ceil(population.clip_rows / _GROUP_PARTITION_ROWS)))
    grouped = routed.groupby(processing.GROUP_KEY, num_partitions=max(1, partitions))
    return cast(
        "ray.data.Dataset",
        grouped.map_groups(
            processing.dedup_group,  # type: ignore[arg-type]
            fn_kwargs={
                "eps": config.dedup.eps,
                "device": execution.device,
                "result_schema": contract.spec.result_schema,
            },
            batch_format="pyarrow",
            **_device_resources(execution.device),
        ),
    )


def _count_results(results: ray.data.Dataset, contract: DedupContract) -> dict[str, int]:
    """Sum per-block result counts on the driver; one small row per block."""
    counts = results.map_batches(
        processing.verdict_counts,  # type: ignore[arg-type]
        batch_format="pyarrow",
        batch_size=None,
        fn_kwargs={"field_name": contract.field_name, "eps": contract.eps},
    ).take_all()
    return {name: sum(int(row[name]) for row in counts) for name in processing.COUNT_COLUMNS}


def run_config(config: ResolvedVideoDedupConfig) -> dict[str, object]:
    """Recompute every clip's dedup result and publish them all in one Lance update.

    The summary's ``phase_seconds`` leaves a phase that did not run null, and its
    ``processing_stats`` describe the dedup plan, or are null when the table holds
    no clips or Ray's statistics are unavailable.
    """
    timer = RunTimer(phases=_RUN_PHASES)
    contract = resolve_contract(config)
    bindings = publication.publication_bindings(config, contract)
    dataset = publication.register_field(bindings)
    start_ray(config)
    with timer.phase("count"):
        population = count_population(dataset, contract, config)
    summary: dict[str, object] = {
        "clips_lance_uri": config.input.clips_lance_uri,
        "read_version": int(dataset.version),
        "field": contract.field_name,
        "contract_digest": contract.digest,
        "eps": contract.eps,
        "clip_rows": population.clip_rows,
        "claimed_rows": population.claimed_rows,
        "pending_embedding_rows": population.pending_rows,
        "failed_embedding_rows": population.failed_rows,
    }
    if population.pending_rows:
        logger.warning(
            "video-dedup: {} clip(s) have no terminal {} yet; they stay NULL until a rerun after video-embed",
            population.pending_rows,
            contract.embedding.vector_field,
        )
    if not population.clip_rows:
        logger.info("video-dedup: {} holds no clips; nothing to publish", config.input.clips_lance_uri)
        return {
            **summary,
            "clips_lance_version": int(dataset.version),
            "duplicate_rows": 0,
            "clusters": 0,
            "phase_seconds": timer.seconds,
            "processing_stats": None,
        }

    centroids: clustering.Centroids | None = None
    if population.claimed_rows:
        with timer.phase("fit"):
            centroids = fit(dataset, contract, config, population)
    with timer.phase("dedup"):
        results = deduplicate(dataset, contract, config, population, centroids).materialize()
        counts = _count_results(results, contract)
    processing_stats = execution_stats(results)
    if counts["rows"] != population.clip_rows or counts["claimed"] != population.claimed_rows:
        msg = (
            f"video-dedup produced {counts['rows']} result(s) claiming {counts['claimed']} clip(s) for "
            f"{population.clip_rows} clip(s) with {population.claimed_rows} successful embedding(s)"
        )
        raise RuntimeError(msg)
    with timer.phase("publication"):
        fragment_ids = tuple(sorted(int(fragment_id) for fragment_id in results.unique("fragment_id")))
        published = publication.publish(
            results, dataset=dataset, bindings=bindings, contract=contract, fragment_ids=fragment_ids
        )
    summary |= {
        "clips_lance_version": int(published.version),
        "clusters": len(centroids.vectors) if centroids is not None else 0,
        "requested_clusters": centroids.requested if centroids is not None else 0,
        "fit_rows": centroids.sample_rows if centroids is not None else 0,
        "duplicate_rows": counts["duplicates"],
        "kept_rows": counts["claimed"] - counts["duplicates"],
        "duplicates_by_eps": {str(eps): counts[f"duplicates_at_{eps}"] for eps in EPS_LADDER},
        "phase_seconds": timer.seconds,
        "processing_stats": processing_stats,
    }
    logger.info("video-dedup: {}", json.dumps(summary, sort_keys=True))
    return summary
