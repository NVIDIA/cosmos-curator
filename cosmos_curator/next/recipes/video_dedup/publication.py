# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register the dedup column and publish every fragment's results in one atomic Lance update.

A dedup verdict depends on every clip it was compared with, so each run recomputes the whole column
and writes every row that has a ``clip_id``: claimed clips get results and the rest NULL. That is
the shared enrichment publisher's contract for whole fragments, so this module reuses its
preparation and commit primitives (``enrichment.commit`` and ``prepare_selected_fragments``) but
not its pending selection, Ray checkpoints, or recovery workspace: a run selects every fragment, and
a failed run is rerun from the start. Workers validate exact per-fragment coverage and every result
before preparing column files; the commit verifies the inputs are unchanged, rebuilds fragments that
a concurrent writer of other columns made stale, and resolves an ambiguous commit response through
the run's receipt.
"""

import uuid
from functools import partial

import lance
import ray

from cosmos_curator.next.core.lance_transactions import CONTRACT_DIGEST_KEY, KIND_KEY
from cosmos_curator.next.enrichment import commit, inputs
from cosmos_curator.next.enrichment.commit import PreparedFragment
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.enrichment.execution import FIELD_KEY, prepare_selected_fragments
from cosmos_curator.next.recipes.video_dedup.config import ResolvedVideoDedupConfig
from cosmos_curator.next.recipes.video_dedup.contracts import OWNER, DedupContract


def publication_bindings(config: ResolvedVideoDedupConfig, contract: DedupContract) -> EnrichmentBindings:
    """Bind the dedup column to the clip table and publication settings.

    ``staging_root`` stays empty: the shared preparation and commit never read it, and this
    recipe stages nothing because it has no recovery workspace.
    """
    execution = config.execution
    return EnrichmentBindings(
        uri=config.input.clips_lance_uri,
        spec=contract.spec,
        staging_root="",
        execution=EnrichmentExecutionConfig(
            storage_profile=execution.storage_profile,
            lance_read_batch_size=execution.lance_read_batch_size,
            publication_memory_gib=execution.publication_memory_gib,
            commit_attempts=execution.commit_attempts,
            progress=execution.progress,
        ),
    )


def register_field(bindings: EnrichmentBindings) -> lance.LanceDataset:
    """Validate video-embed's fields and add the nullable dedup column if absent; return the pinned table.

    Adding the column is a metadata-only schema commit, separate from the result commit; readers
    see NULL until a run publishes.
    """
    return inputs.register_fields(bindings)


def publish(
    results: ray.data.Dataset,
    *,
    dataset: lance.LanceDataset,
    bindings: EnrichmentBindings,
    contract: DedupContract,
    fragment_ids: tuple[int, ...],
) -> lance.LanceDataset:
    """Commit every listed fragment's results in one ``Update`` recording the recipe and its contract digest.

    ``results`` must be materialized: a descriptor made stale by a concurrent writer is rebuilt
    from it against the latest version, without repeating the deduplication. The commit runs
    under a receipt unique to this run.
    """

    def prepare(version: int, selected: tuple[int, ...]) -> list[PreparedFragment]:
        return prepare_selected_fragments(
            results,
            selected=selected,
            prepare_fragment=partial(commit.prepare_fragment, bindings=bindings, version=version),
            memory_bytes=int(bindings.execution.publication_memory_gib * 1024**3),
        )

    return commit.commit_fragments(
        prepare,
        dataset=dataset,
        bindings=bindings,
        selected=fragment_ids,
        receipt=uuid.uuid4().hex,
        transaction_properties={
            KIND_KEY: OWNER,
            FIELD_KEY: contract.field_name,
            CONTRACT_DIGEST_KEY: contract.digest,
        },
    )
