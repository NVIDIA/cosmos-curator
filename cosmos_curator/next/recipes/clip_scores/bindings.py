# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind the configured score groups to one atomic enrichment field set."""

from functools import partial

import pyarrow as pa

from cosmos_curator.next.enrichment.contracts import EnrichmentBindings, EnrichmentSpec, owned_fields
from cosmos_curator.next.recipes.clip_scores.config import ResolvedClipScoresConfig
from cosmos_curator.next.recipes.clip_scores.contracts import (
    HOST_CONTRACT_VERSION,
    SCORE_TYPE,
    score_field_name,
    validate_terminal_batch,
)
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA, validate_clip_readiness
from cosmos_curator.next.utils.identity import canonical_digest


def scorer_contract_ids(config: ResolvedClipScoresConfig) -> dict[str, str]:
    """Return result identities keyed by persistent score column."""
    return {
        score_field_name(scorer.name): canonical_digest(
            {"host_version": HOST_CONTRACT_VERSION, "scorer": scorer.contract}
        )
        for scorer in config.scorers
    }


def resolve_bindings(config: ResolvedClipScoresConfig) -> EnrichmentBindings:
    """Declare which score columns this run owns and what makes their results reusable."""
    scorer_contracts = scorer_contract_ids(config)
    columns = tuple(scorer_contracts)
    # Only disjoint field sets can be added: a scorer already published as part
    # of another set must not silently change which columns share a commit.
    field_set = f"clip_scores_v1_{canonical_digest(columns)}"
    fields = owned_fields(
        pa.schema([pa.field(name, SCORE_TYPE) for name in columns]),
        owner=config.kind,
        field_set=field_set,
    )
    return EnrichmentBindings(
        uri=config.input.clips_lance_uri,
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
        spec=EnrichmentSpec(
            id_column="clip_id",
            input_fields=CLIP_SCHEMA,
            output_fields=fields,
            result_contract={"scorers": scorer_contracts},
            validate_batch=partial(validate_terminal_batch, contracts=scorer_contracts),
            validate_input=partial(validate_clip_readiness, check_unique_ids=False),
            error_column=f"{columns[0]}.error_type",
        ),
    )
