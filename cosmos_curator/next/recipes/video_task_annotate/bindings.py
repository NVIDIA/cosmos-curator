# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind annotation results to the video-transcode clip table."""

from functools import partial

from cosmos_curator.next.enrichment.contracts import EnrichmentBindings, EnrichmentSpec
from cosmos_curator.next.recipes.video_task_annotate.config import ResolvedVideoTaskAnnotateConfig
from cosmos_curator.next.recipes.video_task_annotate.contracts import resolve_contract
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA, validate_clip_readiness


def resolve_bindings(config: ResolvedVideoTaskAnnotateConfig) -> EnrichmentBindings:
    """Resolve the fields, terminal validation, and staging settings for enrichment."""
    contract = resolve_contract(config)
    return EnrichmentBindings(
        uri=config.input.clips_lance_uri,
        spec=EnrichmentSpec(
            id_column="clip_id",
            input_fields=CLIP_SCHEMA,
            output_fields=contract.output_fields,
            result_contract=contract.result_contract,
            validate_batch=contract.validate_terminal_batch,
            validate_input=partial(validate_clip_readiness, check_unique_ids=False),
            error_column="task_annotation_metadata.error_type",
        ),
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
    )
