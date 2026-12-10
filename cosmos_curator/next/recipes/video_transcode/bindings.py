# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transcode bindings: span input, the owned clip fields, and the encoding result contract."""

from functools import partial

from cosmos_curator.next.enrichment.contracts import EnrichmentBindings, EnrichmentSpec
from cosmos_curator.next.recipes.video_cut.contracts import SPAN_SCHEMA
from cosmos_curator.next.recipes.video_transcode.config import ResolvedVideoTranscodeConfig
from cosmos_curator.next.recipes.video_transcode.contracts import (
    CLIP_FIELDS,
    validate_terminal_batch,
)


def resolve_bindings(config: ResolvedVideoTranscodeConfig) -> EnrichmentBindings:
    """Resolve one definition of the clip fields, recovery contract, and runtime settings."""
    contract_id = config.transcode.contract_id
    media_root = config.input.media_root
    return EnrichmentBindings(
        uri=config.input.spans_lance_uri,
        spec=EnrichmentSpec(
            id_column="span_id",
            input_fields=SPAN_SCHEMA,
            output_fields=CLIP_FIELDS,
            # The workspace manifest also fingerprints result_schema, so field additions invalidate
            # staged rows and publication receipts without changing clip identity.
            result_contract={"transcode_contract_id": contract_id, "media_root": media_root},
            validate_batch=partial(validate_terminal_batch, contract_id=contract_id, media_root=media_root),
            # Shared run summaries count supported transcode-error rows as terminal errors.
            error_column="transcode_error_type",
        ),
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
    )
