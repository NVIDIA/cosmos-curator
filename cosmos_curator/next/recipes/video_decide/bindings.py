# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decision bindings: caption readiness, the question set's owned fields, and its result contract."""

from functools import partial

from cosmos_curator.next.enrichment.contracts import EnrichmentBindings, EnrichmentSpec
from cosmos_curator.next.recipes.video_decide.config import ResolvedVideoDecideConfig
from cosmos_curator.next.recipes.video_decide.contracts import (
    resolve_contract,
    validate_caption_readiness,
    validate_terminal_batch,
)


def resolve_bindings(config: ResolvedVideoDecideConfig) -> EnrichmentBindings:
    """Resolve one definition of the decision fields, recovery contract, and runtime settings."""
    contract = resolve_contract(config)
    return EnrichmentBindings(
        uri=config.input.clips_lance_uri,
        spec=EnrichmentSpec(
            id_column="clip_id",
            input_fields=contract.input_fields,
            output_fields=contract.output_fields,
            result_contract=contract.result_contract,
            validate_batch=partial(validate_terminal_batch, contract=contract),
            validate_input=partial(validate_caption_readiness, contract=contract),
            error_column=f"{contract.metadata_field}.error_type",
        ),
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
    )
