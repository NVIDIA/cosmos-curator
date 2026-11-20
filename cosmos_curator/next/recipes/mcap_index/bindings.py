# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCAP recipe bindings for shared append publication and recovery."""

from functools import partial

from cosmos_curator.next.append.contracts import AppendBindings, AppendSpec
from cosmos_curator.next.recipes.mcap_index.config import ResolvedMcapIndexConfig
from cosmos_curator.next.recipes.mcap_index.contracts import (
    INPUT_SCHEMA,
    RESULT_SCHEMA,
    expand_results,
    validate_results,
)
from cosmos_curator.next.utils.identity import canonical_digest


def resolve_bindings(config: ResolvedMcapIndexConfig) -> AppendBindings:
    """Bind one canonical file result to the shared checkpoint and publication lifecycle."""
    return AppendBindings(
        uri=config.output.manifest_lance_uri,
        spec=AppendSpec(
            owner=config.kind,
            id_column="source_id",
            input_fields=INPUT_SCHEMA,
            result_fields=RESULT_SCHEMA,
            output_fields=RESULT_SCHEMA,
            result_contract=config.result_contract,
            validate_batch=partial(validate_results, contract_id=canonical_digest(config.artifact_contract)),
            expand=expand_results,
            error_column="error_stage",
        ),
        staging_root=config.output.staging_uri,
        execution=config.execution,
    )
