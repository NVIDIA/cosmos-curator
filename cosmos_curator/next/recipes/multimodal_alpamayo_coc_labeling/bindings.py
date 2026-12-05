# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind owned nested event fields to shared enrichment publication."""

from functools import partial
from typing import Any

import pyarrow as pa

from cosmos_curator.next.enrichment.contracts import EnrichmentBindings, EnrichmentSpec, owned_fields
from cosmos_curator.next.recipes.multimodal_split.aligned_records import EPISODE_SCHEMA
from cosmos_curator.next.utils.identity import canonical_digest

from .config import ResolvedConfig
from .contracts import META_TYPE, OWNER, event_type, field_names, result_contract, validate_batch
from .labeling import resolve_prompt
from .preparation import validate_input


def resolve_runtime(config: ResolvedConfig) -> dict[str, Any]:
    """Resolve model settings and effective instructions at the driver boundary."""
    return {
        **config.runtime_dict(),
        "labeling_prompt": resolve_prompt(config.labeling.system_prompt) if config.labeling.mode == "custom" else None,
    }


def resolve_bindings(config: ResolvedConfig, *, runtime: dict[str, Any] | None = None) -> EnrichmentBindings:
    """Bind canonical episode input and owned CoC result fields to enrichment."""
    values = resolve_runtime(config) if runtime is None else runtime
    events, metadata = field_names(values)
    contract = result_contract(values)
    outputs = owned_fields(
        pa.schema(
            [
                pa.field(events, pa.large_list(pa.field("element", event_type(config.labeling.mode), nullable=False))),
                pa.field(metadata, META_TYPE),
            ]
        ),
        owner=OWNER,
        field_set=events,
    )
    return EnrichmentBindings(
        uri=config.input.episodes_lance_uri,
        spec=EnrichmentSpec(
            id_column="episode_id",
            input_fields=EPISODE_SCHEMA,
            output_fields=outputs,
            result_contract=contract,
            error_column=f"{metadata}.error_type",
            validate_batch=partial(
                validate_batch,
                events_field=events,
                meta_field=metadata,
                contract_digest=canonical_digest(contract),
                selection=values["inputs"]["selection"],
                component=contract["component"],
                model=contract["model"],
                labeling_mode=config.labeling.mode,
            ),
            validate_input=partial(validate_input, config=config, inputs=values["inputs"]),
        ),
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
    )
