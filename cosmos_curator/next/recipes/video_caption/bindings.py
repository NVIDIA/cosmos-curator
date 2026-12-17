# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caption bindings: clip readiness, the model's owned caption fields, and its result contract."""

from functools import partial

from cosmos_curator.next.enrichment.contracts import EnrichmentBindings, EnrichmentSpec
from cosmos_curator.next.recipes.video_caption.config import (
    EndpointCaptionModelConfig,
    ResolvedVideoCaptionConfig,
    VideoCaptionExecutionConfig,
)
from cosmos_curator.next.recipes.video_caption.contracts import (
    CaptionModelSpec,
    EndpointCaptionSpec,
    normalized_caption_contract,
    normalized_endpoint_caption_contract,
    resolve_endpoint_spec,
    resolve_model_spec,
    validate_endpoint_terminal_batch,
    validate_terminal_batch,
)
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA, validate_clip_readiness
from cosmos_curator.next.utils.identity import canonical_digest


def resolve_bindings(config: ResolvedVideoCaptionConfig) -> EnrichmentBindings:
    """Resolve one definition of the caption fields, recovery contract, and runtime settings."""
    spec: CaptionModelSpec | EndpointCaptionSpec
    if isinstance(config.model, EndpointCaptionModelConfig):
        spec = resolve_endpoint_spec(config.model)
        contract = normalized_endpoint_caption_contract(spec)
        validate_batch = partial(validate_endpoint_terminal_batch, spec=spec, digest=canonical_digest(contract))
    else:
        assert isinstance(config.execution, VideoCaptionExecutionConfig)
        spec = resolve_model_spec(config.model.name)
        contract = normalized_caption_contract(spec, max_model_len=config.execution.max_model_len)
        validate_batch = partial(validate_terminal_batch, spec=spec, digest=canonical_digest(contract))

    return EnrichmentBindings(
        uri=config.input.clips_lance_uri,
        spec=EnrichmentSpec(
            id_column="clip_id",
            input_fields=CLIP_SCHEMA,
            output_fields=spec.fields,
            result_contract=contract,
            validate_batch=validate_batch,
            validate_input=partial(validate_clip_readiness, check_unique_ids=False),
            error_column=f"{spec.metadata_field_name}.error_type",
        ),
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
    )
