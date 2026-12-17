# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint-caption enrichment bindings and source-bound terminal validation."""

from functools import partial

import lance
import pyarrow as pa

from cosmos_curator.next.enrichment.contracts import EnrichmentBindings, EnrichmentSpec
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig
from cosmos_curator.next.recipes.multimodal_multiview_caption.contracts import MultiViewContract
from cosmos_curator.next.recipes.multimodal_multiview_caption.episode_input import validate_multi_view_episode_input
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA


def resolve_runtime(config: ResolvedMultiviewCaptionConfig) -> MultiViewContract:
    """Resolve one statically multi-view contract without loading model assets."""
    return MultiViewContract.resolve(config)


def validate_readiness(
    dataset: lance.LanceDataset,
    *,
    config: ResolvedMultiviewCaptionConfig,
    runtime: MultiViewContract,
    check_unique_ids: bool = True,
) -> None:
    """Check the selected camera set and existing source-bound results."""
    validate_multi_view_episode_input(
        dataset,
        uri=config.input.episodes_lance_uri,
        camera_keys=tuple(camera.camera_key for camera in config.context.cameras),
        check_unique_ids=check_unique_ids,
    )
    if runtime.metadata_field_name in dataset.schema.names:
        for fragment in dataset.get_fragments():
            runtime.validate_fragment(fragment)


def _validate_batch(batch: pa.RecordBatch, *, runtime: MultiViewContract) -> None:
    for row in batch.to_pylist():
        metadata = row[runtime.metadata_field_name]
        runtime.validate_value(row[runtime.caption_field_name], metadata)
        if metadata["episode_id"] != row["episode_id"]:
            msg = "terminal caption episode_id differs from its canonical row"
            raise ValueError(msg)


def resolve_bindings(
    config: ResolvedMultiviewCaptionConfig, *, runtime: MultiViewContract | None = None
) -> EnrichmentBindings:
    """Bind the joint field pair to shared checkpointing and publication."""
    runtime = resolve_runtime(config) if runtime is None else runtime
    return EnrichmentBindings(
        uri=config.input.episodes_lance_uri,
        spec=EnrichmentSpec(
            id_column="episode_id",
            input_fields=EPISODE_SCHEMA,
            output_fields=runtime.fields,
            result_contract=runtime.identity_payload,
            validate_batch=partial(_validate_batch, runtime=runtime),
            validate_input=partial(validate_readiness, config=config, runtime=runtime, check_unique_ids=False),
            error_column=f"{runtime.metadata_field_name}.error_type",
        ),
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
    )
