# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caption identity, request settings, and pinned-input validation for shared enrichment."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from importlib.resources import files
from typing import Any, NamedTuple, cast

import lance
import pyarrow as pa
import yaml
from lance.fragment import LanceFragment

from cosmos_curator.next.enrichment.contracts import EnrichmentBindings, EnrichmentSpec
from cosmos_curator.next.recipes.multimodal_alignment import seconds_to_ns
from cosmos_curator.next.recipes.multimodal_caption.camera_context import prepare_camera_context_batch
from cosmos_curator.next.recipes.multimodal_caption.config import EgoContextConfig, ResolvedMultimodalCaptionConfig
from cosmos_curator.next.recipes.multimodal_caption.contracts import (
    EGO_DECODER_MAPPING_DIGEST,
    CaptionContextDefinition,
    CaptionInputProfile,
    EgoContextIdentity,
    build_terminal_result_row,
    caption_inference_bindings,
    normalized_caption_contract,
    resolve_context_definition,
    resolve_ego_identity,
    resolve_model,
    resolve_prompt_template,
    result_field_names,
    result_fields,
    validate_terminal_row,
    validate_terminal_value,
)
from cosmos_curator.next.recipes.multimodal_caption.ego_context import EgoTrajectoryContextPolicy
from cosmos_curator.next.recipes.multimodal_caption.ego_context_adapter import append_ego_context_batch
from cosmos_curator.next.recipes.multimodal_caption.episode_input import (
    EGO_EPISODE_SOURCE_COLUMNS,
    EGO_EPISODE_STAGED_BINDING_COLUMNS,
    EPISODE_SOURCE_COLUMNS,
    EPISODE_STAGED_BINDING_COLUMNS,
    project_episode_camera,
    project_episode_camera_and_ego,
    validate_complete_fragment,
    validate_ego_episode_input,
    validate_episode_input,
)
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.recipes.video_caption.contracts import CaptionInferenceBindings
from cosmos_curator.next.recipes.video_caption.inference import ContextStage, MediaColumns, TerminalRowBuilder
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.sensors.clock_config import build_clock_mappings
from cosmos_curator.sensors.decoders.ego_trajectory import DecodedEgoTrajectorySample
from cosmos_curator.sensors.decoders.protobuf_mapper import ProtobufRowMapper

_EGO_MAPPING_RESOURCE = "foxglove_pose_in_frame_egotrajectory_mapping.yaml"


@dataclass(frozen=True)
class CaptionRuntime:
    """Resolved recipe values consumed by validation and processing."""

    source_columns: tuple[str, ...]
    project_batch: Callable[[pa.Table], pa.Table]
    identity_columns: tuple[str, ...]
    fields: pa.Schema
    contract: dict[str, Any]
    build_terminal_row: TerminalRowBuilder
    validate_terminal_value: Callable[[object, dict[str, Any] | None], None]
    validate_staged_row: Callable[[dict[str, Any]], None]
    validate_complete_fragment: Callable[[LanceFragment], None]
    prompt_template: str
    inference: CaptionInferenceBindings
    context_stage: ContextStage | None
    carried_result_columns: tuple[str, ...]
    ego: EgoContextIdentity | None

    @property
    def media(self) -> MediaColumns:
        """Name the selected camera media columns."""
        return MediaColumns(uri="media_location", size="media_size_bytes", sha256="media_sha256")

    @property
    def caption_field_name(self) -> str:
        """Return the owned caption column."""
        return cast("str", self.fields.names[0])

    @property
    def metadata_field_name(self) -> str:
        """Return the owned metadata column."""
        return cast("str", self.fields.names[1])


class _CaptionInputRuntime(NamedTuple):
    """Selected input projection and context preparation for one caption profile."""

    source_columns: tuple[str, ...]
    project_batch: Callable[[pa.Table], pa.Table]
    identity_columns: tuple[str, ...]
    context_stage: ContextStage | None
    carried_result_columns: tuple[str, ...]


def _load_ego_mapping(config: EgoContextConfig | None = None) -> dict[str, Any]:
    """Load the sensorlib mapping and bind its exact fields to caption result identity."""
    if config is not None:
        mapping = config.resolved_mapping()
        ProtobufRowMapper(mapping, target_cls=DecodedEgoTrajectorySample)
        return mapping
    resource = files("cosmos_curator.sensors").joinpath("examples", _EGO_MAPPING_RESOURCE)
    loaded = yaml.safe_load(resource.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        msg = "EgoTrajectory decoder mapping must contain a top-level mapping"
        raise TypeError(msg)
    mapping = cast("dict[str, Any]", loaded)
    fields_mapping = mapping.get("fields")
    if not isinstance(fields_mapping, Mapping):
        msg = "EgoTrajectory decoder mapping must define fields"
        raise TypeError(msg)
    if fields_mapping.get("sensor_timestamp_ns") != {"from": "timestamp", "type": "protobuf_timestamp"}:
        msg = "EgoTrajectory sensor_timestamp_ns must map the embedded protobuf timestamp"
        raise ValueError(msg)
    if "align_timestamp_ns" in fields_mapping:
        msg = "EgoTrajectory alignment must be assigned by sampling, not mapped from the MCAP envelope"
        raise ValueError(msg)
    if fields_mapping.get("pose_valid") != {"default": True}:
        msg = "EgoTrajectory pose_valid must be exactly default: true"
        raise ValueError(msg)
    ProtobufRowMapper(mapping, target_cls=DecodedEgoTrajectorySample)
    digest = canonical_digest(mapping)
    if digest != EGO_DECODER_MAPPING_DIGEST:
        msg = f"EgoTrajectory decoder mapping digest mismatch: {digest}"
        raise ValueError(msg)
    return mapping


def _resolve_selected_context(
    config: ResolvedMultimodalCaptionConfig,
    *,
    mapping: dict[str, Any] | None,
) -> tuple[CaptionContextDefinition, EgoContextIdentity | None, str]:
    """Resolve context, configured Ego source, and one exact unrendered prompt."""
    definition = resolve_context_definition(config.context.variant)
    ego_config = getattr(config.context, "ego", None)
    if definition.input_profile is CaptionInputProfile.EGO_TRAJECTORY and mapping is None:
        msg = "Ego context resolution requires a decoder mapping"
        raise ValueError(msg)
    ego = (
        None
        if ego_config is None
        else resolve_ego_identity(
            definition,
            sensor_key=ego_config.sensor_key,
            topic=ego_config.topic,
            frame=ego_config.frame,
            clock=ego_config.clock,
            max_delta_ns=seconds_to_ns(ego_config.max_delta_s),
            pose_convention=getattr(ego_config, "pose_convention", None),
            schema_name=ego_config.expected_schema_name,
            decoder_mapping_digest=canonical_digest(mapping),
        )
    )
    prompt = config.inference.prompt
    prompt_template = resolve_prompt_template(
        definition,
        mode=prompt.mode,
        custom_template=getattr(prompt, "template", None),
    )
    return definition, ego, prompt_template


def _resolve_input_runtime(  # noqa: PLR0913 -- resolved context, camera, and clock configuration.
    definition: CaptionContextDefinition,
    ego: EgoContextIdentity | None,
    *,
    camera_key: str,
    prompt_template: str,
    mapping: dict[str, Any] | None,
    config: ResolvedMultimodalCaptionConfig,
    video_fps: float = 2.0,
) -> _CaptionInputRuntime:
    """Build physical input bindings from the selected context capability."""
    mappings = build_clock_mappings(config.clock_mappings)
    selected_ego = getattr(config.context, "ego", None)
    ego_mapping_name = None if selected_ego is None else selected_ego.clock_mapping
    camera_mapping = (
        None if config.context.camera_clock_mapping is None else mappings[config.context.camera_clock_mapping]
    )
    camera_stage = partial(
        prepare_camera_context_batch,
        camera_key=camera_key,
        video_fps=video_fps,
        clock_mapping=camera_mapping,
        max_delta_ns=seconds_to_ns(config.context.camera_max_delta_s),
    )
    if definition.input_profile is CaptionInputProfile.CAMERA:
        return _CaptionInputRuntime(
            source_columns=EPISODE_SOURCE_COLUMNS,
            project_batch=partial(project_episode_camera, camera_key=camera_key),
            identity_columns=EPISODE_STAGED_BINDING_COLUMNS,
            context_stage=camera_stage,
            carried_result_columns=(),
        )
    build_context = definition.ego_builder
    if ego is None or build_context is None or mapping is None:
        msg = "Ego context resolution did not produce its source, builder, and mapping"
        raise RuntimeError(msg)
    policy = EgoTrajectoryContextPolicy(
        clock=ego.clock,
        representation_version=ego.representation_version,
        cadence_period_ns=ego.cadence_period_ns,
        max_delta_ns=ego.max_delta_ns,
    )
    return _CaptionInputRuntime(
        source_columns=EGO_EPISODE_SOURCE_COLUMNS,
        project_batch=partial(
            project_episode_camera_and_ego,
            camera_key=camera_key,
            ego_sensor_key=ego.sensor_key,
            max_episode_duration_ns=ego.max_episode_duration_ns,
        ),
        identity_columns=EGO_EPISODE_STAGED_BINDING_COLUMNS,
        context_stage=partial(
            camera_stage,
            ego_stage=partial(
                append_ego_context_batch,
                schema_name=ego.schema_name,
                protobuf_mapping=mapping,
                topic=ego.topic,
                frame=ego.frame,
                policy=policy,
                prompt_template=prompt_template,
                build_context=build_context,
                clock_mapping=None if ego_mapping_name is None else mappings[ego_mapping_name],
                source_clock=ego.clock,
            ),
        ),
        carried_result_columns=("context_digest",),
    )


def resolve_runtime(config: ResolvedMultimodalCaptionConfig) -> CaptionRuntime:
    """Resolve the unchanged caption request and result identity."""
    mapping = (
        _load_ego_mapping(getattr(config.context, "ego", None))
        if getattr(config.context, "ego", None) is not None
        else None
    )
    definition, ego, prompt_template = _resolve_selected_context(config, mapping=mapping)
    model = resolve_model(config.model.variant)
    camera_key = config.context.camera_key
    result_key = config.effective_result_key
    _caption_field, metadata_field = result_field_names(definition.variant, result_key, model.key)
    clocks = {
        "mappings": {name: spec.model_dump(mode="json") for name, spec in config.clock_mappings.items()},
        "camera_mapping": config.context.camera_clock_mapping,
        "ego_mapping": getattr(getattr(config.context, "ego", None), "clock_mapping", None),
    }
    contract = normalized_caption_contract(
        model,
        camera_key,
        definition,
        ego,
        prompt_template,
        result_key,
        clock_config=clocks,
        camera_max_delta_ns=seconds_to_ns(config.context.camera_max_delta_s),
    )
    digest = canonical_digest(contract)
    input_runtime = _resolve_input_runtime(
        definition,
        ego,
        camera_key=camera_key,
        prompt_template=prompt_template,
        mapping=mapping,
        config=config,
        video_fps=caption_inference_bindings(model.key).video_fps,
    )
    return CaptionRuntime(
        source_columns=input_runtime.source_columns,
        project_batch=input_runtime.project_batch,
        identity_columns=input_runtime.identity_columns,
        ego=ego,
        fields=result_fields(definition.variant, result_key, model.key, ego=ego, digest=digest),
        contract=contract,
        build_terminal_row=partial(
            build_terminal_result_row,
            model=model,
            definition=definition,
            ego=ego,
            prompt_template=prompt_template,
            result_key=result_key,
            digest=digest,
        ),
        validate_terminal_value=partial(
            validate_terminal_value,
            model=model,
            camera_key=camera_key,
            definition=definition,
            ego=ego,
            prompt_template=prompt_template,
            result_key=result_key,
            digest=digest,
        ),
        validate_staged_row=partial(
            validate_terminal_row,
            model=model,
            camera_key=camera_key,
            definition=definition,
            ego=ego,
            prompt_template=prompt_template,
            result_key=result_key,
            digest=digest,
        ),
        carried_result_columns=input_runtime.carried_result_columns,
        validate_complete_fragment=partial(
            validate_complete_fragment,
            camera_key=camera_key,
            metadata_field_name=metadata_field,
            ego_sensor_key=None if ego is None else ego.sensor_key,
        ),
        prompt_template=prompt_template,
        inference=caption_inference_bindings(model.key),
        context_stage=input_runtime.context_stage,
    )


def _validate_batch(batch: pa.RecordBatch, *, runtime: CaptionRuntime) -> None:
    for row in batch.to_pylist():
        metadata = row[runtime.metadata_field_name]
        runtime.validate_terminal_value(row[runtime.caption_field_name], metadata)
        if metadata["episode_id"] != row["episode_id"]:
            msg = "terminal caption episode_id differs from its canonical row"
            raise ValueError(msg)


def _validate_input(dataset: lance.LanceDataset, *, runtime: CaptionRuntime) -> None:
    validator = runtime.validate_complete_fragment
    # Domain readiness and published bindings are checked against the same pinned snapshot.
    for fragment in dataset.get_fragments():
        validator(fragment)


def validate_readiness(
    dataset: lance.LanceDataset,
    *,
    config: ResolvedMultimodalCaptionConfig,
    runtime: CaptionRuntime,
    check_unique_ids: bool = True,
) -> None:
    """Validate readiness and published source bindings on the pinned input."""
    ego = runtime.ego
    if ego is not None:
        validate_ego_episode_input(
            dataset,
            uri=config.input.episodes_lance_uri,
            camera_key=config.context.camera_key,
            sensor_key=ego.sensor_key,
            max_episode_duration_ns=ego.max_episode_duration_ns,
            check_unique_ids=check_unique_ids,
        )
    else:
        validate_episode_input(
            dataset,
            uri=config.input.episodes_lance_uri,
            camera_key=config.context.camera_key,
            check_unique_ids=check_unique_ids,
        )
    if runtime.metadata_field_name in dataset.schema.names:
        _validate_input(dataset, runtime=runtime)


def resolve_bindings(
    config: ResolvedMultimodalCaptionConfig, *, runtime: CaptionRuntime | None = None
) -> EnrichmentBindings:
    """Declare the existing caption pair without changing its contract or metadata."""
    runtime = resolve_runtime(config) if runtime is None else runtime
    return EnrichmentBindings(
        uri=config.input.episodes_lance_uri,
        spec=EnrichmentSpec(
            id_column="episode_id",
            input_fields=EPISODE_SCHEMA,
            output_fields=runtime.fields,
            result_contract=runtime.contract,
            validate_batch=partial(_validate_batch, runtime=runtime),
            validate_input=partial(validate_readiness, config=config, runtime=runtime, check_unique_ids=False),
            error_column=f"{runtime.metadata_field_name}.error_type",
        ),
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
    )
