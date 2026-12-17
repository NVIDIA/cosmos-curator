# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define the task annotation enrichment fields and validate their terminal values."""

import enum
from collections.abc import Mapping
from functools import cached_property
from types import MappingProxyType
from typing import Final, cast

import attrs
import lance
import pyarrow as pa

from cosmos_curator.models.registry import RegisteredModel, resolve_registered_model
from cosmos_curator.next.enrichment.contracts import FIELD_SET_METADATA, OWNER_METADATA, owned_fields
from cosmos_curator.next.inference.video_sampling import VideoSamplingConfig
from cosmos_curator.next.recipes.video_task_annotate.config import (
    ResolvedVideoTaskAnnotateConfig,
    VideoTaskAnnotateGenerationConfig,
)
from cosmos_curator.next.recipes.video_task_annotate.parser import PARSER_VERSION, BodyTypeCategory
from cosmos_curator.next.recipes.video_task_annotate.prompt import PROMPT_VERSION
from cosmos_curator.next.recipes.video_task_annotate.questions import DefectQuestion, answers_type
from cosmos_curator.next.utils.identity import canonical_digest

OWNER: Final = "video-task-annotate"
FIELD_SET: Final = "task_annotation"
# Bump when a stored field's meaning changes while its Arrow type, the prompt and the parser stay the same;
# the digest already moves with those.
TASK_ANNOTATION_SCHEMA_VERSION: Final = 1

REQUEST_ROLE: Final = "user"
VIDEO_CONTENT_TYPE: Final = "video_url"
TEXT_CONTENT_TYPE: Final = "text"
REQUEST_CONTENT_TYPES: Final = (VIDEO_CONTENT_TYPE, TEXT_CONTENT_TYPE)
MEDIA_TYPE: Final = "video/mp4"
VIDEO_ITEMS_PER_PROMPT: Final = 1
PREPARE_MULTIMODAL: Final = True
PREPARE_MULTIMODAL_CONTENT_FORMAT: Final = "string"
CHAT_TEMPLATE_KWARGS: Final[Mapping[str, object]] = MappingProxyType({})
DO_SAMPLE_FRAMES: Final = False


class AnnotationStatus(enum.StrEnum):
    """Name the terminal states of a single annotation request."""

    SUCCESS = "success"
    ERROR = "error"


METADATA_TYPE: Final = pa.struct(
    [
        pa.field("task_annotation_schema_version", pa.int32(), nullable=False),
        pa.field("contract_digest", pa.string(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("model_revision", pa.string(), nullable=False),
        pa.field("input_token_count", pa.int64()),
        pa.field("output_token_count", pa.int64()),
        pa.field("error_type", pa.string()),
        pa.field("error_message", pa.large_string()),
    ]
)


@attrs.frozen(eq=False)
class TaskAnnotationContract:
    """Bind a resolved model and annotation policy to one result version."""

    model: RegisteredModel
    questions: tuple[DefectQuestion, ...]
    video: VideoSamplingConfig
    generation: VideoTaskAnnotateGenerationConfig

    @cached_property
    def output_fields(self) -> pa.Schema:
        """Return the six nullable output fields registered as a single field set."""
        return owned_fields(
            pa.schema(
                [
                    ("task_name", pa.string()),
                    ("task_description", pa.large_string()),
                    ("subtask_name", pa.string()),
                    ("body_type_category", pa.string()),
                    ("defect_answers", answers_type(self.questions)),
                    ("task_annotation_metadata", METADATA_TYPE),
                ]
            ),
            owner=OWNER,
            field_set=FIELD_SET,
        )

    @cached_property
    def _annotation_fields(self) -> tuple[str, ...]:
        """Return the output fields an error row leaves null: every field except the metadata."""
        return tuple(name for name in self.output_fields.names if name != "task_annotation_metadata")

    @property
    def result_contract(self) -> dict[str, object]:
        """Return a fresh, JSON-compatible description of result-defining inputs."""
        return {
            "task_annotation_schema_version": TASK_ANNOTATION_SCHEMA_VERSION,
            "model": {
                "key": self.model.key,
                "id": self.model.model_id,
                "revision": self.model.revision,
                "precision": self.model.precision,
            },
            "prompt_version": PROMPT_VERSION,
            "parser_version": PARSER_VERSION,
            "questions": [
                {"id": question.id, "answer_key": question.answer_key, "text": question.text}
                for question in self.questions
            ],
            "request": {
                "role": REQUEST_ROLE,
                "content": list(REQUEST_CONTENT_TYPES),
                "media_type": MEDIA_TYPE,
                "video_items_per_prompt": VIDEO_ITEMS_PER_PROMPT,
                "prepare_multimodal": PREPARE_MULTIMODAL,
                "prepare_multimodal_content_format": PREPARE_MULTIMODAL_CONTENT_FORMAT,
                "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
            },
            "video": {
                "media_io_kwargs": self.video.media_io_kwargs(),
                "mm_processor_kwargs": self.video.mm_processor_kwargs(),
                "do_sample_frames": DO_SAMPLE_FRAMES,
            },
            "generation": {**self.generation.sampling_params(), "max_model_len": self.generation.max_model_len},
            "fields": [_field_contract(field) for field in self.output_fields],
            # Keep token_counts and terminal_states in sync with validate_terminal_value.
            "token_counts": {
                "input_token_count": {"type": "integer", "nullable": True, "minimum": 0},
                "output_token_count": {"type": "integer", "nullable": True, "minimum": 0},
            },
            "terminal_states": {
                AnnotationStatus.SUCCESS.value: {
                    "defect_answers": "non_null",
                    "body_type_category": [category.value for category in BodyTypeCategory],
                    "error_type": "null",
                    "error_message": "null",
                },
                AnnotationStatus.ERROR.value: {
                    **dict.fromkeys(self._annotation_fields, "null"),
                    "error_type": "non_empty_string",
                    "error_message": "non_empty_string",
                },
            },
        }

    @cached_property
    def digest(self) -> str:
        """Identify the result contract in terminal rows and publication provenance."""
        return canonical_digest(self.result_contract)

    def validate_terminal_batch(self, batch: pa.RecordBatch) -> None:
        """Validate terminal values in the publisher's bounded canonical batch."""
        for row in batch.select(self.output_fields.names).to_pylist():
            self.validate_terminal_value(row)

    def validate_terminal_value(self, row: Mapping[str, object]) -> None:
        """Require the selected contract and a consistent status on a canonical Arrow row."""
        metadata = cast("Mapping[str, object] | None", row.get("task_annotation_metadata"))
        if metadata is None:
            msg = "terminal task_annotation_metadata must not be null"
            raise ValueError(msg)
        self._require_selected_contract(metadata)
        status = metadata.get("status")
        if status not in AnnotationStatus:
            msg = f"terminal task_annotation_metadata has unsupported status {status!r}"
            raise ValueError(msg)
        _validate_token_counts(metadata)
        if status == AnnotationStatus.ERROR:
            if any(row.get(name) is not None for name in self._annotation_fields):
                msg = "error task annotations require null annotation values"
                raise ValueError(msg)
            if not metadata.get("error_type") or not metadata.get("error_message"):
                msg = "error task annotations require a non-empty error_type and error_message"
                raise ValueError(msg)
            return
        if row.get("defect_answers") is None:
            msg = "successful task annotations require non-null defect_answers"
            raise ValueError(msg)
        body_type_category = row.get("body_type_category")
        if body_type_category not in BodyTypeCategory:
            msg = f"successful task annotations require a supported body_type_category, got {body_type_category!r}"
            raise ValueError(msg)
        if metadata.get("error_type") is not None or metadata.get("error_message") is not None:
            msg = "successful task annotations require null error fields"
            raise ValueError(msg)

    def _require_selected_contract(self, metadata: Mapping[str, object]) -> None:
        """Refuse metadata written under another contract digest, schema version, or model."""
        # Registration checks field types and ownership, not the contract that populated them.
        if metadata.get("contract_digest") != self.digest:
            msg = (
                "task_annotation holds a different contract digest; drop_columns on the field set and rerun annotation"
            )
            raise ValueError(msg)
        expected = {
            "task_annotation_schema_version": TASK_ANNOTATION_SCHEMA_VERSION,
            "model_id": self.model.model_id,
            "model_revision": self.model.revision,
        }
        mismatched = [name for name, value in expected.items() if metadata.get(name) != value]
        if mismatched:
            msg = f"terminal task_annotation_metadata has incompatible value(s): {', '.join(mismatched)}"
            raise ValueError(msg)


def resolve_contract(config: ResolvedVideoTaskAnnotateConfig) -> TaskAnnotationContract:
    """Bind the registered checkpoint to the result settings from the config."""
    return TaskAnnotationContract(
        model=resolve_registered_model(config.model.variant),
        questions=config.questions,
        video=config.video,
        generation=config.generation,
    )


def require_matching_fields(dataset: lance.LanceDataset, *, contract: TaskAnnotationContract) -> None:
    """Name the drop-and-rerun remedy only for mismatches in annotation's own field set."""
    schema = dataset.schema
    incompatible = None
    for field in contract.output_fields:
        if field.name not in schema.names:
            continue
        existing = schema.field(field.name)
        metadata = existing.metadata or {}
        # Shared registration diagnoses foreign collisions; dropping the set can only help
        # when every existing field in it belongs to this annotation.
        if metadata.get(OWNER_METADATA) != OWNER.encode() or metadata.get(FIELD_SET_METADATA) != FIELD_SET.encode():
            return
        if incompatible is None and not field.equals(existing, check_metadata=True):
            incompatible = field.name
    if incompatible is not None:
        msg = (
            f"{incompatible} already exists with incompatible type, nullability or metadata; "
            f"drop_columns on the entire {FIELD_SET} field set and rerun annotation"
        )
        raise ValueError(msg)


def _validate_token_counts(metadata: Mapping[str, object]) -> None:
    for count_name in ("input_token_count", "output_token_count"):
        count = metadata.get(count_name)
        if count is not None and (not isinstance(count, int) or isinstance(count, bool) or count < 0):
            msg = f"terminal task_annotation_metadata {count_name} must be a non-negative integer or null"
            raise ValueError(msg)


def _field_contract(field: pa.Field) -> dict[str, object]:
    data_type = field.type
    shape = (
        {"struct": [_field_contract(child) for child in data_type]} if pa.types.is_struct(data_type) else str(data_type)
    )
    return {"name": field.name, "type": shape, "nullable": field.nullable}
