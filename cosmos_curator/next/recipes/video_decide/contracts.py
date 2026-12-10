# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decision fields, caption readiness, the result contract, and terminal values for ``video-decide``."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Final

import lance
import pyarrow as pa

from cosmos_curator.models.registry import RegisteredModel, resolve_registered_model
from cosmos_curator.next.enrichment.contracts import owned_fields
from cosmos_curator.next.inference.decision_questions import (
    DecisionQuestion,
    answers_type,
    ordered_questions,
    validate_answers,
)
from cosmos_curator.next.recipes.video_caption.contracts import CaptionModelSpec, resolve_model_spec
from cosmos_curator.next.recipes.video_decide.config import ResolvedVideoDecideConfig
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA
from cosmos_curator.next.utils.identity import canonical_digest

OWNER: Final = "video-decide"
DECISION_SCHEMA_VERSION: Final = 1
# Caption outcomes whose text is a clip's state. An error caption has no text.
EVIDENCE_STATUSES: Final = ("success", "truncated")
TERMINAL_STATUSES: Final = frozenset({"success", "error"})
CAPTION_UNAVAILABLE: Final = "CaptionUnavailable"
# The vLLM read strategy the pinned model answers through; see ``inference.decisions``.
READER: Final = "D3Strategy"
# Transient columns between the decision transform and the terminal rows.
ANSWERS_COLUMN: Final = "__decision_answers"
INPUT_TOKENS_COLUMN: Final = "__decision_input_tokens"

METADATA_TYPE: Final = pa.struct(
    [
        pa.field("decision_schema_version", pa.int32(), nullable=False),
        pa.field("contract_digest", pa.string(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("model_revision", pa.string(), nullable=False),
        pa.field("input_token_count", pa.int64()),
        pa.field("error_type", pa.string()),
        pa.field("error_message", pa.large_string()),
    ]
)


@dataclass(frozen=True, eq=False)
class DecisionContract:
    """One question set's evidence, pinned model, and owned output fields."""

    name: str
    questions: Mapping[str, DecisionQuestion]
    model: RegisteredModel
    caption: CaptionModelSpec

    @property
    def answers_field(self) -> str:
        """Name the struct holding every answer of a clip."""
        return f"decision_{self.name}"

    @property
    def metadata_field(self) -> str:
        """Name the struct holding a clip's terminal status and provenance."""
        return f"decision_{self.name}_metadata"

    @property
    def input_fields(self) -> pa.Schema:
        """Return the canonical clip schema and the caption field set the decisions read."""
        return pa.schema([*CLIP_SCHEMA, *self.caption.fields])

    @cached_property
    def output_fields(self) -> pa.Schema:
        """Return the owned answers and metadata fields, registered in one schema transaction."""
        return owned_fields(
            pa.schema([(self.answers_field, answers_type(self.questions)), (self.metadata_field, METADATA_TYPE)]),
            owner=OWNER,
            field_set=self.answers_field,
        )

    @cached_property
    def result_contract(self) -> dict[str, Any]:
        """Return every result-defining value in a JSON-compatible shape."""
        return {
            "decision_schema_version": DECISION_SCHEMA_VERSION,
            "model": {
                "key": self.model.key,
                "id": self.model.model_id,
                "revision": self.model.revision,
                "precision": self.model.precision,
            },
            "reader": {"api": "vllm structured decisions", "strategy": READER},
            "state": {
                "field": self.caption.caption_field_name,
                "value": "caption text, verbatim",
                "caption_statuses": list(EVIDENCE_STATUSES),
            },
            "questions": ordered_questions(self.questions),
            "fields": [{"name": field.name, "type": _type_contract(field.type)} for field in self.output_fields],
            "terminal_states": {
                "success": {"answers": "non_null", "error_type": "null", "error_message": "null"},
                "error": {"answers": "null", "error_type": "non_empty_string", "error_message": "non_empty_string"},
            },
        }

    @cached_property
    def digest(self) -> str:
        """Identify the result contract in every terminal row and in publication provenance."""
        return canonical_digest(self.result_contract)


def _type_contract(data_type: pa.DataType) -> object:
    """Describe a type structurally, so the digest does not depend on pyarrow's display text."""
    if pa.types.is_struct(data_type):
        return {
            "struct": [
                {"name": field.name, "type": _type_contract(field.type), "nullable": field.nullable}
                for field in data_type
            ]
        }
    if pa.types.is_fixed_size_list(data_type):
        return {"fixed_size_list": data_type.list_size, "values": _type_contract(data_type.value_type)}
    return str(data_type)


def resolve_contract(config: ResolvedVideoDecideConfig) -> DecisionContract:
    """Resolve the pinned model, the caption field set, and the question set of one config."""
    return DecisionContract(
        name=config.decisions.name,
        questions=dict(config.decisions.questions),
        model=resolve_registered_model(config.model.variant),
        caption=resolve_model_spec(config.input.caption_variant),
    )


def require_matching_fields(dataset: lance.LanceDataset, *, contract: DecisionContract) -> None:
    """Refuse a question set whose fields exist with another shape, naming the fix.

    Shared registration would also refuse, with a generic message; this one says
    that changed questions or options need a new ``decisions.name``.
    """
    for field in contract.output_fields:
        if field.name in dataset.schema.names and not field.equals(
            dataset.schema.field(field.name), check_metadata=True
        ):
            msg = (
                f"{field.name} already exists with another shape or owner; changed questions or options need a new "
                "decisions.name"
            )
            raise ValueError(msg)


def validate_caption_readiness(dataset: lance.LanceDataset, *, contract: DecisionContract) -> None:
    """Require a terminal caption for every clip, in one filtered count.

    Rows with a null clip ID are source outcomes, spans not yet transcoded, or
    terminal transcode-error spans; none has a clip that requires a caption.
    """
    pending = dataset.count_rows(filter=f"clip_id IS NOT NULL AND {contract.caption.metadata_field_name} IS NULL")
    if pending:
        msg = (
            f"{pending} clip(s) have no terminal {contract.caption.caption_field_name} caption; run video-caption "
            f"with model.variant={contract.caption.variant} on the whole table first"
        )
        raise ValueError(msg)


def terminal_row(  # noqa: PLR0913 -- each argument maps to a persisted terminal value
    row: Mapping[str, Any],
    *,
    contract: DecisionContract,
    answers: Mapping[str, Any] | None,
    input_tokens: int | None,
    error_type: str | None,
    error_message: str | None,
) -> dict[str, Any]:
    """Build one clip's staged terminal row."""
    return {
        "fragment_id": int(row["fragment_id"]),
        "row_offset": int(row["row_offset"]),
        "clip_id": str(row["clip_id"]),
        contract.answers_field: None if answers is None else dict(answers),
        contract.metadata_field: {
            "decision_schema_version": DECISION_SCHEMA_VERSION,
            "contract_digest": contract.digest,
            "status": "error" if error_type is not None else "success",
            "model_id": contract.model.model_id,
            "model_revision": contract.model.revision,
            "input_token_count": input_tokens,
            "error_type": error_type,
            "error_message": error_message,
        },
    }


def terminal_batch(batch: pa.Table, *, contract: DecisionContract, result_schema: pa.Schema) -> pa.Table:
    """Turn decided rows into terminal rows: answers for captioned clips, an error for the rest."""
    rows = []
    caption_field, caption_metadata = contract.caption.caption_field_name, contract.caption.metadata_field_name
    for row in batch.select(
        ["fragment_id", "row_offset", "clip_id", caption_field, caption_metadata, ANSWERS_COLUMN, INPUT_TOKENS_COLUMN]
    ).to_pylist():
        if row[caption_field] is not None:
            if row[ANSWERS_COLUMN] is None:
                msg = f"Clip {row['clip_id']} has a caption but no decision answers"
                raise ValueError(msg)
            rows.append(
                terminal_row(
                    row,
                    contract=contract,
                    answers=row[ANSWERS_COLUMN],
                    input_tokens=row[INPUT_TOKENS_COLUMN],
                    error_type=None,
                    error_message=None,
                )
            )
            continue
        caption = row[caption_metadata] or {}
        rows.append(
            terminal_row(
                row,
                contract=contract,
                answers=None,
                input_tokens=None,
                error_type=CAPTION_UNAVAILABLE,
                error_message=(
                    f"{caption_field} has status {caption.get('status')!r}: "
                    f"{caption.get('error_type')}: {caption.get('error_message')}"
                ),
            )
        )
    return pa.Table.from_pylist(rows, schema=result_schema)


def validate_terminal_value(answers: object, metadata: Mapping[str, Any] | None, *, contract: DecisionContract) -> None:
    """Validate one staged or published decision against the selected contract."""
    if metadata is None:
        msg = "terminal decision metadata must not be null"
        raise ValueError(msg)
    if metadata.get("contract_digest") != contract.digest:
        msg = (
            f"{contract.answers_field} holds decisions made under another question set or model; choose a new "
            "decisions.name for changed questions or a changed model"
        )
        raise ValueError(msg)
    expected = {
        "decision_schema_version": DECISION_SCHEMA_VERSION,
        "model_id": contract.model.model_id,
        "model_revision": contract.model.revision,
    }
    mismatched = [name for name, value in expected.items() if metadata.get(name) != value]
    if mismatched:
        msg = f"terminal decision metadata has incompatible value(s): {', '.join(mismatched)}"
        raise ValueError(msg)
    status = metadata.get("status")
    if status not in TERMINAL_STATUSES:
        msg = f"terminal decision metadata has unsupported status {status!r}"
        raise ValueError(msg)
    tokens = metadata.get("input_token_count")
    if tokens is not None and (not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0):
        msg = "terminal decision metadata input_token_count must be a non-negative integer or null"
        raise ValueError(msg)
    error_type, error_message = metadata.get("error_type"), metadata.get("error_message")
    if status == "error":
        if answers is not None or not error_type or not error_message:
            msg = "error decisions require null answers and a non-empty error_type and error_message"
            raise ValueError(msg)
        return
    if not isinstance(answers, Mapping) or error_type is not None or error_message is not None:
        msg = "successful decisions require answers and null error fields"
        raise ValueError(msg)
    validate_answers(contract.questions, answers)


def validate_terminal_batch(batch: pa.RecordBatch, *, contract: DecisionContract) -> None:
    """Validate every decision in the publisher's bounded batches against the selected contract."""
    answers = batch.column(contract.answers_field).to_pylist()
    for value, metadata in zip(answers, batch.column(contract.metadata_field).to_pylist(), strict=True):
        validate_terminal_value(value, metadata, contract=contract)
