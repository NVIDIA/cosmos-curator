# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decision fields, caption readiness, terminal rows, and their validation."""

from typing import Any

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment.contracts import FIELD_SET_METADATA, OWNER_METADATA
from cosmos_curator.next.inference.decision_questions import answers_type
from cosmos_curator.next.recipes.video_caption.contracts import resolve_model_spec
from cosmos_curator.next.recipes.video_decide.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_decide.config import ResolvedVideoDecideConfig
from cosmos_curator.next.recipes.video_decide.contracts import (
    ANSWERS_COLUMN,
    CAPTION_UNAVAILABLE,
    INPUT_TOKENS_COLUMN,
    METADATA_TYPE,
    DecisionContract,
    require_matching_fields,
    resolve_contract,
    terminal_batch,
    validate_caption_readiness,
    validate_terminal_batch,
    validate_terminal_value,
)
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA
from tests.cosmos_curator.next.recipes.video_decide.conftest import (
    CAPTIONS,
    answers_for,
    captioned_clip_rows,
    decided_row,
    write_captioned_clips,
)


def test_owned_fields_are_one_field_set_per_question_set(contract: DecisionContract) -> None:
    """Answers and metadata register together under the question set's name."""
    fields = contract.output_fields
    assert fields.names == ["decision_scene_v1", "decision_scene_v1_metadata"]
    assert fields.field("decision_scene_v1").type == answers_type(contract.questions)
    assert fields.field("decision_scene_v1_metadata").type == METADATA_TYPE
    for field in fields:
        assert field.nullable
        assert field.metadata[OWNER_METADATA] == b"video-decide"
        assert field.metadata[FIELD_SET_METADATA] == b"decision_scene_v1"


def test_inputs_are_the_clip_table_and_the_caption_field_set(contract: DecisionContract) -> None:
    """The decisions require captioned video-transcode clips."""
    caption = resolve_model_spec("qwen3_8_27b_fp8")
    assert contract.input_fields == pa.schema([*CLIP_SCHEMA, *caption.fields])


def test_the_contract_changes_with_questions_and_captions(config: ResolvedVideoDecideConfig) -> None:
    """Rewording a question or choosing another caption variant changes the digest."""
    baseline = resolve_contract(config).digest
    reworded = config.model_copy(
        update={
            "decisions": config.decisions.model_copy(
                update={"questions": {**config.decisions.questions, "night": config.decisions.questions["weather"]}}
            )
        }
    )
    other_caption = config.model_copy(
        update={"input": config.input.model_copy(update={"caption_variant": "qwen3_8_27b"})}
    )
    assert resolve_contract(reworded).digest != baseline
    assert resolve_contract(other_caption).digest != baseline
    assert resolve_contract(config).digest == baseline


def test_the_contract_records_option_order(config: ResolvedVideoDecideConfig) -> None:
    """d3 labels options in order, so reordering a choice's options is a different contract."""
    weather = config.decisions.questions["weather"]
    reordered = weather.model_copy(update={"criteria": dict(reversed(list(weather.criteria.items())))})
    changed = config.model_copy(
        update={
            "decisions": config.decisions.model_copy(
                update={"questions": {**config.decisions.questions, "weather": reordered}}
            )
        }
    )
    assert resolve_contract(changed).digest != resolve_contract(config).digest
    contract = resolve_contract(config).result_contract
    assert contract["reader"] == {"api": "vllm structured decisions", "strategy": "D3Strategy"}
    assert contract["fields"][0]["type"]["struct"][0] == {"name": "night", "type": "double", "nullable": True}


def test_fields_registered_for_another_question_set_name_the_fix(config: ResolvedVideoDecideConfig) -> None:
    """Changed options under the same name stop the run with the fix, before shared registration's generic error."""
    write_captioned_clips(config)
    resolve_bindings(config)
    from cosmos_curator.next.enrichment import inputs  # noqa: PLC0415

    dataset = inputs.register_fields(resolve_bindings(config))
    require_matching_fields(dataset, contract=resolve_contract(config))
    weather = config.decisions.questions["weather"]
    fewer_options = weather.model_copy(update={"criteria": {"clear": None, "rain": None}})
    changed = config.model_copy(
        update={
            "decisions": config.decisions.model_copy(
                update={"questions": {**config.decisions.questions, "weather": fewer_options}}
            )
        }
    )
    with pytest.raises(ValueError, match=r"need a new decisions\.name"):
        require_matching_fields(dataset, contract=resolve_contract(changed))


def resolve_bindings_schema(config: ResolvedVideoDecideConfig) -> pa.Schema:
    """Return the staged result schema the recipe's bindings derive."""
    return resolve_bindings(config).spec.result_schema


def decided_batch(contract: DecisionContract, rows: list[dict[str, Any]]) -> pa.Table:
    """Return read rows plus the decision transform's two columns."""
    caption, metadata = contract.caption.caption_field_name, contract.caption.metadata_field_name
    for index, row in enumerate(rows):
        row.update(fragment_id=0, row_offset=index)
    return pa.table(
        {
            "fragment_id": [row["fragment_id"] for row in rows],
            "row_offset": [row["row_offset"] for row in rows],
            "clip_id": [row["clip_id"] for row in rows],
            caption: [row[caption] for row in rows],
            metadata: pa.array([row[metadata] for row in rows], type=contract.caption.fields.field(metadata).type),
            ANSWERS_COLUMN: pa.array(
                [None if row[caption] is None else answers_for(row[caption]) for row in rows],
                type=answers_type(contract.questions),
            ),
            INPUT_TOKENS_COLUMN: pa.array([None if row[caption] is None else 30 for row in rows], type=pa.int64()),
        }
    )


def test_terminal_batch_answers_captioned_clips_and_reports_failed_captions(
    config: ResolvedVideoDecideConfig, contract: DecisionContract
) -> None:
    """A failed caption becomes a terminal error that names the caption's own failure."""
    schema = resolve_bindings_schema(config)
    rows = terminal_batch(
        decided_batch(contract, captioned_clip_rows(config, CAPTIONS)), contract=contract, result_schema=schema
    ).to_pylist()
    answered = [row for row in rows if row["decision_scene_v1"] is not None]
    assert [row["decision_scene_v1"] for row in answered] == [
        answers_for(caption) for caption in CAPTIONS if caption is not None
    ]
    assert {row["decision_scene_v1_metadata"]["input_token_count"] for row in answered} == {30}
    (failed,) = [row for row in rows if row["decision_scene_v1"] is None]
    metadata = failed["decision_scene_v1_metadata"]
    assert metadata["status"] == "error"
    assert metadata["error_type"] == CAPTION_UNAVAILABLE
    assert "ItemMediaError: MP4: truncated" in metadata["error_message"]
    validate_terminal_batch(pa.Table.from_pylist(rows, schema=schema).to_batches()[0], contract=contract)


def test_terminal_batch_rejects_a_captioned_clip_without_answers(
    config: ResolvedVideoDecideConfig, contract: DecisionContract
) -> None:
    """Missing answers for a clip with a caption are a defect, not a row value."""
    batch = decided_batch(contract, captioned_clip_rows(config, ["A dog runs."]))
    batch = batch.set_column(
        batch.schema.get_field_index(ANSWERS_COLUMN),
        ANSWERS_COLUMN,
        pa.nulls(1, type=answers_type(contract.questions)),
    )
    with pytest.raises(ValueError, match="no decision answers"):
        terminal_batch(batch, contract=contract, result_schema=resolve_bindings_schema(config))


def test_validation_rejects_values_outside_the_contract(contract: DecisionContract) -> None:
    """Another question set's decisions, mixed outcomes, and malformed answers are rejected."""
    success = decided_row(
        {"fragment_id": 0, "row_offset": 0, "clip_id": "c", contract.caption.caption_field_name: "rain"}, contract
    )
    answers, metadata = success["decision_scene_v1"], success["decision_scene_v1_metadata"]
    validate_terminal_value(answers, metadata, contract=contract)
    error_metadata = decided_row(
        {"fragment_id": 0, "row_offset": 0, "clip_id": "c", contract.caption.caption_field_name: None}, contract
    )["decision_scene_v1_metadata"]
    validate_terminal_value(None, error_metadata, contract=contract)

    with pytest.raises(ValueError, match=r"choose a new decisions\.name"):
        validate_terminal_value(answers, metadata | {"contract_digest": "other"}, contract=contract)
    with pytest.raises(ValueError, match="model_revision"):
        validate_terminal_value(answers, metadata | {"model_revision": "other"}, contract=contract)
    with pytest.raises(ValueError, match="require answers"):
        validate_terminal_value(None, metadata, contract=contract)
    with pytest.raises(ValueError, match="null answers"):
        validate_terminal_value(answers, error_metadata, contract=contract)
    with pytest.raises(ValueError, match="sum to 1"):
        validate_terminal_value(
            answers | {"motion": {"score": 1.0, "probabilities": [0.5, 0.5, 0.5]}}, metadata, contract=contract
        )
    with pytest.raises(ValueError, match="must not be null"):
        validate_terminal_value(answers, None, contract=contract)


def test_caption_readiness_requires_a_terminal_caption_for_every_clip(config: ResolvedVideoDecideConfig) -> None:
    """A clip without a caption result blocks the run; a source outcome without a clip does not."""
    spec = resolve_model_spec(config.input.caption_variant)
    rows = captioned_clip_rows(config, CAPTIONS)
    outcome = dict.fromkeys(rows[0]) | {"source_id": "s", "source_uri": "u", "stream_index": 0}
    rows.append(outcome)
    schema = pa.schema([*CLIP_SCHEMA, *spec.fields])
    contract = resolve_contract(config)
    ready = lance.write_dataset(pa.Table.from_pylist(rows, schema=schema), config.input.clips_lance_uri)
    validate_caption_readiness(ready, contract=contract)

    rows[1] = rows[1] | {spec.caption_field_name: None, spec.metadata_field_name: None}
    pending = lance.write_dataset(
        pa.Table.from_pylist(rows, schema=schema), config.input.clips_lance_uri, mode="overwrite"
    )
    with pytest.raises(ValueError, match=rf"1 clip.*model\.name={spec.variant}"):
        validate_caption_readiness(pending, contract=contract)


def test_the_written_fixture_is_ready(config: ResolvedVideoDecideConfig, contract: DecisionContract) -> None:
    """The shared fixture table meets the readiness rule the recipe applies before work starts."""
    validate_caption_readiness(write_captioned_clips(config), contract=contract)
