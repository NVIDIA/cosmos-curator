# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the annotation schema, digest, and terminal values."""

from collections.abc import Mapping

import attrs
import pyarrow as pa
import pytest

from cosmos_curator.models.registry import RegisteredModel
from cosmos_curator.next.enrichment.contracts import FIELD_SET_METADATA, OWNER_METADATA
from cosmos_curator.next.recipes.video_task_annotate import contracts
from cosmos_curator.next.recipes.video_task_annotate.config import VideoTaskAnnotateConfig
from cosmos_curator.next.recipes.video_task_annotate.contracts import AnnotationStatus, TaskAnnotationContract


@pytest.fixture
def contract() -> TaskAnnotationContract:
    """Bind one synthetic question to a resolved model and the default sampling policies."""
    config = VideoTaskAnnotateConfig.model_validate(
        {"questions": [{"id": "example_defect", "answer_key": "example defect", "text": "Is it defective?"}]}
    )
    model = RegisteredModel(key=config.model.variant, model_id="example/model", revision="a" * 40, precision="bf16")
    return TaskAnnotationContract(
        model=model, questions=config.questions, video=config.video, generation=config.generation
    )


def test_output_schema_pins_types_and_ownership(contract: TaskAnnotationContract) -> None:
    """Register one nullable field set with the canonical nested types."""
    expected = pa.schema(
        [
            ("task_name", pa.string()),
            ("task_description", pa.large_string()),
            ("subtask_name", pa.string()),
            ("body_type_category", pa.string()),
            ("defect_answers", pa.struct([pa.field("example_defect", pa.bool_())])),
            (
                "task_annotation_metadata",
                pa.struct(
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
                ),
            ),
        ]
    )
    assert contract.output_fields.equals(expected)
    assert all(
        field.metadata == {OWNER_METADATA: b"video-task-annotate", FIELD_SET_METADATA: b"task_annotation"}
        for field in contract.output_fields
    )


def test_default_contract_digest_is_pinned(contract: TaskAnnotationContract) -> None:
    """Detect any change to the result-defining payload, which would invalidate stored results."""
    assert contract.digest == "8f0dc502d0e35f4e9a37652cc307aa108f79796c063279ee3f891bfcef94fd83"


def test_model_revision_changes_digest(contract: TaskAnnotationContract) -> None:
    """Invalidate results from another checkpoint revision."""
    changed = attrs.evolve(contract, model=attrs.evolve(contract.model, revision="b" * 40))

    assert changed.digest != contract.digest


def test_question_text_changes_digest(contract: TaskAnnotationContract) -> None:
    """Invalidate results when question wording changes but its field does not."""
    question = contract.questions[0].model_copy(update={"text": "Is it defective now?"})

    assert attrs.evolve(contract, questions=(question,)).digest != contract.digest


@pytest.mark.parametrize("update", [{"fps": 1.0}, {"max_video_tokens": 512}])
def test_video_settings_change_digest(contract: TaskAnnotationContract, update: dict[str, int | float]) -> None:
    """Invalidate results when either temporal sampling or the per-frame cap changes."""
    assert attrs.evolve(contract, video=contract.video.model_copy(update=update)).digest != contract.digest


@pytest.mark.parametrize("update", [{"top_k": 10}, {"max_model_len": 4096}])
def test_generation_settings_change_digest(contract: TaskAnnotationContract, update: dict[str, int]) -> None:
    """Invalidate results when sampling parameters or context length change."""
    assert attrs.evolve(contract, generation=contract.generation.model_copy(update=update)).digest != contract.digest


@pytest.mark.parametrize("version", ["PROMPT_VERSION", "PARSER_VERSION"])
def test_prompt_and_parser_versions_change_digest(
    contract: TaskAnnotationContract, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    """Invalidate results when either behavior version changes."""
    original_digest = contract.digest
    monkeypatch.setattr(contracts, version, "test-version")

    assert attrs.evolve(contract).digest != original_digest


@pytest.fixture
def success_row(contract: TaskAnnotationContract) -> dict[str, object]:
    """Represent a successful parse with missing text and an unanswered question."""
    return {
        "task_name": "Assemble the part",
        "body_type_category": "hand_only",
        "defect_answers": {"example_defect": None},
        "task_annotation_metadata": {
            "task_annotation_schema_version": contracts.TASK_ANNOTATION_SCHEMA_VERSION,
            "contract_digest": contract.digest,
            "status": AnnotationStatus.SUCCESS.value,
            "model_id": contract.model.model_id,
            "model_revision": contract.model.revision,
        },
    }


@pytest.fixture
def error_row(success_row: Mapping[str, object]) -> dict[str, object]:
    """Represent an unparseable reply with no annotation values."""
    metadata = success_row["task_annotation_metadata"]
    assert isinstance(metadata, dict)
    return {
        "task_annotation_metadata": {
            **metadata,
            "status": AnnotationStatus.ERROR.value,
            "error_type": "ResponseParseError",
            "error_message": "Expected a JSON object",
        }
    }


def test_terminal_validation_accepts_success(contract: TaskAnnotationContract, success_row: dict[str, object]) -> None:
    """Permit a successful parse with nullable text and individual answers."""
    contract.validate_terminal_batch(pa.RecordBatch.from_pylist([success_row], schema=contract.output_fields))


def test_terminal_validation_accepts_error(contract: TaskAnnotationContract, error_row: dict[str, object]) -> None:
    """Permit an error with only terminal metadata."""
    contract.validate_terminal_batch(pa.RecordBatch.from_pylist([error_row], schema=contract.output_fields))


@pytest.mark.parametrize("field", ["input_token_count", "output_token_count"])
@pytest.mark.parametrize("count", [pytest.param(-1, id="negative"), pytest.param(True, id="bool")])
def test_terminal_validation_refuses_invalid_token_counts(
    contract: TaskAnnotationContract, success_row: dict[str, object], field: str, count: int
) -> None:
    """Reject negative or boolean counts before any Arrow coercion."""
    metadata = success_row["task_annotation_metadata"]
    assert isinstance(metadata, dict)

    with pytest.raises(ValueError, match=f"{field} must be a non-negative integer or null"):
        contract.validate_terminal_value({**success_row, "task_annotation_metadata": {**metadata, field: count}})


@pytest.mark.parametrize(
    ("row_fixture", "field", "value", "message"),
    [
        ("success_row", "contract_digest", "different-contract", "drop_columns"),
        ("success_row", "status", "pending", "unsupported status"),
        (
            "success_row",
            "task_annotation_schema_version",
            -1,
            r"incompatible value\(s\): task_annotation_schema_version",
        ),
        ("success_row", "model_id", "different/model", r"incompatible value\(s\): model_id"),
        ("success_row", "model_revision", "b" * 40, r"incompatible value\(s\): model_revision"),
        ("success_row", "task_annotation_metadata", None, "terminal task_annotation_metadata must not be null"),
        ("error_row", "error_message", None, "require a non-empty error_type and error_message"),
        ("success_row", "body_type_category", "unknown", "require a supported body_type_category"),
        ("success_row", "error_type", "ResponseParseError", "require null error fields"),
    ],
)
def test_terminal_validation_refuses_incompatible_values(
    contract: TaskAnnotationContract,
    request: pytest.FixtureRequest,
    row_fixture: str,
    field: str,
    value: str | int | None,
    message: str,
) -> None:
    """Do not treat stale, nonterminal, or inconsistent rows as complete."""
    row = request.getfixturevalue(row_fixture)
    if field in ("task_annotation_metadata", "body_type_category"):
        row[field] = value
    else:
        row["task_annotation_metadata"][field] = value

    with pytest.raises(ValueError, match=message):
        contract.validate_terminal_batch(pa.RecordBatch.from_pylist([row], schema=contract.output_fields))


def test_terminal_validation_requires_answers_on_success(
    contract: TaskAnnotationContract, success_row: dict[str, object]
) -> None:
    """Reject a null answer struct on a successful row."""
    success_row["defect_answers"] = None

    with pytest.raises(ValueError, match="non-null defect_answers"):
        contract.validate_terminal_batch(pa.RecordBatch.from_pylist([success_row], schema=contract.output_fields))


def test_terminal_validation_requires_null_answers_on_error(
    contract: TaskAnnotationContract, error_row: dict[str, object]
) -> None:
    """Reject a recorded answer on an error row."""
    error_row["defect_answers"] = {"example_defect": False}

    with pytest.raises(ValueError, match="null annotation values"):
        contract.validate_terminal_batch(pa.RecordBatch.from_pylist([error_row], schema=contract.output_fields))
