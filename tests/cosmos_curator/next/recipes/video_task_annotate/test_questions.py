# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the video task annotation defect-question schema."""

import pyarrow as pa
import pytest
from pydantic import TypeAdapter, ValidationError

from cosmos_curator.next.core.config import ConfigSection
from cosmos_curator.next.recipes.video_task_annotate.questions import (
    DEFAULT_DEFECT_QUESTIONS,
    DefectQuestion,
    DefectQuestionSet,
    answers_type,
)

_QUESTION_SET = TypeAdapter(DefectQuestionSet)


def test_default_ids_and_answer_keys_follow_prompt_order() -> None:
    """Pin the order and keys that link prompt answers to stored fields."""
    assert [(question.id, question.answer_key) for question in DEFAULT_DEFECT_QUESTIONS] == [
        ("slideshow", "slideshow"),
        ("synthetic_video", "synthetic video"),
        ("visual_filter", "visual filter"),
        ("post_production_text", "post-production text"),
        ("video_in_video", "video in video"),
        ("photographic_artifacts", "photographic artifacts"),
        ("distorted_view", "distorted view"),
        ("rotated_view", "rotated view"),
        ("low_resolution", "low resolution"),
        ("blurred_region", "blurred region"),
        ("little_scene_dynamics", "little scene dynamics"),
        ("abrupt_camera_motion", "abrupt camera motion"),
        ("fast_zoom", "fast zoom"),
        ("camera_zoom", "camera zoom"),
        ("unnatural_speed", "unnatural speed"),
        ("black_border", "black border"),
    ]


def test_empty_question_set_is_rejected() -> None:
    """Reject a question set without any fields for defect answers."""
    with pytest.raises(ValidationError, match="At least one defect question is required"):
        _QUESTION_SET.validate_python([])


@pytest.mark.parametrize(
    "value",
    [
        pytest.param([question.model_dump() for question in DEFAULT_DEFECT_QUESTIONS], id="yaml_list"),
        pytest.param(DEFAULT_DEFECT_QUESTIONS, id="default_tuple"),
    ],
)
def test_strict_config_stores_question_set_as_tuple(value: object) -> None:
    """Store both YAML-style list input and the default as tuples."""

    class Holder(ConfigSection):
        questions: DefectQuestionSet

    assert Holder.model_validate({"questions": value}).questions == DEFAULT_DEFECT_QUESTIONS


def test_single_invalid_question_reports_one_error() -> None:
    """Report only the question's own error when the set's one question is invalid."""

    class Holder(ConfigSection):
        questions: DefectQuestionSet

    with pytest.raises(ValidationError) as exc_info:
        Holder.model_validate({"questions": [{"id": "first", "answer_key": "tasks", "text": "First?"}]})
    assert [error["loc"] for error in exc_info.value.errors()] == [("questions", 0, "answer_key")]


@pytest.mark.parametrize(
    ("question_id", "answer_key", "error"),
    [
        ("first", "second answer", "Duplicate defect question id"),
        ("second", "first answer", "Duplicate defect answer key"),
    ],
)
def test_duplicate_question_names_are_rejected(question_id: str, answer_key: str, error: str) -> None:
    """Reject each kind of name collision without relying on the other."""
    questions = [
        DefectQuestion(id="first", answer_key="first answer", text="First?"),
        DefectQuestion(id=question_id, answer_key=answer_key, text="Second?"),
    ]
    with pytest.raises(ValidationError, match=error):
        _QUESTION_SET.validate_python(questions)


@pytest.mark.parametrize("answer_key", ["human content type", "tasks", "task_description", "subtasks"])
def test_fixed_prompt_answer_keys_are_reserved(answer_key: str) -> None:
    """Keep defect questions from replacing fixed annotation answers."""
    with pytest.raises(ValidationError, match="Reserved defect answer key"):
        DefectQuestion(id="first", answer_key=answer_key, text="First?")


@pytest.mark.parametrize(
    "answer_key",
    [
        'has "quotes"',
        "has a\nnewline",
        r"back\slash",
        r"ends\\",
        "has\ta tab",
    ],
    ids=["quote", "newline", "backslash_middle", "trailing_backslash", "tab"],
)
def test_answer_keys_reject_quotes_backslashes_and_control_characters(answer_key: str) -> None:
    """Reject answer keys that cannot be written as given in the prompt example."""
    with pytest.raises(ValidationError, match="String should match pattern"):
        DefectQuestion(id="first", answer_key=answer_key, text="First?")


def test_answers_type_uses_ordered_nullable_boolean_fields() -> None:
    """Store nullable booleans by question ID, not answer key or alphabetical order."""
    questions = [
        DefectQuestion(id="z_clip", answer_key="first answer", text="First?"),
        DefectQuestion(id="a_clip", answer_key="second answer", text="Second?"),
    ]
    assert answers_type(questions) == pa.struct(
        [pa.field("z_clip", pa.bool_(), nullable=True), pa.field("a_clip", pa.bool_(), nullable=True)]
    )
