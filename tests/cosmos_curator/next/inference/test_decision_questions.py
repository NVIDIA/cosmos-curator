# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Question sets, their System One rendering, and the Arrow answers recipes store."""

from typing import Any

import pyarrow as pa
import pytest
from pydantic import TypeAdapter, ValidationError

from cosmos_curator.next.inference.decision_questions import (
    MAX_QUESTIONS,
    DecisionQuestion,
    QuestionSet,
    answers_type,
    canonical_answers,
    ordered_questions,
    system_one_questions,
    validate_answers,
)

_QUESTION_SET = TypeAdapter(QuestionSet)


def question_set(payload: dict[str, Any]) -> dict[str, DecisionQuestion]:
    """Validate a question set the way a recipe config does."""
    return _QUESTION_SET.validate_python(payload)


@pytest.fixture
def questions() -> dict[str, DecisionQuestion]:
    """One question of each type."""
    return question_set(
        {
            "night": {"type": "noul", "instructions": "Is it night?"},
            "weather": {
                "type": "choice",
                "instructions": "What is the weather?",
                "criteria": {"clear": "Sunny", "rain": None, "cannot_tell": "Not stated"},
            },
            "motion": {"type": "score", "instructions": "How much motion?", "criteria": ["none", "some", "much"]},
        }
    )


def system_one_answers() -> dict[str, dict[str, Any]]:
    """Answers in the shape vLLM's question types build."""
    return {
        "night": {"type": "noul", "noul": 0.9, "probabilities": {"yes": 0.9, "no": 0.1}, "confidence": 0.9},
        "weather": {
            "type": "choice",
            "choice": "rain",
            "probabilities": {"clear": 0.1, "rain": 0.8, "cannot_tell": 0.1},
            "confidence": 0.8,
        },
        "motion": {
            "type": "score",
            "score": 1.2,
            "legend": {"0": "none", "1": "some", "2": "much"},
            "probabilities": {"0": 0.1, "1": 0.6, "2": 0.3},
            "confidence": 0.6,
        },
    }


def test_system_one_rendering_keeps_set_order_and_criteria(questions: dict[str, DecisionQuestion]) -> None:
    """Every backend reads the same System One questions map."""
    assert system_one_questions(questions) == {
        "night": {"type": "noul", "instructions": "Is it night?"},
        "weather": {
            "type": "choice",
            "instructions": "What is the weather?",
            "criteria": {"clear": "Sunny", "rain": None, "cannot_tell": "Not stated"},
        },
        "motion": {"type": "score", "instructions": "How much motion?", "criteria": ["none", "some", "much"]},
    }


def test_ordered_questions_keep_option_order_through_sorted_digests(questions: dict[str, DecisionQuestion]) -> None:
    """Choice options render as ordered pairs, which a key-sorting digest cannot reorder."""
    assert ordered_questions(questions) == [
        {"id": "night", "type": "noul", "instructions": "Is it night?"},
        {
            "id": "weather",
            "type": "choice",
            "instructions": "What is the weather?",
            "criteria": [["clear", "Sunny"], ["rain", None], ["cannot_tell", "Not stated"]],
        },
        {"id": "motion", "type": "score", "instructions": "How much motion?", "criteria": ["none", "some", "much"]},
    ]


def test_answers_type_names_every_question_and_option(questions: dict[str, DecisionQuestion]) -> None:
    """Answer fields are queryable by question id and, for choices, by option."""
    assert answers_type(questions) == pa.struct(
        [
            pa.field("night", pa.float64()),
            pa.field(
                "weather",
                pa.struct(
                    [
                        pa.field("choice", pa.string()),
                        pa.field(
                            "probabilities",
                            pa.struct(
                                [
                                    pa.field("clear", pa.float64()),
                                    pa.field("rain", pa.float64()),
                                    pa.field("cannot_tell", pa.float64()),
                                ]
                            ),
                        ),
                    ]
                ),
            ),
            pa.field(
                "motion",
                pa.struct([pa.field("score", pa.float64()), pa.field("probabilities", pa.list_(pa.float64(), 3))]),
            ),
        ]
    )


def test_canonical_answers_round_trip_through_arrow(questions: dict[str, DecisionQuestion]) -> None:
    """Converted answers are values of the derived type and pass stored validation."""
    value = canonical_answers(questions, system_one_answers())
    assert value == {
        "night": 0.9,
        "weather": {"choice": "rain", "probabilities": {"clear": 0.1, "rain": 0.8, "cannot_tell": 0.1}},
        "motion": {"score": 1.2, "probabilities": [0.1, 0.6, 0.3]},
    }
    stored = pa.array([value], type=answers_type(questions)).to_pylist()[0]
    validate_answers(questions, stored)


@pytest.mark.parametrize(
    ("question_id", "change", "error"),
    [
        ("weather", {"choice": "snow"}, "not one of its options"),
        ("weather", {"probabilities": {"clear": 0.5, "rain": 0.8, "cannot_tell": 0.1}}, "sum to 1"),
        ("weather", {"probabilities": {"clear": 0.2, "rain": 0.8}}, "finite numbers"),
        ("motion", {"score": 2.5}, "probability-weighted level"),
        ("motion", {"score": 0, "probabilities": {"0": 0.0, "1": 0.0, "2": 1.0}}, "probability-weighted level"),
        ("motion", {"probabilities": {"0": 0.1, "1": 0.6, "2": 0.2, "3": 0.1}}, "exactly the levels"),
        ("night", {"noul": 1.5}, "finite numbers"),
        ("night", {"type": "choice"}, "expects a noul answer"),
    ],
)
def test_canonical_answers_reject_answers_outside_the_contract(
    questions: dict[str, DecisionQuestion], question_id: str, change: dict[str, Any], error: str
) -> None:
    """A malformed backend answer raises instead of becoming a stored value."""
    answers = system_one_answers()
    answers[question_id] = answers[question_id] | change
    with pytest.raises((TypeError, ValueError), match=error):
        canonical_answers(questions, answers)


def test_canonical_answers_require_exactly_the_question_set(questions: dict[str, DecisionQuestion]) -> None:
    """A missing or extra answer is an error."""
    answers = system_one_answers()
    del answers["night"]
    with pytest.raises(ValueError, match="cover exactly the questions"):
        canonical_answers(questions, answers)


def test_validate_answers_rejects_inconsistent_stored_values(questions: dict[str, DecisionQuestion]) -> None:
    """Publication rejects stored answers that break the probability contract."""
    value = canonical_answers(questions, system_one_answers())
    with pytest.raises(ValueError, match="one probability per level"):
        validate_answers(questions, value | {"motion": {"score": 1.0, "probabilities": [0.5, 0.5]}})
    with pytest.raises(ValueError, match="probability-weighted level"):
        validate_answers(questions, value | {"motion": {"score": 0.0, "probabilities": [0.0, 0.0, 1.0]}})
    unnormalized = {"clear": 0.5, "rain": 0.5, "cannot_tell": 0.5}
    with pytest.raises(ValueError, match="sum to 1"):
        validate_answers(questions, value | {"weather": value["weather"] | {"probabilities": unnormalized}})
    with pytest.raises(ValueError, match="not one of its options"):
        validate_answers(questions, value | {"weather": value["weather"] | {"choice": "snow"}})


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"Night": {"type": "noul", "instructions": "Is it night?"}},
        {"night": {"type": "noul", "instructions": ""}},
        {"night": {"type": "noul", "instructions": "Is it night?", "criteria": {"true": "yes"}}},
        {"weather": {"type": "choice", "instructions": "Weather?", "criteria": {"clear": None}}},
        {"weather": {"type": "choice", "instructions": "Weather?", "criteria": {"Clear": None, "rain": None}}},
        {"motion": {"type": "score", "instructions": "Motion?", "criteria": ["low", "low"]}},
        {"motion": {"type": "score", "instructions": "Motion?", "criteria": [str(level) for level in range(11)]}},
        {"other": {"type": "rank", "instructions": "Rank?"}},
        {f"q{index}": {"type": "noul", "instructions": "Yes?"} for index in range(MAX_QUESTIONS + 1)},
    ],
)
def test_question_sets_reject_invalid_questions(payload: dict[str, Any]) -> None:
    """Ids and options are identifiers, and every type keeps its option limits."""
    with pytest.raises(ValidationError):
        question_set(payload)
