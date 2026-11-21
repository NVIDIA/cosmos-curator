# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed decision questions and the Arrow answers recipes store for them.

A question set maps identifiers to System One questions: ``noul`` (yes or no),
``choice`` (one of named options), or ``score`` (one of ordered levels). Recipe
configs embed ``QuestionSet``; ``system_one_questions`` renders the ``questions``
map of a System One (``/v1/systemone``) request, which every decision backend
reads; ``ordered_questions`` renders the same set for result contracts;
``answers_type`` derives the Arrow struct a recipe publishes; and
``canonical_answers`` converts one System One ``answers`` map into a value of
that struct.

Answers keep every probability the model returned. A ``noul`` answer is the
probability of yes. A ``choice`` answer is the chosen option and a probability per
option. A ``score`` answer is the expected 0-based level and a probability per
level. Probabilities are the model's own and are not calibrated.

This module imports only pydantic and pyarrow, so config modules can use it.
"""

import math
from collections.abc import Mapping
from typing import Annotated, Any, Final, Literal

import pyarrow as pa
from pydantic import Field, StringConstraints, field_validator

from cosmos_curator.next.core.config import ConfigSection

# Question ids and choice options become Arrow struct field names, so a filter
# such as ``decision_scenes.weather.probabilities.rain > 0.8`` needs no quoting
# unless a name is also an SQL keyword, such as ``order``.
IDENTIFIER_PATTERN: Final = r"^[a-z][a-z0-9_]*$"
Identifier = Annotated[str, StringConstraints(pattern=IDENTIFIER_PATTERN, max_length=64)]
Text = Annotated[str, StringConstraints(min_length=1, max_length=4_096)]

# The System One protocol's limits, which d3's read strategy shares; other vLLM read
# strategies allow fewer choice options.
MAX_QUESTIONS: Final = 64
MAX_CHOICE_OPTIONS: Final = 255
MAX_SCORE_LEVELS: Final = 10

# Backends normalize over the supplied options; allow float rounding in their sums.
_PROBABILITY_SUM_TOLERANCE: Final = 1e-3


class NoulQuestion(ConfigSection):
    """A yes-or-no question; its answer is the probability of yes."""

    type: Literal["noul"]
    instructions: Text = Field(description="The yes-or-no question, asked about each row's state.")


class ChoiceQuestion(ConfigSection):
    """Pick one of named options; its answer is the chosen option and a probability per option."""

    type: Literal["choice"]
    instructions: Text = Field(description="The question the options answer.")
    criteria: dict[Identifier, Text | None] = Field(
        min_length=2,
        max_length=MAX_CHOICE_OPTIONS,
        description=(
            "Option name to its description, or null for a self-explanatory name. Names are lowercase "
            "identifiers and become answer field names. Include an option such as cannot_tell when the state may "
            "not say."
        ),
    )


class ScoreQuestion(ConfigSection):
    """Rate on ordered levels; its answer is the expected 0-based level and a probability per level."""

    type: Literal["score"]
    instructions: Text = Field(description="What to rate.")
    criteria: list[Text] = Field(
        min_length=2,
        max_length=MAX_SCORE_LEVELS,
        description="Level labels from the lowest to the highest; a level's index is its score.",
    )

    @field_validator("criteria")
    @classmethod
    def _distinct_levels(cls, levels: list[str]) -> list[str]:
        if len(set(levels)) != len(levels):
            msg = "score levels must be distinct"
            raise ValueError(msg)
        return levels


DecisionQuestion = Annotated[NoulQuestion | ChoiceQuestion | ScoreQuestion, Field(discriminator="type")]
QuestionSet = Annotated[
    dict[Identifier, DecisionQuestion],
    Field(
        min_length=1,
        max_length=MAX_QUESTIONS,
        description=(
            "Question id to question. Ids are lowercase identifiers and become answer field names. Each question is "
            "answered independently: noul (yes or no), choice (one named option), or score (ordered levels)."
        ),
    ),
]


def system_one_questions(questions: Mapping[str, DecisionQuestion]) -> dict[str, dict[str, Any]]:
    """Render the ``questions`` map of a System One request, in the set's order."""
    rendered: dict[str, dict[str, Any]] = {}
    for question_id, question in questions.items():
        payload: dict[str, Any] = {"type": question.type, "instructions": question.instructions}
        if isinstance(question, ChoiceQuestion):
            payload["criteria"] = dict(question.criteria)
        elif isinstance(question, ScoreQuestion):
            payload["criteria"] = list(question.criteria)
        rendered[question_id] = payload
    return rendered


def ordered_questions(questions: Mapping[str, DecisionQuestion]) -> list[dict[str, Any]]:
    """Render the set as JSON whose order survives canonical digests, which sort object keys.

    Order is part of a question's meaning: a decision model labels a choice's options
    in order, so reordering them can change its answers.
    """
    rendered: list[dict[str, Any]] = []
    for question_id, question in questions.items():
        entry: dict[str, Any] = {"id": question_id, "type": question.type, "instructions": question.instructions}
        if isinstance(question, ChoiceQuestion):
            entry["criteria"] = [[option, description] for option, description in question.criteria.items()]
        elif isinstance(question, ScoreQuestion):
            entry["criteria"] = list(question.criteria)
        rendered.append(entry)
    return rendered


def answers_type(questions: Mapping[str, DecisionQuestion]) -> pa.StructType:
    """Return the Arrow struct holding one row's answers, with one field per question in set order."""
    fields = []
    for question_id, question in questions.items():
        if isinstance(question, NoulQuestion):
            answer_type: pa.DataType = pa.float64()
        elif isinstance(question, ChoiceQuestion):
            answer_type = pa.struct(
                [
                    pa.field("choice", pa.string()),
                    pa.field(
                        "probabilities", pa.struct([pa.field(option, pa.float64()) for option in question.criteria])
                    ),
                ]
            )
        else:
            answer_type = pa.struct(
                [
                    pa.field("score", pa.float64()),
                    pa.field("probabilities", pa.list_(pa.float64(), len(question.criteria))),
                ]
            )
        fields.append(pa.field(question_id, answer_type))
    return pa.struct(fields)


def canonical_answers(
    questions: Mapping[str, DecisionQuestion], answers: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    """Convert one System One ``answers`` map into a value of ``answers_type(questions)``.

    Raises:
        ValueError: If an answer is missing, has another type, or holds probabilities outside the contract.

    """
    if set(answers) != set(questions):
        msg = f"Decision answers must cover exactly the questions {sorted(questions)}, got {sorted(answers)}"
        raise ValueError(msg)
    value: dict[str, Any] = {}
    for question_id, question in questions.items():
        answer = answers[question_id]
        if answer.get("type") != question.type:
            msg = f"Question {question_id!r} expects a {question.type} answer, got {answer.get('type')!r}"
            raise ValueError(msg)
        if isinstance(question, NoulQuestion):
            value[question_id] = _probability(question_id, answer.get("noul"))
            continue
        probabilities = answer.get("probabilities")
        if not isinstance(probabilities, Mapping):
            msg = f"Question {question_id!r}: answer probabilities must be an object"
            raise TypeError(msg)
        if isinstance(question, ChoiceQuestion):
            options = {option: _probability(question_id, probabilities.get(option)) for option in question.criteria}
            if set(probabilities) != set(options):
                msg = f"Question {question_id!r}: probabilities must name exactly the options {sorted(options)}"
                raise ValueError(msg)
            _require_distribution(question_id, list(options.values()))
            choice = answer.get("choice")
            if choice not in options:
                msg = f"Question {question_id!r}: choice {choice!r} is not one of its options"
                raise ValueError(msg)
            value[question_id] = {"choice": choice, "probabilities": options}
        else:
            levels = [
                _probability(question_id, probabilities.get(str(index))) for index in range(len(question.criteria))
            ]
            if len(probabilities) != len(levels):
                msg = f"Question {question_id!r}: probabilities must name exactly the levels 0..{len(levels) - 1}"
                raise ValueError(msg)
            _require_distribution(question_id, levels)
            score = _probability_weighted_level(question_id, answer.get("score"), levels)
            value[question_id] = {"score": score, "probabilities": levels}
    return value


def validate_answers(questions: Mapping[str, DecisionQuestion], value: Mapping[str, Any]) -> None:
    """Validate one stored answers value against the question set.

    Raises:
        ValueError: If a question's answer is missing or violates its probability contract.

    """
    if set(value) != set(questions):
        msg = f"Stored answers must cover exactly the questions {sorted(questions)}, got {sorted(value)}"
        raise ValueError(msg)
    for question_id, question in questions.items():
        answer = value[question_id]
        if isinstance(question, NoulQuestion):
            _probability(question_id, answer)
            continue
        if not isinstance(answer, Mapping):
            msg = f"Question {question_id!r}: stored answer must be a struct"
            raise TypeError(msg)
        if isinstance(question, ChoiceQuestion):
            probabilities = answer.get("probabilities") or {}
            options = [_probability(question_id, probabilities.get(option)) for option in question.criteria]
            if answer.get("choice") not in question.criteria:
                msg = f"Question {question_id!r}: stored choice {answer.get('choice')!r} is not one of its options"
                raise ValueError(msg)
            _require_distribution(question_id, options)
        else:
            stored = answer.get("probabilities") or []
            if len(stored) != len(question.criteria):
                msg = f"Question {question_id!r}: stored score needs one probability per level"
                raise ValueError(msg)
            levels = [_probability(question_id, probability) for probability in stored]
            _require_distribution(question_id, levels)
            _probability_weighted_level(question_id, answer.get("score"), levels)


def _probability(question_id: str, value: object) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
        msg = f"Question {question_id!r}: probabilities must be finite numbers in [0, 1], got {value!r}"
        raise ValueError(msg)
    return float(value)


def _require_distribution(question_id: str, probabilities: list[float]) -> None:
    if abs(math.fsum(probabilities) - 1.0) > _PROBABILITY_SUM_TOLERANCE:
        msg = f"Question {question_id!r}: probabilities must sum to 1, got {math.fsum(probabilities)}"
        raise ValueError(msg)


def _probability_weighted_level(question_id: str, value: object, levels: list[float]) -> float:
    """Return a score that is the expected 0-based level of its distribution, as vLLM computes it."""
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        msg = f"Question {question_id!r}: a score must be a finite number, got {value!r}"
        raise ValueError(msg)
    expected = math.fsum(index * probability for index, probability in enumerate(levels))
    if abs(value - expected) > _PROBABILITY_SUM_TOLERANCE:
        msg = f"Question {question_id!r}: a score must be the probability-weighted level {expected:g}, got {value!r}"
        raise ValueError(msg)
    return float(value)
