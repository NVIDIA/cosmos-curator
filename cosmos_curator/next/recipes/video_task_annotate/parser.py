# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parse a model response into one video task annotation.

Missing or non-exact yes/no answers become None. Missing, non-string, blank, or
case-insensitive "NULL" task text also becomes None, as does text with a lone
surrogate. Missing or unknown body categories become OTHER. Double quotes in
decoded task text become single quotes. A missing comma between two quoted
lines is inserted. Other malformed JSON and non-object JSON raise ResponseParseError.
"""

import enum
import json
import re
from collections.abc import Sequence
from typing import Final

import attrs

from cosmos_curator.next.recipes.video_task_annotate.questions import DefectQuestion, TaskAnswerKey

# Bump whenever a parsing rule, or a TaskAnswerKey or BodyTypeCategory value, changes:
# versions keep results produced under different rules distinguishable.
PARSER_VERSION: Final = "task_annotation_v2"


class BodyTypeCategory(enum.StrEnum):
    """Classify the visible human content in a clip."""

    BODY = "body"
    HAND_ONLY = "hand_only"
    OTHER = "other"


@attrs.define(frozen=True)
class TaskAnnotation:
    """Hold task text, a body category, and defect answers keyed by id in question order.

    The prompt requests one sentence for ``task_description`` and a 3-5-sentence paragraph for ``subtask_name``.
    """

    task_name: str | None
    task_description: str | None
    subtask_name: str | None
    body_type_category: BodyTypeCategory
    defect_answers: dict[str, bool | None]


class ResponseParseError(ValueError):
    """Indicate that the response could not be decoded as a JSON object."""


def parse_response(response_text: str, questions: Sequence[DefectQuestion]) -> TaskAnnotation:
    """Decode a JSON object, optionally wrapped in a bare or `json` Markdown fence."""
    # Strip whitespace and a leading byte-order mark so neither hides the fence boundaries.
    cleaned = response_text.strip().lstrip("\ufeff").lstrip()
    cleaned = cleaned.removeprefix("```json") if cleaned.startswith("```json") else cleaned.removeprefix("```")
    cleaned = cleaned.removesuffix("```").lstrip("\ufeff\n\r\t ")
    cleaned = re.sub(r'"\s*\n\s*"', '",\n"', cleaned).strip()
    try:
        decoded: object = json.loads(cleaned)
    except (ValueError, RecursionError) as e:
        # The integer digit limit raises ValueError, not JSONDecodeError; deep nesting raises RecursionError.
        msg = f"Model response is invalid JSON: {e}"
        raise ResponseParseError(msg) from e
    if not isinstance(decoded, dict):
        msg = f"Model response must be a JSON object, got {type(decoded).__name__}"
        raise ResponseParseError(msg)

    fields: dict[str, object] = decoded
    category = fields.get(TaskAnswerKey.BODY_TYPE_CATEGORY)
    return TaskAnnotation(
        task_name=_normalize_text(fields.get(TaskAnswerKey.TASK_NAME)),
        task_description=_normalize_text(fields.get(TaskAnswerKey.TASK_DESCRIPTION)),
        subtask_name=_normalize_text(fields.get(TaskAnswerKey.SUBTASK_NAME)),
        body_type_category=BodyTypeCategory(category)
        if isinstance(category, str) and category in BodyTypeCategory
        else BodyTypeCategory.OTHER,
        defect_answers={question.id: _defect_answer(fields.get(question.answer_key)) for question in questions},
    )


def _defect_answer(value: object) -> bool | None:
    # Only the requested exact tokens are definitive; an unusable answer is not a negative verdict.
    if value == "yes":
        return True
    if value == "no":
        return False
    return None


def _normalize_text(value: object) -> str | None:
    """Normalize a string answer or return None for unusable task text."""
    if not isinstance(value, str):
        return None
    # Escaped quotes become single quotes after decoding: replacing \" in the raw reply would also consume the
    # closing quote after an escaped backslash and make valid JSON invalid.
    text = value.replace('"', "'").strip()
    if not text or text.upper() == "NULL":
        return None
    # A JSON \uXXXX escape can yield a lone surrogate with no UTF-8 encoding, failing Arrow conversion for the batch.
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return text
