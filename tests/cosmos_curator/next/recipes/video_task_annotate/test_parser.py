# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pin how a model response becomes a video task annotation."""

import json

import pytest

from cosmos_curator.next.recipes.video_task_annotate.parser import (
    BodyTypeCategory,
    ResponseParseError,
    parse_response,
)
from cosmos_curator.next.recipes.video_task_annotate.questions import DEFAULT_DEFECT_QUESTIONS, DefectQuestion


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        pytest.param('```json\n{"tasks": "cleaning"}\n```', "cleaning", id="markdown-fence"),
        pytest.param(' \n```json\n{"tasks": "cleaning"}\n```\n ', "cleaning", id="padded-markdown-fence"),
        pytest.param('```\n{"tasks": "cleaning"}\n```', "cleaning", id="bare-markdown-fence"),
        pytest.param(r'{"tasks": "folding a \"towel\""}', "folding a 'towel'", id="escaped-quotes"),
        pytest.param(r'{"tasks": "folding a \u0022towel\u0022"}', "folding a 'towel'", id="unicode-escaped-quotes"),
        pytest.param(' \ufeff\n\r\t {"tasks": "cleaning"}', "cleaning", id="bom-and-leading-whitespace"),
        pytest.param('\ufeff```json\n{"tasks": "cleaning"}\n```', "cleaning", id="bom-before-fence"),
        pytest.param('{"tasks": "cleaning"\n  "subtasks": "Rinse the tray."}', "cleaning", id="missing-comma"),
        pytest.param('\n\t {"tasks": "cleaning"} \t\n\u00a0', "cleaning", id="surrounding-whitespace"),
    ],
)
def test_parse_response_cleans_model_output(response: str, expected: str) -> None:
    """Decode a response containing one supported formatting artifact."""
    assert parse_response(response, DEFAULT_DEFECT_QUESTIONS).task_name == expected


def test_text_ending_in_an_escaped_backslash_parses() -> None:
    """Keep a valid reply whose task text ends in a backslash, and the field after it."""
    result = parse_response(r'{"tasks": "draw_\\", "subtasks": "Draw a line."}', DEFAULT_DEFECT_QUESTIONS)
    assert (result.task_name, result.subtask_name) == ("draw_\\", "Draw a line.")


def test_missing_defect_answer_is_none() -> None:
    """Represent an omitted defect answer as unknown."""
    assert parse_response("{}", DEFAULT_DEFECT_QUESTIONS).defect_answers["slideshow"] is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("yes", True), ("no", False), ("Yes", None), ("YES", None), (True, None), ("unknown", None)],
)
def test_defect_answer_requires_exact_yes_or_no(value: object, *, expected: bool | None) -> None:
    """Distinguish an explicit yes or no from other answers."""
    response = json.dumps({"slideshow": value})
    assert parse_response(response, DEFAULT_DEFECT_QUESTIONS).defect_answers["slideshow"] is expected


def test_extra_answer_key_is_ignored() -> None:
    """Keep only configured defect ids in the parsed answer map."""
    question = DefectQuestion(id="glare", answer_key="glare", text="Is there glare?")
    result = parse_response('{"glare": "no", "unconfigured": "yes"}', [question])
    assert result.defect_answers == {"glare": False}


@pytest.mark.parametrize(
    ("category", "expected"),
    [("body", BodyTypeCategory.BODY), ("hand_only", BodyTypeCategory.HAND_ONLY), ("unknown", BodyTypeCategory.OTHER)],
)
def test_body_category_uses_supported_values(category: str, expected: BodyTypeCategory) -> None:
    """Keep known category values and map unknown ones to other."""
    response = json.dumps({"human content type": category})
    assert parse_response(response, DEFAULT_DEFECT_QUESTIONS).body_type_category is expected


def test_missing_body_category_defaults_to_other() -> None:
    """Use the other category if the response omits the category key."""
    assert parse_response("{}", DEFAULT_DEFECT_QUESTIONS).body_type_category is BodyTypeCategory.OTHER


@pytest.mark.parametrize(
    "value",
    ["NULL", "null", "", "   ", None, pytest.param(["Step 1."], id="array"), pytest.param(42, id="number")],
)
def test_unusable_task_text_is_none(value: object) -> None:
    """Represent blank text, null markers, and non-strings as absent annotations."""
    response = json.dumps({"tasks": value, "task_description": value, "subtasks": value})
    result = parse_response(response, DEFAULT_DEFECT_QUESTIONS)
    assert (result.task_name, result.task_description, result.subtask_name) == (None, None, None)


def test_lone_surrogates_null_only_the_affected_task_text() -> None:
    """Discard text that cannot be encoded as UTF-8 without dropping other answers."""
    response = (
        r'{"tasks": "pick_\ud800_cup", "task_description": "Pick up a \ud800 cup.", '
        r'"subtasks": "Reach for the \ud800 cup.", "human content type": "body", "slideshow": "yes"}'
    )
    result = parse_response(response, DEFAULT_DEFECT_QUESTIONS)
    assert (result.task_name, result.task_description, result.subtask_name) == (None, None, None)
    assert result.body_type_category is BodyTypeCategory.BODY
    assert result.defect_answers["slideshow"] is True


def test_padded_task_text_is_stripped() -> None:
    """Trim whitespace around each of the three text fields."""
    response = '{"tasks": " cleaning ", "task_description": " Clean a tray. ", "subtasks": " Rinse the tray. "}'
    result = parse_response(response, DEFAULT_DEFECT_QUESTIONS)
    assert (result.task_name, result.task_description, result.subtask_name) == (
        "cleaning",
        "Clean a tray.",
        "Rinse the tray.",
    )


@pytest.mark.parametrize("response", ["[]", '"text"', "42"])
def test_non_object_json_is_unparseable(response: str) -> None:
    """Require an object even when the response is otherwise valid JSON."""
    with pytest.raises(ResponseParseError, match="must be a JSON object"):
        parse_response(response, DEFAULT_DEFECT_QUESTIONS)


def test_truncated_json_is_unparseable() -> None:
    """Reject truncated JSON without returning a partial annotation."""
    with pytest.raises(ResponseParseError, match="invalid JSON"):
        parse_response('{"slideshow": "yes"', DEFAULT_DEFECT_QUESTIONS)


def test_oversized_integer_is_unparseable() -> None:
    """Report an integer that exceeds the digit limit as a parse error."""
    with pytest.raises(ResponseParseError, match="invalid JSON: Exceeds the limit"):
        parse_response('{"slideshow": ' + "1" * 5000 + "}", DEFAULT_DEFECT_QUESTIONS)


def test_deeply_nested_json_is_unparseable() -> None:
    """Report excessive JSON nesting as a parse error."""
    with pytest.raises(ResponseParseError, match="invalid JSON: maximum recursion depth"):
        parse_response("[" * 100_000, DEFAULT_DEFECT_QUESTIONS)


def test_custom_questions_use_configured_keys_and_id_order() -> None:
    """Map answers to configured ids in question order, ignoring default keys."""
    questions = [
        DefectQuestion(id="shake", answer_key="camera shake", text="Is there camera shake?"),
        DefectQuestion(id="glare", answer_key="lens glare", text="Is there glare?"),
    ]
    result = parse_response('{"lens glare": "no", "slideshow": "yes", "camera shake": "yes"}', questions)
    assert list(result.defect_answers.items()) == [("shake", True), ("glare", False)]
