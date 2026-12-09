# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check selection-time annotation verdicts and named criteria."""

import pytest

from cosmos_curator.next.recipes.video_task_annotate.questions import DEFAULT_DEFECT_QUESTIONS
from cosmos_curator.next.recipes.video_task_annotate.verdict import REJECT_CRITERIA, TaskVerdict, build_verdict


@pytest.mark.parametrize(
    ("status", "answer", "task", "subtask", "expected"),
    [
        pytest.param("error", True, "Assemble", "Align", TaskVerdict.UNDETERMINED, id="error"),
        pytest.param("success", True, None, None, TaskVerdict.REJECT, id="defect-before-missing-texts"),
        pytest.param("success", False, None, "Align", TaskVerdict.UNDETERMINED, id="missing-task"),
        pytest.param("success", False, "Assemble", None, TaskVerdict.UNDETERMINED, id="missing-subtask"),
        pytest.param("success", None, "Assemble", "Align", TaskVerdict.KEEP, id="unknown-answer-does-not-trigger"),
        pytest.param("success", False, "Assemble", "Align", TaskVerdict.KEEP, id="keep"),
    ],
)
def test_verdict(
    *, status: str, answer: bool | None, task: str | None, subtask: str | None, expected: TaskVerdict
) -> None:
    """Derive the verdict from terminal status, selected answers, and required texts."""
    evaluate = build_verdict(question_ids=("slideshow",), reject_criteria=("slideshow",))

    assert (
        evaluate(
            {
                "task_name": task,
                "subtask_name": subtask,
                "defect_answers": {"slideshow": answer},
                "task_annotation_metadata": {"status": status},
            }
        )
        == expected
    )


@pytest.mark.parametrize(
    "answer_fields",
    [
        pytest.param({}, id="missing"),
        pytest.param({"defect_answers": None}, id="null"),
        pytest.param({"defect_answers": []}, id="not-a-mapping"),
    ],
)
def test_success_without_an_answer_mapping_is_undetermined(answer_fields: dict[str, object]) -> None:
    """Refuse to keep an annotation when the caller did not provide usable answers."""
    evaluate = build_verdict(question_ids=("slideshow",), reject_criteria=("slideshow",))
    row = {
        "task_name": "Assemble",
        "subtask_name": "Align",
        "task_annotation_metadata": {"status": "success"},
        **answer_fields,
    }

    assert evaluate(row) is TaskVerdict.UNDETERMINED


def test_unknown_criterion_ids_are_rejected_before_evaluation() -> None:
    """Reject criteria not present among the table's configured questions."""
    with pytest.raises(ValueError, match=r"unknown.*missing_a.*missing_b"):
        build_verdict(question_ids=("slideshow",), reject_criteria=("missing_b", "slideshow", "missing_a"))


@pytest.mark.parametrize(
    ("name", "excluded"),
    [
        ("default", {"little_scene_dynamics"}),
        ("no_filter_post_production_text", {"little_scene_dynamics", "post_production_text"}),
    ],
)
def test_named_criteria(name: str, excluded: set[str]) -> None:
    """Derive each named criteria set from the default question set."""
    criteria = REJECT_CRITERIA[name]

    assert criteria == tuple(question.id for question in DEFAULT_DEFECT_QUESTIONS if question.id not in excluded)
