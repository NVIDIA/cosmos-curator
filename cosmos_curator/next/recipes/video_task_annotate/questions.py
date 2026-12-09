# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define the prompt questions and stored defect answers for video task annotation."""

import enum
from collections.abc import Sequence
from typing import Annotated, Final

import pyarrow as pa
from pydantic import AfterValidator, BeforeValidator, Field, field_validator

from cosmos_curator.next.core.config import ConfigSection
from cosmos_curator.next.core.types import Identifier, Text


class TaskAnswerKey(enum.StrEnum):
    """Name the response keys of the fixed task questions.

    A defect answer key equal to one would collide in the response JSON, so the question rejects it.
    """

    BODY_TYPE_CATEGORY = "human content type"
    TASK_NAME = "tasks"
    TASK_DESCRIPTION = "task_description"
    SUBTASK_NAME = "subtasks"


class DefectQuestion(ConfigSection):
    """Ask one yes-or-no question about a clip."""

    id: Identifier = Field(description="Lowercase identifier used as the field name in defect_answers.")
    answer_key: str = Field(
        min_length=1,
        pattern=r'^[^"\\\x00-\x1f]+$',
        description=(
            "Exact JSON key for the model's answer. Double quotes, backslashes and control characters are not "
            f"allowed, and the fixed task keys are reserved: {', '.join(sorted(TaskAnswerKey))}."
        ),
    )
    text: Text = Field(description="Question text without numbering or indentation.")

    @field_validator("answer_key")
    @classmethod
    def _not_reserved(cls, answer_key: str) -> str:
        if answer_key in TaskAnswerKey:
            msg = f"Reserved defect answer key: {answer_key!r}"
            raise ValueError(msg)
        return answer_key


def _require_distinct_questions(questions: tuple[DefectQuestion, ...]) -> tuple[DefectQuestion, ...]:
    ids: set[str] = set()
    answer_keys: set[str] = set()
    for question in questions:
        if question.id in ids:
            msg = f"Duplicate defect question id: {question.id!r}"
            raise ValueError(msg)
        if question.answer_key in answer_keys:
            msg = f"Duplicate defect answer key: {question.answer_key!r}"
            raise ValueError(msg)
        ids.add(question.id)
        answer_keys.add(question.answer_key)
    return questions


def _require_at_least_one_question(questions: tuple[DefectQuestion, ...]) -> tuple[DefectQuestion, ...]:
    if not questions:
        msg = "At least one defect question is required"
        raise ValueError(msg)
    return questions


def _as_tuple(value: object) -> object:
    # YAML and JSON give lists; storing a tuple prevents in-place changes to a frozen config.
    return tuple(value) if isinstance(value, list) else value


# At least one question: Lance cannot write an empty struct column that holds nulls, and error rows store null answers.
DefectQuestionSet = Annotated[
    tuple[DefectQuestion, ...],
    # The minimum is checked after validation, not by Field(min_length=1): on a tuple that adds a second, misleading
    # too_short error when every question fails. json_schema_extra still publishes minItems.
    Field(
        json_schema_extra={"minItems": 1},
        description=(
            "Defect questions in prompt and answer field order. Adding, removing, renaming or reordering a question "
            "changes the prompt and the defect_answers struct type."
        ),
    ),
    BeforeValidator(_as_tuple),
    AfterValidator(_require_at_least_one_question),
    AfterValidator(_require_distinct_questions),
]


def answers_type(questions: Sequence[DefectQuestion]) -> pa.StructType:
    """Return the ordered defect_answers struct; null means no usable yes-or-no answer.

    ``questions`` must be a validated ``DefectQuestionSet``: Arrow accepts an empty struct and repeated field
    names, so neither is checked here.
    """
    return pa.struct([pa.field(question.id, pa.bool_(), nullable=True) for question in questions])


# Kept byte-exact, typos included: editing a text changes the model input.
DEFAULT_DEFECT_QUESTIONS: Final[tuple[DefectQuestion, ...]] = (
    DefectQuestion(
        id="slideshow",
        answer_key="slideshow",
        text=(
            "Is this a slideshow (e.g., only showing static images, animated text / image, etc.)\n"
            "or a video with slide transitions?"
        ),
    ),
    DefectQuestion(
        id="synthetic_video",
        answer_key="synthetic video",
        text=(
            "Is this a synthetic video (e.g., screen recording, motion graphics, AI-generated video,\n"
            "stop motion, slideshow, etc.)\n"
            "as opposed to a video captured by an optical camera sensor?"
        ),
    ),
    DefectQuestion(
        id="visual_filter",
        answer_key="visual filter",
        text=(
            "Does this video have visual filters (e.g., editing properties\n"
            "like grain, noise, saturation, color, aliasing, simulated weather effect, etc.)?"
        ),
    ),
    DefectQuestion(
        id="post_production_text",
        answer_key="post-production text",
        text=(
            "Does this video have text overlaid in post-production "
            "(e.g., watermark, subtitles, logo, graphics, etc.)?\n"
            "Text that is part of the original video content is not considered as post-production text."
        ),
    ),
    DefectQuestion(
        id="video_in_video",
        answer_key="video in video",
        text="Is this video a video in video (e.g., video overlay/collage, etc.)?",
    ),
    DefectQuestion(
        id="photographic_artifacts",
        answer_key="photographic artifacts",
        text=(
            "Does this video have bad photographic artifacts(e.g., over/under exposure, lens flare, poor focus, etc.)?"
        ),
    ),
    DefectQuestion(
        id="distorted_view",
        answer_key="distorted view",
        text="Does this video have distorted view (e.g., fisheye effect form wide field of view)?",
    ),
    DefectQuestion(
        id="rotated_view",
        answer_key="rotated view",
        text="Is the video rotated to an uncommon view?",
    ),
    DefectQuestion(
        id="low_resolution",
        answer_key="low resolution",
        text="Does this video have low resolution or is it blurry for all or some of the frames?",
    ),
    DefectQuestion(
        id="blurred_region",
        answer_key="blurred region",
        text=(
            "Does this video contain any blurred or pixelated region\n"
            "(e.g., on specific human faces or objects, background, logo region, etc.)?"
        ),
    ),
    DefectQuestion(
        id="little_scene_dynamics",
        answer_key="little scene dynamics",
        text="Does this video mainly involve camera movement and little scene dynamics?",
    ),
    DefectQuestion(
        id="abrupt_camera_motion",
        answer_key="abrupt camera motion",
        text=(
            "Does this video contain abrupt / very large camera motion or camera shake (e.g., in some\n"
            "frames the camera is moving or rotated so fast that you cannot see clearly what's happening)."
        ),
    ),
    DefectQuestion(
        id="fast_zoom",
        answer_key="fast zoom",
        text="Does this video involve fast zoom in or zoom out of the camera?",
    ),
    DefectQuestion(
        id="camera_zoom",
        answer_key="camera zoom",
        text=(
            "Does this video involve camera zoom (e.g., zoom in or zoom out of the camera, "
            "can be either fast or slow zooming)?"
        ),
    ),
    DefectQuestion(
        id="unnatural_speed",
        answer_key="unnatural speed",
        text="Does this video have unnatural speed (e.g., slow motion, time lapse, frame skipping, etc.)?",
    ),
    DefectQuestion(
        id="black_border",
        answer_key="black border",
        text=(
            "Does this video have black borders (e.g., letterboxing, pillarboxing, "
            "or any black bars around the edges of the frame)?"
        ),
    ),
)
