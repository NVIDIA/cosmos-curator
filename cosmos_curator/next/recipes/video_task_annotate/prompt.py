# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render ordered defect questions, fixed task questions, and the model's answer format."""

from collections.abc import Sequence
from typing import Final

from cosmos_curator.next.recipes.video_task_annotate.parser import BodyTypeCategory
from cosmos_curator.next.recipes.video_task_annotate.questions import DefectQuestion, TaskAnswerKey

# Bump whenever fixed text, prompt rendering, or a TaskAnswerKey or BodyTypeCategory value changes:
# versions keep results produced under different rules distinguishable.
PROMPT_VERSION: Final = "task_annotation_v1"


def build_prompt(questions: Sequence[DefectQuestion]) -> str:
    """Build the annotation prompt with the configured questions first."""
    human_content_number = len(questions) + 1
    subtasks_number = human_content_number + 3
    defect_questions = "".join(
        f"        {number}. {question.text.replace('\n', '\n        ')}\n"
        for number, question in enumerate(questions, 1)
    )
    defect_answer_format = "".join(f'        "{question.answer_key}": "yes" or "no",\n' for question in questions)
    return (
        "Can you answer the following questions about this video:\n"
        f"{defect_questions}"
        f"        {human_content_number}. What type of human content is primarily shown in this video?\n"
        f'        (a) "{BodyTypeCategory.BODY}" - showing a complete or substantial portion of a person\'s body, e.g., '
        "face + "
        "upper body or face + fullbody.\n"
        f'        (b) "{BodyTypeCategory.HAND_ONLY}" - showing primarily both hands.\n'
        f'        (c) "{BodyTypeCategory.OTHER}" - no human content visible, or only other isolated body parts?\n'
        f"        {human_content_number + 1}. Please describe the main task shown in the video using a short phrase in "
        "**snake_case**: use **lowercase words joined by underscores (_) only**, never spaces.\n"
        '            Examples: "cleaning_trays", "arranging_wooden_planks". Do not write "repairing '
        'electronics" or "Repairing Electronics"\u2014use underscores between words.\n'
        f"        {human_content_number + 2}. Provide a concise summary of the main activity or purpose of this video "
        "in **exactly one English sentence**.\n"
        "            Rules: use a single sentence only (one period ending the answer); do not add a second sentence;\n"
        "            do not chain two independent clauses with a semicolon as if they were two sentences; if "
        f'you need more detail, put it in "{TaskAnswerKey.SUBTASK_NAME}" (question {subtasks_number}), not here.\n'
        f"        {subtasks_number}. In **3 to 5 complete English sentences**, summarize the key steps, actions, and "
        "events in chronological order (beginning \u2192 middle \u2192 end), including setting or context "
        "when helpful.\n"
        f'            Rules for the "{TaskAnswerKey.SUBTASK_NAME}" field: you must always output a real paragraph '
        'here\u2014**never** the literal text "NULL", "N/A", "none", "unknown", or an empty string. If the clip is '
        "ambiguous or very short, still write at least **3 short sentences** describing what is visible.\n"
        "\n"
        "        Answer format:\n"
        "        {\n"
        f"{defect_answer_format}"
        f'        "{TaskAnswerKey.BODY_TYPE_CATEGORY}": '
        f'"{BodyTypeCategory.BODY}" or "{BodyTypeCategory.HAND_ONLY}" or "{BodyTypeCategory.OTHER}",\n'
        f'        "{TaskAnswerKey.TASK_NAME}": "cleaning_trays",\n'
        f'        "{TaskAnswerKey.TASK_DESCRIPTION}": "A person thoroughly cleans several trays by scrubbing, '
        'rinsing, and drying them in a kitchen.",\n'
        f'        "{TaskAnswerKey.SUBTASK_NAME}": "A person stands at a kitchen counter with several dirty trays. '
        "They rinse the trays under running water, then scrub them with dish soap and a brush, working corners "
        "and edges carefully. After another rinse to remove soap, they dry each tray with a towel. The cleaned "
        'trays are stacked neatly on the counter."\n'
        "\n"
        "}"
    )
