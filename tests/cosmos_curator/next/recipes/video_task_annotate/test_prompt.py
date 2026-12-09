# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pin the video task annotation prompt format."""

from cosmos_curator.next.recipes.video_task_annotate.prompt import build_prompt
from cosmos_curator.next.recipes.video_task_annotate.questions import DEFAULT_DEFECT_QUESTIONS, DefectQuestion

# The exact prompt the default question set must reproduce.
DEFAULT_PROMPT_GOLDEN = (
    "Can you answer the following questions about this video:\n"
    "        1. Is this a slideshow (e.g., only showing static images, animated text / image, etc.)\n"
    "        or a video with slide transitions?\n"
    "        2. Is this a synthetic video (e.g., screen recording, motion graphics, AI-generated video,\n"
    "        stop motion, slideshow, etc.)\n"
    "        as opposed to a video captured by an optical camera sensor?\n"
    "        3. Does this video have visual filters (e.g., editing properties\n"
    "        like grain, noise, saturation, color, aliasing, simulated weather effect, etc.)?\n"
    "        4. Does this video have text overlaid in post-production (e.g., watermark, subtitles, logo, "
    "graphics, etc.)?\n"
    "        Text that is part of the original video content is not considered as post-production text.\n"
    "        5. Is this video a video in video (e.g., video overlay/collage, etc.)?\n"
    "        6. Does this video have bad photographic artifacts(e.g., over/under exposure, lens flare, "
    "poor focus, etc.)?\n"
    "        7. Does this video have distorted view (e.g., fisheye effect form wide field of view)?\n"
    "        8. Is the video rotated to an uncommon view?\n"
    "        9. Does this video have low resolution or is it blurry for all or some of the frames?\n"
    "        10. Does this video contain any blurred or pixelated region\n"
    "        (e.g., on specific human faces or objects, background, logo region, etc.)?\n"
    "        11. Does this video mainly involve camera movement and little scene dynamics?\n"
    "        12. Does this video contain abrupt / very large camera motion or camera shake (e.g., in "
    "some\n"
    "        frames the camera is moving or rotated so fast that you cannot see clearly what's "
    "happening).\n"
    "        13. Does this video involve fast zoom in or zoom out of the camera?\n"
    "        14. Does this video involve camera zoom (e.g., zoom in or zoom out of the camera, can be "
    "either fast or slow zooming)?\n"
    "        15. Does this video have unnatural speed (e.g., slow motion, time lapse, frame skipping, "
    "etc.)?\n"
    "        16. Does this video have black borders (e.g., letterboxing, pillarboxing, or any black bars "
    "around the edges of the frame)?\n"
    "        17. What type of human content is primarily shown in this video?\n"
    '        (a) "body" - showing a complete or substantial portion of a person\'s body, e.g., face + '
    "upper body or face + fullbody.\n"
    '        (b) "hand_only" - showing primarily both hands.\n'
    '        (c) "other" - no human content visible, or only other isolated body parts?\n'
    "        18. Please describe the main task shown in the video using a short phrase in "
    "**snake_case**: use **lowercase words joined by underscores (_) only**, never spaces.\n"
    '            Examples: "cleaning_trays", "arranging_wooden_planks". Do not write "repairing '
    'electronics" or "Repairing Electronics"\u2014use underscores between words.\n'
    "        19. Provide a concise summary of the main activity or purpose of this video in **exactly "
    "one English sentence**.\n"
    "            Rules: use a single sentence only (one period ending the answer); do not add a second "
    "sentence;\n"
    "            do not chain two independent clauses with a semicolon as if they were two sentences; if "
    'you need more detail, put it in "subtasks" (question 20), not here.\n'
    "        20. In **3 to 5 complete English sentences**, summarize the key steps, actions, and events "
    "in chronological order (beginning \u2192 middle \u2192 end), including setting or context when helpful.\n"
    '            Rules for the "subtasks" field: you must always output a real paragraph here\u2014**never** '
    'the literal text "NULL", "N/A", "none", "unknown", or an empty string. If the clip is ambiguous or '
    "very short, still write at least **3 short sentences** describing what is visible.\n"
    "\n"
    "        Answer format:\n"
    "        {\n"
    '        "slideshow": "yes" or "no",\n'
    '        "synthetic video": "yes" or "no",\n'
    '        "visual filter": "yes" or "no",\n'
    '        "post-production text": "yes" or "no",\n'
    '        "video in video": "yes" or "no",\n'
    '        "photographic artifacts": "yes" or "no",\n'
    '        "distorted view": "yes" or "no",\n'
    '        "rotated view": "yes" or "no",\n'
    '        "low resolution": "yes" or "no",\n'
    '        "blurred region": "yes" or "no",\n'
    '        "little scene dynamics": "yes" or "no",\n'
    '        "abrupt camera motion": "yes" or "no",\n'
    '        "fast zoom": "yes" or "no",\n'
    '        "camera zoom": "yes" or "no",\n'
    '        "unnatural speed": "yes" or "no",\n'
    '        "black border": "yes" or "no",\n'
    '        "human content type": "body" or "hand_only" or "other",\n'
    '        "tasks": "cleaning_trays",\n'
    '        "task_description": "A person thoroughly cleans several trays by scrubbing, rinsing, and '
    'drying them in a kitchen.",\n'
    '        "subtasks": "A person stands at a kitchen counter with several dirty trays. They rinse the '
    "trays under running water, then scrub them with dish soap and a brush, working corners and edges "
    "carefully. After another rinse to remove soap, they dry each tray with a towel. The cleaned trays "
    'are stacked neatly on the counter."\n'
    "\n"
    "}"
)


def test_default_prompt_matches_pinned_bytes() -> None:
    """Pin the default prompt bytes, including all whitespace."""
    assert build_prompt(DEFAULT_DEFECT_QUESTIONS) == DEFAULT_PROMPT_GOLDEN


def test_fixed_questions_follow_custom_question_numbers() -> None:
    """Continue numbering and refer to the renumbered subtasks question."""
    questions = [
        DefectQuestion(id="glare", answer_key="glare", text="Is there glare?"),
        DefectQuestion(id="shake", answer_key="shake", text="Is there camera shake?"),
    ]
    prompt = build_prompt(questions)
    assert "\n        3. What type of human content" in prompt
    assert "\n        4. Please describe the main task" in prompt
    assert "\n        5. Provide a concise summary" in prompt
    assert "\n        6. In **3 to 5 complete English sentences**" in prompt
    assert '"subtasks" (question 6)' in prompt
