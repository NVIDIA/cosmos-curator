# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Derive selection verdicts without changing the stored annotation."""

import enum
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Final

from cosmos_curator.next.recipes.video_task_annotate.contracts import AnnotationStatus

_DEFAULT_REJECT_CRITERIA: Final = (
    "slideshow",
    "synthetic_video",
    "visual_filter",
    "post_production_text",
    "video_in_video",
    "photographic_artifacts",
    "distorted_view",
    "rotated_view",
    "low_resolution",
    "blurred_region",
    "abrupt_camera_motion",
    "fast_zoom",
    "camera_zoom",
    "unnatural_speed",
    "black_border",
)
REJECT_CRITERIA: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "default": _DEFAULT_REJECT_CRITERIA,
        "no_filter_post_production_text": tuple(
            criterion for criterion in _DEFAULT_REJECT_CRITERIA if criterion != "post_production_text"
        ),
    }
)


class TaskVerdict(enum.StrEnum):
    """Name the selection outcomes derived from task annotations."""

    KEEP = "keep"
    REJECT = "reject"
    UNDETERMINED = "undetermined"


def build_verdict(
    *, question_ids: Iterable[str], reject_criteria: Iterable[str]
) -> Callable[[Mapping[str, object]], TaskVerdict]:
    """Bind reject criteria to a table's question IDs and return a per-row evaluator.

    The evaluator reads canonical annotation rows. A true reject answer takes
    precedence over missing task text. An error row or a row without an answer
    mapping is undetermined.

    Raises:
        ValueError: If any criterion is absent from the table's question IDs.

    """
    criteria = tuple(reject_criteria)
    unknown = set(criteria).difference(question_ids)
    if unknown:
        msg = f"unknown reject criterion IDs: {', '.join(sorted(unknown))}"
        raise ValueError(msg)

    def evaluate(row: Mapping[str, object]) -> TaskVerdict:
        metadata = row.get("task_annotation_metadata")
        if not isinstance(metadata, Mapping) or metadata.get("status") != AnnotationStatus.SUCCESS:
            return TaskVerdict.UNDETERMINED
        # A caller may skip terminal validation; never keep a row without an answer mapping.
        answers = row.get("defect_answers")
        if not isinstance(answers, Mapping):
            return TaskVerdict.UNDETERMINED
        if any(answers.get(criterion) is True for criterion in criteria):
            return TaskVerdict.REJECT
        if row.get("task_name") is None or row.get("subtask_name") is None:
            return TaskVerdict.UNDETERMINED
        return TaskVerdict.KEEP

    return evaluate
