# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dependency-light settings for the RTMDet object-presence frame filter."""

from typing import Annotated, ClassVar, Literal

from pydantic import BeforeValidator, Field, field_validator

from cosmos_curator.models.rtmdet_identity import (
    COCO_CLASSES,
    RTMDET_CHECKPOINT_SHA256,
    RTMDET_INPUT_SIZE,
    RTMDET_MODEL_KEY,
    RTMDET_SCORE_THRESHOLD,
    coco_label_indices,
)
from cosmos_curator.next.filters.config_base import FilterDevice, RateSampledFilterConfig, list_to_tuple


class ObjectPresenceFilterConfig(RateSampledFilterConfig):
    """Count configured COCO objects and optionally require their presence.

    Runs the RTMDet-m detector on each sampled frame and uses its count for ``classes`` above ``min_score``.
    The source score is the sample-weighted share of grid points with at least one counted
    object, so it keeps sources where the target appears over enough of the footage rather than in one frame.
    The detector's COCO label set is closed, so a category outside it needs new detector weights or a new
    filter kind.

    ``min_score`` selects detections; ``min_ratio`` selects sources from the
    weighted sample-grid presence. Lowering either favors recall at a precision
    cost, and lowering the ratio also admits more object-absent footage.
    """

    device: ClassVar[FilterDevice] = "gpu"
    # A square source reaches 640x640 BGR. Padding to the network input happens
    # inside the detector, so this ceiling is the resized frame, not the pad.
    max_prepared_bytes_per_sample: ClassVar[int] = RTMDET_INPUT_SIZE * RTMDET_INPUT_SIZE * 3
    # Bump when preprocessing, postprocessing, counting, or sampling changes
    # results for the same checkpoint and configuration.
    CONTRACT_VERSION: ClassVar[int] = 1

    kind: Literal["object_presence"] = Field(description="Selects the object-presence frame-filter plugin.")
    classes: Annotated[tuple[str, ...], BeforeValidator(list_to_tuple)] = Field(
        json_schema_extra={"minItems": 1, "uniqueItems": True, "items": {"type": "string", "enum": list(COCO_CLASSES)}},
        description=(
            "One or more distinct COCO category names to count, for example person or car. A detection of any listed "
            "category counts as an object."
        ),
    )
    min_score: float = Field(
        ge=RTMDET_SCORE_THRESHOLD,
        lt=1,
        allow_inf_nan=False,
        description=(
            "Per-detection confidence cutoff. Count scores strictly above this value. Lower values favor recall at "
            "a precision cost. Must be at least the RTMDet postprocessing cutoff."
        ),
    )
    min_ratio: float | None = Field(
        default=None,
        gt=0,
        le=1,
        allow_inf_nan=False,
        description=(
            "Minimum weighted share of sampled grid points with at least one counted object. Lower values retain "
            "more marginal sources but also more footage dominated by frames without the target object. Unset "
            "records a score without deciding."
        ),
    )

    @field_validator("classes")
    @classmethod
    def _coco_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            msg = "classes must contain at least one COCO category"
            raise ValueError(msg)
        if len(set(value)) != len(value):
            msg = f"classes must be distinct; got {list(value)}"
            raise ValueError(msg)
        coco_label_indices(value)
        return tuple(sorted(value))

    @property
    def deciding(self) -> bool:
        """Return whether this filter can reject a source."""
        return self.min_ratio is not None

    @property
    def contract(self) -> dict[str, object]:
        """Return every setting that defines object-presence results."""
        return {
            "kind": self.kind,
            "version": self.CONTRACT_VERSION,
            "model": {"key": RTMDET_MODEL_KEY, "sha256": RTMDET_CHECKPOINT_SHA256},
            "classes": list(self.classes),
            "min_score": self.min_score,
            "min_ratio": self.min_ratio,
            "count_rule": "at-least-one-object-v1",
            "input": "keep-ratio-640-pad-114-bgr-v1",
            "postprocess": "rtmdet-coco-reference-v1",
            **self._sampling_contract(),
        }
