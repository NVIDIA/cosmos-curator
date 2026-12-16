# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define the fixed sampling and model identity for aesthetic scores."""

from typing import ClassVar, Literal

from pydantic import Field

from cosmos_curator.models.clip_preprocessing import CLIP_IMAGE_SIZE
from cosmos_curator.models.registry import resolve_registered_model
from cosmos_curator.next.filters.config_base import FilterDevice, RateSampledFilterConfig

AESTHETIC_MODEL_KEYS = ("clip_vit", "aesthetic_scorer")


class AestheticFilterConfig(RateSampledFilterConfig):
    """Score the minimum CLIP aesthetic prediction at one sample per second."""

    device: ClassVar[FilterDevice] = "gpu"
    max_prepared_bytes_per_sample: ClassVar[int] = CLIP_IMAGE_SIZE**2 * 3
    # Bump when the preprocessing, inference or reduction can change the score.
    CONTRACT_VERSION: ClassVar[int] = 1

    kind: Literal["aesthetic"] = Field(description="Select the score-only CLIP aesthetic scorer.")
    sample_fps: float = Field(default=1.0, ge=1.0, le=1.0, description="Fixed sampling rate for aesthetic scoring.")
    min_samples: None = Field(default=None, description="Aesthetic scoring does not raise the base sampling rate.")

    @property
    def deciding(self) -> bool:
        """Return false: aesthetic scoring never makes an acceptance decision."""
        return False

    @property
    def contract(self) -> dict[str, object]:
        """Bind the score to its sampling, algorithm, and registered checkpoint revisions."""
        models = tuple(resolve_registered_model(key) for key in AESTHETIC_MODEL_KEYS)
        return {
            "kind": self.kind,
            "version": self.CONTRACT_VERSION,
            "models": [(model.key, model.model_id, model.revision, model.precision) for model in models],
            "reduction": "min",
            **self._sampling_contract(),
        }
