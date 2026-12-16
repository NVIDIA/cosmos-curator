# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dependency-light settings for the blockiness frame filter."""

from typing import ClassVar, Literal

from pydantic import Field

from cosmos_curator.next.filters.config_base import FilterDevice, RateSampledFilterConfig


class BlockinessFilterConfig(RateSampledFilterConfig):
    """Score block-compression artifacts and optionally reject above a threshold.

    For each sampled native-resolution frame, the metric compares luminance differences on 4-, 8-, and 16-pixel
    block boundaries against one shared baseline of adjacent differences, then scales the score to a 1280x720
    reference size. The media item's score is the sample-weighted mean; higher scores indicate more visible blocking,
    as in heavily compressed footage. The filter passes at or below ``max_score``; with ``max_score`` unset it
    records the score without deciding. It runs on the CPU inside the host's decode pass.
    """

    device: ClassVar[FilterDevice] = "cpu"
    # Prepared values stay in the decode process, so this filter adds no transported frame payload.
    max_prepared_bytes_per_sample: ClassVar[int] = 0
    # Bump when the metric, scales, weights, normalization, or sampling rule
    # changes scores or decisions for an existing configuration.
    CONTRACT_VERSION: ClassVar[int] = 2

    kind: Literal["blockiness"] = Field(description="Selects the blockiness frame-filter plugin.")
    max_score: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Reject sources whose score is above this value; a score at or below it passes. The score is "
            "normalized to a 1280x720 reference frame size, and a higher score means more visible block "
            "artifacts. Unset records the score without deciding."
        ),
    )

    @property
    def deciding(self) -> bool:
        """Return whether this filter can reject a source."""
        return self.max_score is not None

    @property
    def contract(self) -> dict[str, object]:
        """Return every setting that defines blockiness results."""
        return {
            "kind": self.kind,
            "version": self.CONTRACT_VERSION,
            "max_score": self.max_score,
            "algorithm": "multiscale-boundary-interior-v1",
            **self._sampling_contract(),
        }
