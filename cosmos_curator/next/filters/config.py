# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dependency-light settings for an ordered block of frame filters and how it decides.

Each filter's own settings live beside its plugin;
this module unions them into ``FrameFilterConfig`` and owns the rule combining their
results. A host validates these settings on the driver before media or model dependencies
load, so every module reachable from here stays import-light: the runtime plugins live
outside it. ``gates.SourceGatesConfig`` configures the separate metadata gates.
"""

from collections import Counter
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.filters.aesthetic.config import AestheticFilterConfig
from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.config_base import FrozenConfig, list_to_tuple
from cosmos_curator.next.filters.motion.config import MotionFilterConfig
from cosmos_curator.next.filters.object_presence.config import ObjectPresenceFilterConfig

# Add each built-in plugin's config to this discriminated union when it ships.
type FrameFilterConfig = Annotated[
    AestheticFilterConfig | BlockinessFilterConfig | MotionFilterConfig | ObjectPresenceFilterConfig,
    Field(discriminator="kind"),
]


class AtLeastRule(FrozenConfig):
    """Accept when at least ``at_least`` deciding filters pass."""

    at_least: int = Field(
        ge=1,
        description="How many deciding filters must pass. Cannot exceed how many filters can reject.",
    )


# all_pass needs every deciding filter, any_pass needs one, and at_least needs
# its count. Score-only filters count toward none of these. The approved hosts
# need only these count-based rules; add an expression language if a host later
# needs combinations such as ``a and (b or c)``.
type FilterDecisionRule = Literal["all_pass", "any_pass"] | AtLeastRule


class FilterBlockConfig(FrozenConfig):
    """Configure an ordered set of filters and the rule combining their results.

    Order chooses the rejection reason and where evaluation stops. A dotted
    override cannot address one list entry; it replaces the complete list.
    """

    decision: FilterDecisionRule = Field(
        default="all_pass",
        description=(
            "How deciding filters combine. all_pass needs every one, any_pass needs one, "
            "and at_least needs that many. Score-only filters count toward none of these."
        ),
    )
    evaluate_all: bool = Field(
        default=False,
        description="Run every configured filter even after the outcome is already fixed.",
    )
    filters: tuple[FrameFilterConfig, ...] = Field(
        # Publish the non-empty constraint while checking it after element
        # validation, so one malformed filter reports only its field error.
        json_schema_extra={"minItems": 1},
        description=(
            "Frame filters to run in configured order. Evaluation, persisted results, and rejection reasons follow "
            "that same order."
        ),
    )

    _filters_as_tuple = field_validator("filters", mode="before")(list_to_tuple)

    @field_validator("filters")
    @classmethod
    def _non_empty(cls, value: tuple[FrameFilterConfig, ...]) -> tuple[FrameFilterConfig, ...]:
        if not value:
            msg = "filters must contain at least one filter"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        names = [config.name for config in self.filters]
        repeated = sorted(name for name, count in Counter(names).items() if count > 1)
        if repeated:
            msg = f"filter names must be unique; repeated: {repeated}"
            raise ValueError(msg)
        devices = [config.device for config in self.filters]
        # CPU plugins evaluate during decode, before any GPU stage has a result.
        if "gpu" in devices and "cpu" in devices[devices.index("gpu") :]:
            msg = "list every CPU filter before every GPU filter"
            raise ValueError(msg)
        deciding = sum(config.deciding for config in self.filters)
        if self.decision != "all_pass" and deciding == 0:
            msg = "any_pass and at_least need at least one filter with thresholds"
            raise ValueError(msg)
        if isinstance(self.decision, AtLeastRule) and self.decision.at_least > deciding:
            msg = f"at_least {self.decision.at_least} exceeds the {deciding} deciding filters"
            raise ValueError(msg)
        return self

    @property
    def contract(self) -> dict[str, object]:
        """Return the rule, evaluation mode, and filter contracts in order."""
        decision = self.decision if isinstance(self.decision, str) else self.decision.model_dump()
        return {
            "decision": decision,
            "evaluate_all": self.evaluate_all,
            "filters": [config.contract for config in self.filters],
        }

    def gpu_filters(self) -> tuple[FrameFilterConfig, ...]:
        """Return GPU filters in configured order."""
        return tuple(config for config in self.filters if config.device == "gpu")

    def max_gpu_prepared_bytes(self, max_duration_ns: int) -> int:
        """Return the GPU prepared-frame payload bound for a duration cap.

        ``next.media.spans.validate_display_extent`` establishes the timeline
        precondition before filter sampling. A decode task that prepares GPU-filter
        frames adds this sum to its Ray ``memory=`` reservation, a scheduling hint
        rather than a hard cap.
        """
        return sum(config.max_prepared_bytes(max_duration_ns) for config in self.gpu_filters())


def gpu_filter_names(block: FilterBlockConfig | None) -> tuple[str, ...]:
    """Return configured GPU filter names from validated settings, in configured order."""
    return () if block is None else tuple(config.name for config in block.gpu_filters())
