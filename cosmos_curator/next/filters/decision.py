# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Combine ordered frame-filter results under the configured decision rule."""

import enum
from collections.abc import Sequence
from typing import assert_never

import attrs

from cosmos_curator.next.filters.config import AtLeastRule, FilterBlockConfig, FrameFilterConfig
from cosmos_curator.next.filters.contracts import FilterRejection, FilterResult


class FilterOutcome(enum.StrEnum):
    """Name the combined state of an ordered frame-filter decision.

    Hosts branch on these members. ``undetermined`` means deciding filters
    still owed can change the outcome. ``accept`` and ``reject`` are fixed.
    """

    UNDETERMINED = "undetermined"
    ACCEPT = "accept"
    REJECT = "reject"


@attrs.frozen
class FilterDecision:
    """Represent the combined outcome and its rejecting filter, if any.

    ``rejection`` is set only for ``REJECT``. It names the first failed deciding
    filter in configured order. Accept and undetermined leave it null.
    """

    outcome: FilterOutcome
    rejection: FilterRejection | None = None


def decide(results: Sequence[FilterResult], block: FilterBlockConfig) -> FilterDecision:
    """Combine available results and stop when remaining filters cannot change the outcome.

    Filters run in configured order. Score-only filters do not count toward a
    rule. Unless ``evaluate_all`` is set, acceptance or rejection is reported as
    soon as filters still owed cannot change it. Rejection names the first
    failed deciding filter in configured order.
    """
    by_name = {result.name: result for result in results}
    # evaluate_all waits for every configured filter, score-only included,
    # before the outcome is allowed to become final.
    if block.evaluate_all and len(by_name) < len(block.filters):
        return FilterDecision(FilterOutcome.UNDETERMINED)

    deciding = [config.name for config in block.filters if config.deciding]
    passed = sum(1 for name in deciding if name in by_name and by_name[name].passed is True)
    failed = [name for name in deciding if name in by_name and by_name[name].passed is False]
    owed = sum(1 for name in deciding if name not in by_name)
    # all_pass needs every deciding filter, any_pass needs one, at_least needs
    # its count. Score-only filters are absent from deciding.
    match block.decision:
        case "all_pass":
            needed = len(deciding)
        case "any_pass":
            needed = 1
        case AtLeastRule(at_least=at_least):
            needed = at_least
        case _:
            assert_never(block.decision)

    if passed >= needed:
        return FilterDecision(FilterOutcome.ACCEPT)
    if passed + owed < needed:
        # The shortfall is a recorded failure: owed filters cannot close it, so
        # failed is non-empty. The first failure in configured order is the reason.
        return FilterDecision(FilterOutcome.REJECT, FilterRejection(failed[0]))
    return FilterDecision(FilterOutcome.UNDETERMINED)


def should_evaluate(
    config: FrameFilterConfig,
    results: Sequence[FilterResult],
    block: FilterBlockConfig,
) -> bool:
    """Return whether a filter still owes a result for this media item.

    Deciding filters run until the rule is fixed. Score-only filters also run on
    accepted sources so their measurement is recorded. Nothing runs after a
    rejection unless ``evaluate_all`` requests every configured result. A filter
    that already has a result owes none.
    """
    if any(result.name == config.name for result in results):
        return False
    if block.evaluate_all:
        return True
    outcome = decide(results, block).outcome
    match outcome:
        case FilterOutcome.REJECT:
            return False
        case FilterOutcome.ACCEPT:
            return not config.deciding
        case FilterOutcome.UNDETERMINED:
            return True
        case _:
            assert_never(outcome)
