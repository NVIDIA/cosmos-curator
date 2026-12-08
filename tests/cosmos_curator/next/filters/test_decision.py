# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Combined frame-filter decisions and early evaluation boundaries."""

from collections.abc import Sequence

import pytest

from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.config import AtLeastRule, FilterBlockConfig
from cosmos_curator.next.filters.contracts import FilterRejection, FilterResult
from cosmos_curator.next.filters.decision import FilterOutcome, decide, should_evaluate


def _filter(name: str, *, deciding: bool = True) -> BlockinessFilterConfig:
    return BlockinessFilterConfig(
        kind="blockiness",
        name=name,
        sample_fps=0.2,
        max_score=0.3 if deciding else None,
    )


def _result(name: str, *, passed: bool | None) -> FilterResult:
    return FilterResult(
        name=name,
        kind="blockiness",
        passed=passed,
        score=0.1,
    )


@pytest.mark.parametrize(
    ("decision", "filter_count", "results", "expected"),
    [
        ("all_pass", 2, [_result("first", passed=True)], FilterOutcome.UNDETERMINED),
        (
            "all_pass",
            2,
            [_result("first", passed=True), _result("second", passed=True)],
            FilterOutcome.ACCEPT,
        ),
        ("all_pass", 2, [_result("first", passed=False)], FilterOutcome.REJECT),
        ("any_pass", 2, [_result("first", passed=False)], FilterOutcome.UNDETERMINED),
        (
            "any_pass",
            2,
            [_result("first", passed=False), _result("second", passed=True)],
            FilterOutcome.ACCEPT,
        ),
        (
            "any_pass",
            2,
            [_result("first", passed=False), _result("second", passed=False)],
            FilterOutcome.REJECT,
        ),
        (
            AtLeastRule(at_least=2),
            3,
            [_result("first", passed=True), _result("second", passed=False)],
            FilterOutcome.UNDETERMINED,
        ),
        (
            AtLeastRule(at_least=2),
            3,
            [_result("first", passed=True), _result("second", passed=True)],
            FilterOutcome.ACCEPT,
        ),
        (
            AtLeastRule(at_least=2),
            3,
            [
                _result("first", passed=True),
                _result("second", passed=False),
                _result("third", passed=False),
            ],
            FilterOutcome.REJECT,
        ),
    ],
)
def test_decision_rules_stop_when_the_outcome_is_fixed(
    decision: str | AtLeastRule,
    filter_count: int,
    results: Sequence[FilterResult],
    expected: FilterOutcome,
) -> None:
    """Accept or reject exactly when results still owed cannot change the rule."""
    filters = (_filter("first"), _filter("second"), _filter("third"))[:filter_count]
    block = FilterBlockConfig(decision=decision, filters=filters)
    assert decide(results, block).outcome is expected


def test_rejection_names_the_first_failed_filter_in_configured_order() -> None:
    """Result arrival order does not change the persisted rejection reason."""
    block = FilterBlockConfig(filters=(_filter("first"), _filter("second")))
    decision = decide(
        [_result("second", passed=False), _result("first", passed=False)],
        block,
    )
    assert decision.rejection == FilterRejection("first")


def test_score_only_results_do_not_count_toward_a_rule() -> None:
    """A score-only result neither satisfies nor fails an outstanding decision."""
    block = FilterBlockConfig(decision="any_pass", filters=(_filter("deciding"), _filter("score", deciding=False)))
    assert decide([_result("score", passed=None)], block).outcome is FilterOutcome.UNDETERMINED


def test_evaluate_all_defers_a_known_rejection_until_every_filter_runs() -> None:
    """Diagnostic evaluation keeps the combined outcome open until all results exist."""
    block = FilterBlockConfig(evaluate_all=True, filters=(_filter("first"), _filter("second")))
    assert decide([_result("first", passed=False)], block).outcome is FilterOutcome.UNDETERMINED
    decision = decide(
        [_result("first", passed=False), _result("second", passed=True)],
        block,
    )
    assert decision.outcome is FilterOutcome.REJECT


def test_filter_outcome_preserves_published_string_values() -> None:
    """The shared enum keeps the strings exposed by the earlier decision contract."""
    assert {outcome.name: outcome.value for outcome in FilterOutcome} == {
        "UNDETERMINED": "undetermined",
        "ACCEPT": "accept",
        "REJECT": "reject",
    }


@pytest.mark.parametrize(
    ("evaluate_all", "results", "expected_owed"),
    [
        (False, [_result("first", passed=True), _result("score", passed=None)], ["third"]),
        (True, [_result("first", passed=True), _result("score", passed=None)], ["third"]),
        (
            False,
            [_result("first", passed=True), _result("score", passed=None), _result("third", passed=True)],
            [],
        ),
    ],
    ids=["rule-open", "evaluate-all", "accepted"],
)
def test_only_filters_without_a_result_are_still_owed(
    *,
    evaluate_all: bool,
    results: Sequence[FilterResult],
    expected_owed: list[str],
) -> None:
    """A filter that already reported is not scheduled again, whatever else is still owed."""
    filters = (_filter("first"), _filter("score", deciding=False), _filter("third"))
    block = FilterBlockConfig(evaluate_all=evaluate_all, filters=filters)
    assert [config.name for config in filters if should_evaluate(config, results, block)] == expected_owed


def test_score_only_filter_runs_after_acceptance() -> None:
    """An accepted source still records every configured score-only measurement."""
    deciding, score_only = _filter("deciding"), _filter("score", deciding=False)
    block = FilterBlockConfig(filters=(deciding, score_only))
    assert should_evaluate(score_only, [_result("deciding", passed=True)], block)


def test_no_filter_runs_after_rejection() -> None:
    """Early rejection avoids later deciding and score-only work."""
    first, second = _filter("first"), _filter("second", deciding=False)
    block = FilterBlockConfig(filters=(first, second))
    assert not should_evaluate(second, [_result("first", passed=False)], block)


def test_deciding_filter_does_not_run_after_acceptance() -> None:
    """An any-pass rule stops deciding work after its first pass."""
    first, second = _filter("first"), _filter("second")
    block = FilterBlockConfig(decision="any_pass", filters=(first, second))
    assert not should_evaluate(second, [_result("first", passed=True)], block)


def test_a_score_only_block_evaluates_its_filters() -> None:
    """All-pass with no deciding filters accepts but still owes configured scores."""
    score_only = _filter("score", deciding=False)
    block = FilterBlockConfig(filters=(score_only,))
    assert should_evaluate(score_only, [], block)


def test_evaluate_all_runs_filters_after_rejection() -> None:
    """Explicit diagnostic evaluation overrides early stopping."""
    first, second = _filter("first"), _filter("second")
    block = FilterBlockConfig(evaluate_all=True, filters=(first, second))
    assert should_evaluate(second, [_result("first", passed=False)], block)
