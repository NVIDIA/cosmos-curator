# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for frame-filter decision and evaluation-scheduling kernels."""

from collections.abc import Mapping, Sequence

from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.config import (
    AtLeastRule,
    FilterBlockConfig,
    FilterDecisionRule,
    FrameFilterConfig,
)
from cosmos_curator.next.filters.contracts import FilterRejection, FilterResult
from cosmos_curator.next.filters.decision import FilterDecision, FilterOutcome, decide, should_evaluate


def _result_for(config: FrameFilterConfig, *, passed: bool | None) -> FilterResult:
    return FilterResult(
        name=config.name,
        kind=config.kind,
        passed=passed if config.deciding else None,
        score=0.5,
    )


def _expected_final_decision(
    block: FilterBlockConfig,
    full_results: Mapping[str, FilterResult],
) -> FilterDecision:
    """Compute the ground-truth final decision over a complete set of results."""
    deciding = [cfg.name for cfg in block.filters if cfg.deciding]
    passed = sum(1 for name in deciding if full_results[name].passed is True)
    failed = [name for name in deciding if full_results[name].passed is False]
    if block.decision == "all_pass":
        accepted = passed == len(deciding)
    elif block.decision == "any_pass":
        accepted = passed >= 1
    else:
        accepted = passed >= block.decision.at_least
    if accepted:
        return FilterDecision(FilterOutcome.ACCEPT, None)
    return FilterDecision(FilterOutcome.REJECT, FilterRejection(failed[0]))


def _simulate_sequential(
    block: FilterBlockConfig,
    full_results: Mapping[str, FilterResult],
) -> list[FilterResult]:
    """Run filters in configured order, evaluating each iff ``should_evaluate`` says it is owed."""
    observed: list[FilterResult] = []
    for cfg in block.filters:
        if should_evaluate(cfg, observed, block):
            observed.append(full_results[cfg.name])
    return observed


@st.composite
def _block_and_outcomes_strategy(
    draw: st.DrawFn,
    *,
    allow_deciding: bool = True,
) -> tuple[FilterBlockConfig, FilterBlockConfig, dict[str, FilterResult]]:
    """Generate paired early-exit / evaluate-all blocks and complete per-filter outcomes."""
    outcome = st.none() | st.booleans() if allow_deciding else st.none()
    outcomes = draw(st.lists(outcome, min_size=1, max_size=8))
    names = draw(st.permutations([f"filter_{idx}" for idx in range(len(outcomes))]))
    filters = tuple(
        BlockinessFilterConfig(
            kind="blockiness", name=name, sample_fps=0.2, max_score=0.3 if passed is not None else None
        )
        for name, passed in zip(names, outcomes, strict=True)
    )
    n_deciding = sum(cfg.deciding for cfg in filters)

    rule: FilterDecisionRule
    if n_deciding == 0:
        rule = "all_pass"
    else:
        rule = draw(
            st.one_of(
                st.just("all_pass"),
                st.just("any_pass"),
                st.integers(min_value=1, max_value=n_deciding).map(lambda k: AtLeastRule(at_least=k)),
            )
        )

    block_early = FilterBlockConfig(decision=rule, evaluate_all=False, filters=filters)
    block_all = FilterBlockConfig(decision=rule, evaluate_all=True, filters=filters)

    full_results = {cfg.name: _result_for(cfg, passed=passed) for cfg, passed in zip(filters, outcomes, strict=True)}
    return block_early, block_all, full_results


@st.composite
def _block_and_partial_subset_strategy(
    draw: st.DrawFn,
) -> tuple[FilterBlockConfig, FilterBlockConfig, list[FilterResult], dict[str, FilterResult]]:
    """Generate blocks, a complete outcome map, and an arbitrarily ordered partial subset."""
    block_early, block_all, full_results = draw(_block_and_outcomes_strategy())
    names = [cfg.name for cfg in block_early.filters]
    subset_names = draw(st.lists(st.sampled_from(names), unique=True))
    partial = [full_results[name] for name in subset_names]
    return block_early, block_all, partial, full_results


@given(case=_block_and_outcomes_strategy())
def test_early_exit_and_evaluate_all_agree_on_verdict_and_first_rejection(
    case: tuple[FilterBlockConfig, FilterBlockConfig, dict[str, FilterResult]],
) -> None:
    """Sequential early-exit and evaluate_all simulations reach identical final verdicts and reasons."""
    block_early, block_all, full_results = case
    expected = _expected_final_decision(block_early, full_results)

    observed_early = _simulate_sequential(block_early, full_results)
    observed_all = _simulate_sequential(block_all, full_results)

    decision_early = decide(observed_early, block_early)
    decision_all = decide(observed_all, block_all)

    assert decision_early == decision_all == expected
    assert decide(observed_all, block_early) == expected
    assert decision_early.outcome in {FilterOutcome.ACCEPT, FilterOutcome.REJECT}
    assert (decision_early.rejection is not None) is (decision_early.outcome is FilterOutcome.REJECT)
    if decision_early.rejection is not None:
        assert FilterRejection.parse(str(decision_early.rejection)) == decision_early.rejection

    # An early verdict and its first rejection must agree with the completed sequence.
    assert [r.name for r in observed_all] == [cfg.name for cfg in block_all.filters]
    undetermined = FilterDecision(FilterOutcome.UNDETERMINED)
    for prefix_len, cfg in enumerate(block_all.filters):
        prefix = observed_all[:prefix_len]
        assert decide(prefix, block_early) in (undetermined, expected)
        assert decide(prefix, block_all) == undetermined
        assert should_evaluate(cfg, prefix, block_all)

    # Early-exit never runs filters after rejection, skips only deciding filters after acceptance,
    # and reaches a fixed point where no filter remains owed.
    seen_early: list[FilterResult] = []
    observed_names = {r.name for r in observed_early}
    for cfg in block_early.filters:
        outcome_before = decide(seen_early, block_early).outcome
        ran = cfg.name in observed_names
        if outcome_before is FilterOutcome.REJECT:
            assert not ran
        elif outcome_before is FilterOutcome.ACCEPT:
            assert ran is (not cfg.deciding)
        else:
            assert ran
        if ran:
            seen_early.append(full_results[cfg.name])

    assert all(not should_evaluate(cfg, observed_early, block_early) for cfg in block_early.filters)
    assert all(not should_evaluate(cfg, observed_all, block_all) for cfg in block_all.filters)


@given(case=_block_and_outcomes_strategy(allow_deciding=False))
def test_zero_deciding_all_pass_block_accepts_and_runs_all_score_only_filters(
    case: tuple[FilterBlockConfig, FilterBlockConfig, dict[str, FilterResult]],
) -> None:
    """An all_pass block with zero deciding filters accepts immediately yet still evaluates every score-only filter."""
    block_early, block_all, full_results = case

    assert decide([], block_early) == FilterDecision(FilterOutcome.ACCEPT, None)
    assert decide([], block_all) == FilterDecision(FilterOutcome.UNDETERMINED, None)

    observed_early = _simulate_sequential(block_early, full_results)
    observed_all = _simulate_sequential(block_all, full_results)

    assert [r.name for r in observed_early] == [cfg.name for cfg in block_early.filters]
    assert observed_early == observed_all
    assert decide(observed_early, block_early) == FilterDecision(FilterOutcome.ACCEPT, None)
    assert decide(observed_all, block_all) == FilterDecision(FilterOutcome.ACCEPT, None)


@given(case=_block_and_partial_subset_strategy())
def test_early_decision_is_sound_and_complete_over_all_future_completions(
    case: tuple[FilterBlockConfig, FilterBlockConfig, list[FilterResult], dict[str, FilterResult]],
) -> None:
    """Early-exit decides ACCEPT or REJECT iff every possible completion agrees on that outcome."""
    block_early, _block_all, partial, _full_results = case
    by_name = {r.name: r for r in partial}

    optimistic = {
        cfg.name: by_name[cfg.name] if cfg.name in by_name else _result_for(cfg, passed=True)
        for cfg in block_early.filters
    }
    pessimistic = {
        cfg.name: by_name[cfg.name] if cfg.name in by_name else _result_for(cfg, passed=False)
        for cfg in block_early.filters
    }
    best = _expected_final_decision(block_early, optimistic)
    worst = _expected_final_decision(block_early, pessimistic)
    # The optimistic completion adds no failures, so it preserves the first failure in configured order.
    expected = best if best.outcome == worst.outcome else FilterDecision(FilterOutcome.UNDETERMINED)
    assert decide(partial, block_early) == expected


@given(case=_block_and_partial_subset_strategy(), data=st.data())
def test_decide_and_should_evaluate_are_invariant_to_result_arrival_order(
    case: tuple[FilterBlockConfig, FilterBlockConfig, list[FilterResult], dict[str, FilterResult]],
    data: st.DataObject,
) -> None:
    """Permuting observed results never changes decide() or should_evaluate()."""
    block_early, block_all, partial, _full_results = case
    permuted: Sequence[FilterResult] = data.draw(st.permutations(partial))

    assert decide(partial, block_early) == decide(permuted, block_early)
    assert decide(partial, block_all) == decide(permuted, block_all)
    for cfg in block_early.filters:
        assert should_evaluate(cfg, partial, block_early) is should_evaluate(cfg, permuted, block_early)
        assert should_evaluate(cfg, partial, block_all) is should_evaluate(cfg, permuted, block_all)


@given(case=_block_and_partial_subset_strategy())
def test_score_only_results_never_alter_early_exit_decision(
    case: tuple[FilterBlockConfig, FilterBlockConfig, list[FilterResult], dict[str, FilterResult]],
) -> None:
    """Adding or removing score-only results leaves early-exit decisions unchanged."""
    block_early, _block_all, partial, full_results = case
    deciding_names = {cfg.name for cfg in block_early.filters if cfg.deciding}

    without_scores = [r for r in partial if r.name in deciding_names]
    with_all_scores = [
        *without_scores,
        *(full_results[cfg.name] for cfg in block_early.filters if not cfg.deciding),
    ]

    assert decide(partial, block_early) == decide(without_scores, block_early)
    assert decide(partial, block_early) == decide(with_all_scores, block_early)


@given(case=_block_and_partial_subset_strategy())
def test_already_evaluated_filters_are_never_scheduled_again(
    case: tuple[FilterBlockConfig, FilterBlockConfig, list[FilterResult], dict[str, FilterResult]],
) -> None:
    """A filter with a recorded result is never owed again, even under evaluate_all."""
    block_early, block_all, partial, _full_results = case
    evaluated = {r.name for r in partial}

    for cfg in block_early.filters:
        if cfg.name in evaluated:
            assert not should_evaluate(cfg, partial, block_early)
            assert not should_evaluate(cfg, partial, block_all)
        else:
            assert should_evaluate(cfg, partial, block_all)
