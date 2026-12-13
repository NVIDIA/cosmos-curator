# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh-cluster recovery scenario that every adopting append recipe runs on real Ray.

The conformance suite checks shared recovery without Ray; this scenario checks that a
recipe's actual Ray Data plan is checkpointable. An ``@pytest.mark.integration`` test
calls ``run_in_fresh_driver`` from ``tests/cosmos_curator/next/fresh_driver.py`` twice
with a module-level function of its test module and a phase argument. That function
installs stand-ins for the recipe's expensive stages, each recording the logical IDs it
processes, then calls ``checkpoint_first_item`` in the first driver and
``assert_fresh_cluster_resume`` in the second, with the recipe's ``RecipeUnderTest``.
The recipe's ``retune`` must stay schedulable on the scenario's small local cluster.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import attrs
import lance
import pyarrow as pa
import ray
from ray.data.context import DataContext

from cosmos_curator.next.append import inputs
from cosmos_curator.next.append.attempts import AppendAttempt, reconcile_and_select_attempt
from cosmos_curator.next.append.execution import ProcessingScope, checkpointed_processing, run_append
from cosmos_curator.next.append.selection import SelectionSnapshot
from cosmos_curator.next.utils.identity import canonical_json
from tests.cosmos_curator.next.append.conformance import RecipeUnderTest
from tests.cosmos_curator.next.core.helpers import staged_results
from tests.cosmos_curator.next.fresh_driver import start_local_cluster


def _assert_clean_run(
    attempt: AppendAttempt, published: lance.LanceDataset, process: Callable[[ProcessingScope], None]
) -> None:
    bindings = attempt.bindings
    clean = run_append(
        attrs.evolve(bindings, uri=f"{bindings.uri}.clean", staging_root=f"{bindings.staging_root}-clean"),
        lambda: attempt.selection,
        start_ray=lambda _: None,
        process=process,
    ).dataset
    columns = bindings.spec.output_fields.names
    clean_rows = clean.to_table(columns=columns)
    resumed_rows = published.to_table(columns=columns)
    assert clean_rows.schema.equals(resumed_rows.schema, check_metadata=True)
    assert sorted(map(canonical_json, clean_rows.to_pylist())) == sorted(map(canonical_json, resumed_rows.to_pylist()))


def checkpoint_first_item(
    recipe: RecipeUnderTest,
    config: Any,  # noqa: ANN401 -- each recipe's resolved config
    *,
    process: Callable[[ProcessingScope, Any], None],
    num_cpus: int,
) -> None:
    """Select new work and make only its first item's result durable, as if the driver then died.

    Run this in its own driver before ``assert_fresh_cluster_resume``. It removes the
    processing marker, so the resumed run cannot skip straight to publication.
    """
    bindings = recipe.resolve_bindings(config)
    attempt = reconcile_and_select_attempt(bindings, lambda: recipe.discover(config))
    workspace = attempt.workspace
    assert workspace is not None
    assert len(attempt.selected) > 1, "The scenario interrupts after the first of several selected items"
    snapshot = SelectionSnapshot.load(workspace, storage_profile=bindings.execution.storage_profile)
    assert snapshot.table().equals(attempt.selection, check_metadata=True)
    try:
        start_local_cluster(num_cpus)
        with checkpointed_processing(attrs.evolve(attempt, selection=attempt.selection.slice(0, 1))) as processing:
            process(processing, config)
        assert DataContext.get_current().checkpoint_config is None
    finally:
        ray.shutdown()
    Path(workspace.completion).unlink()


def _assert_staged_items(attempt: AppendAttempt, expected: Sequence[str]) -> int:
    """Check complete staged items, returning the number of checkpointed rows."""
    assert attempt.workspace is not None
    staged = staged_results(attempt.workspace.results)
    spec = attempt.bindings.spec
    ids = staged[spec.id_column].to_pylist()
    if spec.fan_out is None:
        assert sorted(ids) == list(expected)
    else:
        counts = Counter(ids)
        assert set(counts) == set(expected)
        subitems = staged[spec.fan_out.subitem_id_column].to_pylist()
        assert len(set(zip(ids, subitems, strict=True))) == staged.num_rows
        for item_id, total in zip(ids, staged[spec.fan_out.subitem_count_column].to_pylist(), strict=True):
            assert counts[item_id] == max(1, total)
    return int(staged.num_rows)


def assert_fresh_cluster_resume(
    recipe: RecipeUnderTest,
    config: Any,  # noqa: ANN401 -- each recipe's resolved config
    *,
    process: Callable[[ProcessingScope, Any], None],
    work_logs: Callable[[], Mapping[str, Sequence[str]]],
    num_cpus: int,
    expected_work: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Resume what ``checkpoint_first_item`` left in another driver, and publish through ``run_config``.

    1. Only the first selected item's result is durable, and nothing is published in Lance.
    2. After a disjoint column write and ``recipe.retune``, recovery keeps the saved
       selection and workspace without discovery.
    3. A fresh cluster finishes the selection, and each expensive step ran exactly once per logical ID.
    4. With the processing marker removed, the recipe's own ``run_config`` reprocesses
       nothing, appends once, keeps the disjoint column, and removes the workspace.
    5. A clean run over the same selection publishes the same rows and payload references.

    ``work_logs`` returns the IDs each expensive step has processed across both drivers.
    Each step owes the selected item IDs by default. Fan-out recipes can supply
    ``expected_work`` to distinguish item-level steps from subitem-level ones.
    """
    bindings = recipe.resolve_bindings(config)
    discover = Mock(side_effect=AssertionError("A saved selection must resume without discovery"))
    attempt = reconcile_and_select_attempt(bindings, discover)
    workspace = attempt.workspace
    assert workspace is not None
    try:
        checkpointed_rows = _assert_staged_items(attempt, attempt.selected[:1])
        assert inputs.published_item_ids(lance.dataset(bindings.uri), bindings, attempt.selected).isdisjoint(
            attempt.selected
        )
        lance.dataset(bindings.uri).add_columns(pa.schema([pa.field("disjoint_enrichment", pa.string())]))
        tuned = recipe.retune(config)
        resumed = reconcile_and_select_attempt(recipe.resolve_bindings(tuned), discover)
        assert (resumed.selected, resumed.workspace) == (attempt.selected, workspace)
        assert resumed.selection.equals(attempt.selection, check_metadata=True)
        start_local_cluster(num_cpus)
        with checkpointed_processing(resumed) as processing:
            process(processing, tuned)
        assert DataContext.get_current().checkpoint_config is None
        total_rows = _assert_staged_items(resumed, attempt.selected)
        work = {step: sorted(ids) for step, ids in work_logs().items()}
        assert work, "Stand-ins must record the IDs each expensive step processes"
        if expected_work is None:
            expected_work = dict.fromkeys(work, attempt.selected)
        assert work == {step: sorted(ids) for step, ids in expected_work.items()}
        assert resumed.processing_complete()
        assert _staged_rows(processing) == total_rows - checkpointed_rows

        Path(workspace.completion).unlink()
        summary = recipe.pipeline.run_config(tuned)
        assert {step: sorted(ids) for step, ids in work_logs().items()} == work
        published = lance.dataset(bindings.uri)
        assert published.version == resumed.dataset.version + 1
        processed_key = "processed_rows" if bindings.spec.fan_out is not None else "processed_items"
        assert (summary["selected_items"], summary["remaining_items"], summary[processed_key]) == (
            len(attempt.selected),
            None,
            0,
        )
        assert summary["cleanup_complete"] is True
        assert not Path(workspace.root).exists()
        assert "disjoint_enrichment" in published.schema.names
        assert inputs.published_item_ids(published, bindings, attempt.selected) >= set(attempt.selected)
        _assert_clean_run(attempt, published, lambda scope: process(scope, config))
        discover.assert_not_called()
        return summary
    finally:
        ray.shutdown()


def _staged_rows(processing: ProcessingScope) -> int:
    """Return the item results an executed plan staged, requiring Ray's statistics for the recipe's real operators."""
    report = processing.report
    assert report is not None
    assert report.stats is not None, "Ray's statistics must describe every real recipe plan"
    return report.rows
