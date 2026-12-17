# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-view adoption of shared enrichment; Ego fixture data is unused."""

import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import lance
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from lance.fragment import LanceFragment

from cosmos_curator.core.utils.misc import retry_utils
from cosmos_curator.next.enrichment import commit, inputs
from cosmos_curator.next.enrichment.execution import selection_datasource
from cosmos_curator.next.recipes.multimodal_multiview_caption import pipeline
from cosmos_curator.next.recipes.multimodal_multiview_caption.bindings import resolve_bindings, resolve_runtime
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig
from cosmos_curator.next.recipes.multimodal_multiview_caption.episode_input import project_episode_views
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from tests.cosmos_curator.next.enrichment.conformance import (
    EnrichmentConformance,
    RecipeUnderTest,
    _forbid_ray,
    _skip_processing,
)
from tests.cosmos_curator.next.enrichment.helpers import attempt_all, prepare_results
from tests.cosmos_curator.next.recipes.multimodal_multiview_caption.conftest import episode, sensor


@pytest.fixture
def enrichment_input(config: ResolvedMultiviewCaptionConfig) -> inputs.EnrichmentInput:
    """Register the unchanged fields on four canonical episodes in two fragments."""
    lance.write_dataset(
        pa.Table.from_pylist([episode(i, sensor_media=[sensor()]) for i in range(4)], schema=EPISODE_SCHEMA),
        config.input.episodes_lance_uri,
        data_storage_version="2.2",
        max_rows_per_file=2,
    )
    return inputs.open_enrichment_input(resolve_bindings(config))


@pytest.fixture
def dataset(enrichment_input: inputs.EnrichmentInput) -> lance.LanceDataset:
    """Expose the canonical pinned input."""
    return enrichment_input.dataset


def _terminal_results(config: ResolvedMultiviewCaptionConfig, enrichment_input: inputs.EnrichmentInput) -> pa.Table:
    """Use the actual projector and terminal producer, including an item error."""
    runtime = resolve_runtime(config)
    source = selection_datasource(attempt_all(enrichment_input), columns=EPISODE_SCHEMA.names)
    rows = []
    for task in source.get_read_tasks(2):
        for batch in task():
            for row in project_episode_views(batch).to_pylist():
                error = row["episode_id"] == "episode-3"
                views = runtime.source_views(row["episode"])
                for view in views:
                    view.update(sample_count=2, effective_frame_count=2, max_residual_ns=0)
                row.update(
                    views=views,
                    prepared_token_count=4,
                    error_type="ItemMediaError" if error else None,
                    error_message="Camera unavailable" if error else None,
                    failed_camera="front_wide" if error else None,
                    failed_stage="media" if error else None,
                )
                rows.append(
                    runtime.build_terminal_row(
                        row,
                        caption=None if error else "A vehicle moves ahead.",
                        status="error" if error else "success",
                        prompt_token_count=None if error else 4,
                        generated_token_count=None if error else 8,
                    )
                )
    return pa.Table.from_pylist(rows, schema=enrichment_input.bindings.spec.result_schema)


@pytest.fixture
def results(config: ResolvedMultiviewCaptionConfig, enrichment_input: inputs.EnrichmentInput) -> pa.Table:
    """Provide canonical terminal rows for this result pair."""
    return _terminal_results(config, enrichment_input)


def _retune(config: ResolvedMultiviewCaptionConfig) -> ResolvedMultiviewCaptionConfig:
    return config.model_copy(update={"execution": config.execution.model_copy(update={"rows_per_checkpoint": 7})})


def _recontract(config: ResolvedMultiviewCaptionConfig) -> ResolvedMultiviewCaptionConfig:
    value = config.model_dump()
    value["context"]["cameras"][0]["label"] = "Different view label"
    return ResolvedMultiviewCaptionConfig.resolve_data(value)


RECIPE = RecipeUnderTest(pipeline=pipeline, resolve_bindings=resolve_bindings, retune=_retune, recontract=_recontract)


@pytest.fixture
def recipe() -> RecipeUnderTest:
    """Drive the actual recipe entry point with shared publication stand-ins."""
    return RECIPE


class TestMultiviewCaptionConformance(EnrichmentConformance):
    """Joint caption fields retain atomic publication and checkpoint recovery."""


def _publish_without_receipts(
    enrichment_input: inputs.EnrichmentInput, results: pa.Table, selected: tuple[int, ...]
) -> None:
    """Simulate compatible receipt-free output without shared receipts; do not depend on the deprecated publisher."""
    bindings = enrichment_input.bindings
    candidates = prepare_results(
        results,
        "",
        selected=selected,
        prepare_fragment=partial(commit.prepare_fragment, bindings=bindings, version=enrichment_input.dataset.version),
    )
    lance.LanceDataset.commit(
        bindings.uri,
        lance.LanceOperation.Update(
            updated_fragments=[candidate.fragment for candidate in candidates],
            fields_modified=list(candidates[0].fields_modified),
        ),
        read_version=enrichment_input.dataset.version,
    )


def test_receipt_free_result_reuse_and_pending_selection(
    config: ResolvedMultiviewCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Published receipt-free rows survive while only pending whole fragments enter the shared writer."""
    _publish_without_receipts(enrichment_input, results, (0,))
    before = lance.dataset(enrichment_input.bindings.uri)
    original = before.get_fragment(0).to_table()
    pending = results.filter(pc.equal(results["fragment_id"], 1))
    runs = _skip_processing(recipe, pending, monkeypatch)
    summary = pipeline.run_config(config)
    assert summary["selected_fragments"] == 1
    assert summary["remaining_fragments"] == 0
    assert summary["terminal_counts"] == {"success": 1, "truncated": 0, "error": 1}
    assert runs[0][1].attempt.selected == (1,)
    after = lance.dataset(before.uri)
    assert after.version == before.version + 1
    assert after.get_fragment(0).to_table().equals(original)
    assert after.to_table(columns=EPISODE_SCHEMA.names).equals(before.to_table(columns=EPISODE_SCHEMA.names))
    assert after.get_fragment(0).metadata.to_json()["files"] == before.get_fragment(0).metadata.to_json()["files"]


def test_fully_published_receipt_free_noop(
    config: ResolvedMultiviewCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An all-terminal receipt-free table needs no model, Ray, or commit despite lacking shared proof."""
    _publish_without_receipts(enrichment_input, results, (0, 1))
    version = lance.dataset(enrichment_input.bindings.uri).version
    _forbid_ray(recipe, monkeypatch)
    monkeypatch.setattr(pipeline, "validate_model_directory", Mock(side_effect=AssertionError("Model must not load")))
    for _ in range(2):
        summary = pipeline.run_config(config)
        assert summary["selected_rows"] == 0
        assert summary["terminal_counts"] == {"success": 0, "truncated": 0, "error": 0}
        assert lance.dataset(enrichment_input.bindings.uri).version == version


def test_configured_fragment_cap(
    config: ResolvedMultiviewCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only one of two pending fragments publishes when a new selection is capped."""
    config = config.model_copy(update={"execution": config.execution.model_copy(update={"max_fragments": 1})})
    runs = _skip_processing(recipe, results, monkeypatch)
    summary = pipeline.run_config(config)
    assert (summary["selected_fragments"], summary["remaining_fragments"]) == (1, 1)
    assert runs[0][1].attempt.selected == (0,)
    assert (summary["selected_rows"], summary["remaining_rows"]) == (2, 2)
    latest = lance.dataset(enrichment_input.bindings.uri)
    fields = resolve_runtime(config).fields.names
    assert latest.get_fragment(1).to_table(columns=fields)[fields[1]].null_count == 2
    assert latest.get_fragment(0).to_table(columns=fields)[fields[1]].null_count == 0
    assert inputs.pending_fragment_ids(lance.dataset(enrichment_input.bindings.uri), resolve_bindings(config)) == (1,)


@pytest.mark.parametrize("cap", [None, 1])
def test_module_cli_emits_run_summary(
    config: ResolvedMultiviewCaptionConfig,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tmp_path: Path,
    cap: int | None,
) -> None:
    """The documented module command exposes pending work, terminal errors and cleanup outcomes as JSON."""
    _skip_processing(recipe, results, monkeypatch)
    path = tmp_path / "caption.json"
    path.write_text(config.model_dump_json())
    assert pipeline.main([str(path), "--set", f"execution.max_fragments={json.dumps(cap)}"]) == 0
    output = capfd.readouterr()
    summary = json.loads(output.out)
    logged = [
        line.split("multimodal-multiview-caption: ", 1)[1]
        for line in output.err.splitlines()
        if "multimodal-multiview-caption: " in line
    ]
    assert len(logged) == 1
    assert json.loads(logged[0]) == summary
    assert summary["selected_fragments"] == (2 if cap is None else 1)
    assert summary["remaining_fragments"] == (0 if cap is None else 1)
    assert summary["errors"] == (1 if cap is None else 0)
    assert summary["cleanup_complete"] is True
    assert summary["terminal_counts"] == (
        {"success": 3, "truncated": 0, "error": 1} if cap is None else {"success": 2, "truncated": 0, "error": 0}
    )
    fields = resolve_bindings(config).spec.output_fields.names
    assert {name: summary[name] for name in ("result_key", "context_variant", "cameras", "model_key")} == {
        "result_key": config.effective_result_key,
        "context_variant": config.context.variant,
        "cameras": [camera.model_dump() for camera in config.context.cameras],
        "model_key": config.model.variant,
    }
    assert not {"camera_key", "tag_camera_key", "base_result_key"} & summary.keys()
    assert (summary["caption_field"], summary["metadata_field"]) == tuple(fields)
    assert summary["caption_contract_digest"] == resolve_bindings(config).spec.contract_digest
    assert summary["episodes_lance_uri"] == config.input.episodes_lance_uri
    assert summary["episodes_lance_version"] == lance.dataset(config.input.episodes_lance_uri).version
    assert (
        not {
            "attempt_version",
            "pending_fragments",
            "published_fragments",
            "skipped_complete_fragments",
            "already_committed_fragments",
            "model_id",
            "model_revision",
            "model_precision",
            "prompt_mode",
            "prompt_template",
        }
        & summary.keys()
    )


@pytest.mark.parametrize("read_error", [OSError, RuntimeError])
def test_terminal_count_read_retries_without_republication(
    config: ResolvedMultiviewCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    read_error: type[Exception],
) -> None:
    """A failed later-fragment read retries all counts from zero, after exactly one publication."""
    config = config.model_copy(update={"execution": config.execution.model_copy(update={"commit_attempts": 2})})
    _skip_processing(recipe, results, monkeypatch)
    original_scanner = LanceFragment.scanner
    projection = {"status": f"{resolve_bindings(config).spec.output_fields.names[1]}.status"}
    reads = []

    def scanner(fragment: LanceFragment, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if kwargs.get("columns") == projection:
            reads.append(fragment.fragment_id)
            if reads == [0, 1]:
                msg = "transient count-read failure"
                raise read_error(msg)
        return original_scanner(fragment, *args, **kwargs)

    monkeypatch.setattr(LanceFragment, "scanner", scanner)
    monkeypatch.setattr(retry_utils.time, "sleep", lambda _seconds: None)
    publish = Mock(wraps=lance.LanceDataset.commit)
    monkeypatch.setattr(lance.LanceDataset, "commit", publish)
    summary = pipeline.run_config(config)
    assert summary["terminal_counts"] == {"success": 3, "truncated": 0, "error": 1}
    assert reads == [0, 1, 0, 1]
    assert publish.call_count == 1
    assert lance.dataset(enrichment_input.bindings.uri).version == enrichment_input.dataset.version + 1
    assert "transient count-read failure" in capfd.readouterr().err


@pytest.mark.parametrize("invalid_status", [None, "unknown"])
def test_invalid_terminal_count_data_is_not_retried(
    config: ResolvedMultiviewCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
    invalid_status: str | None,
) -> None:
    """Reporting still exposes invalid terminal statuses after the successful canonical commit."""
    _skip_processing(recipe, results, monkeypatch)
    original_scanner = LanceFragment.scanner
    projection = {"status": f"{resolve_bindings(config).spec.output_fields.names[1]}.status"}
    reads = []

    def scanner(fragment: LanceFragment, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if kwargs.get("columns") == projection:
            reads.append(fragment.fragment_id)
            return SimpleNamespace(to_batches=lambda: pa.table({"status": [invalid_status]}).to_batches())
        return original_scanner(fragment, *args, **kwargs)

    monkeypatch.setattr(LanceFragment, "scanner", scanner)
    with pytest.raises(ValueError, match="has no valid terminal status after publication"):
        pipeline.run_config(config)
    assert reads == [0]
    assert lance.dataset(enrichment_input.bindings.uri).version == enrichment_input.dataset.version + 1


def test_missing_terminal_count_fragment_is_not_retried() -> None:
    """An absent fragment in the immutable reporting snapshot cannot recover on retry."""
    dataset = Mock()
    dataset.get_fragment.return_value = None
    with pytest.raises(ValueError, match="Selected caption fragment 0 is absent after publication"):
        retry_utils.do_with_retries(
            partial(pipeline._attempt_terminal_counts, dataset, (0,), "caption_metadata"),
            exceptions_to_retry=(OSError, RuntimeError),
            max_attempts=2,
        )
    dataset.get_fragment.assert_called_once_with(0)


def test_caption_pairs_coexist_and_first_pair_reruns_without_publication(
    config: ResolvedMultiviewCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second joint result pair preserves the first pair's values and physical column files."""
    _skip_processing(recipe, results, monkeypatch)
    pipeline.run_config(config)
    first = lance.dataset(enrichment_input.bindings.uri)
    first_fields = enrichment_input.bindings.spec.output_fields.names
    other = config.model_copy(
        update={
            "output": config.output.model_copy(update={"result_key": "second"}),
        }
    )
    other_input = inputs.open_enrichment_input(resolve_bindings(other))
    _skip_processing(recipe, _terminal_results(other, other_input), monkeypatch)
    summary = pipeline.run_config(other)
    assert summary["selected_fragments"] == 2
    after = lance.dataset(first.uri)
    assert after.to_table(columns=first_fields).equals(first.to_table(columns=first_fields))
    for fragment in first.get_fragments():
        files = after.get_fragment(fragment.fragment_id).metadata.to_json()["files"]
        assert all(file in files for file in fragment.metadata.to_json()["files"])
    _forbid_ray(recipe, monkeypatch)
    monkeypatch.setattr(pipeline, "validate_model_directory", Mock(side_effect=AssertionError("Model must not load")))
    noop = pipeline.run_config(config)
    assert noop["selected_fragments"] == 0
    assert noop["terminal_counts"] == {"success": 0, "truncated": 0, "error": 0}
    assert lance.dataset(first.uri).version == after.version


@pytest.mark.parametrize("published_by_shared", [False, True])
@pytest.mark.parametrize("source_column", ["media_sha256", "index_sha256", "episode_id", "materialization_digest"])
def test_changed_source_rejects_before_pending_processing(
    config: ResolvedMultiviewCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
    *,
    published_by_shared: bool,
    source_column: str,
) -> None:
    """Both receipt states reject changed selected-camera hashes or episode bindings before pending work."""
    if published_by_shared:
        capped = config.model_copy(update={"execution": config.execution.model_copy(update={"max_fragments": 1})})
        _skip_processing(recipe, results, monkeypatch)
        pipeline.run_config(capped)
    else:
        _publish_without_receipts(enrichment_input, results, (0,))
    current = lance.dataset(enrichment_input.bindings.uri)
    column = "camera_media" if source_column in {"media_sha256", "index_sha256"} else source_column
    values = current.get_fragment(0).to_table(columns=[column])[column].to_pylist()
    if source_column in {"episode_id", "materialization_digest"}:
        values = [value + "-changed" for value in values]
    else:
        for descriptors in values:
            for descriptor in descriptors:
                if descriptor["camera_key"] == config.context.cameras[1].camera_key:
                    descriptor[source_column] = "f" * 64
    replacements = pa.array(values, type=EPISODE_SCHEMA.field(column).type)
    if source_column == "episode_id":
        fragment = current.get_fragment(0)
        changed = fragment.to_table(columns=["episode_id"]).rename_columns(["lookup_id"])
        changed = changed.append_column(EPISODE_SCHEMA.field("episode_id"), replacements)
        metadata, modified = fragment.update_columns(changed, left_on="episode_id", right_on="lookup_id")
        lance.LanceDataset.commit(
            current.uri,
            lance.LanceOperation.Update(updated_fragments=[metadata], fields_modified=modified),
            read_version=current.version,
        )
    else:
        EnrichmentConformance._update_fragment(current, enrichment_input.bindings.spec, column, replacements)
    _forbid_ray(recipe, monkeypatch)
    monkeypatch.setattr(pipeline, "validate_model_directory", Mock(side_effect=AssertionError("Model must not load")))
    message = (
        "Terminal ordered source bindings changed"
        if column == "camera_media"
        else "Terminal source episode identity changed"
    )
    with pytest.raises(ValueError, match=message):
        pipeline.run_config(config)
