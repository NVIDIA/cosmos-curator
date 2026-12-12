# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical camera and Ego caption adoption of the shared enrichment contract."""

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
from cosmos_curator.next.enrichment.contracts import owned_fields
from cosmos_curator.next.enrichment.execution import selection_datasource
from cosmos_curator.next.recipes.multimodal_caption import pipeline
from cosmos_curator.next.recipes.multimodal_caption.bindings import resolve_bindings, resolve_runtime
from cosmos_curator.next.recipes.multimodal_caption.config import ResolvedMultimodalCaptionConfig
from cosmos_curator.next.recipes.multimodal_caption.contracts import resolve_model
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from tests.cosmos_curator.next.enrichment.conformance import (
    EnrichmentConformance,
    RecipeUnderTest,
    _forbid_ray,
    _skip_processing,
)
from tests.cosmos_curator.next.enrichment.helpers import attempt_all, prepare_results
from tests.cosmos_curator.next.recipes.multimodal_caption.conftest import episode, sensor


@pytest.fixture(params=["video_only", "ego_trajectory_absolute_poses_with_relative_motion"])
def config(tmp_path: Path, request: pytest.FixtureRequest) -> ResolvedMultimodalCaptionConfig:
    """Exercise both processing input profiles with compact recovery groups."""
    context: dict[str, Any] = {"variant": request.param, "camera_key": "front_wide"}
    if request.param != "video_only":
        context["ego"] = {
            "sensor_key": "ego",
            "topic": "/ego",
            "frame": "world",
            "clock": "test_clock",
            "pose_convention": "rfu_body_local_enu_v1",
        }
    return ResolvedMultimodalCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-caption",
            "input": {"episodes_lance_uri": str(tmp_path / "episodes.lance")},
            "context": context,
            "inference": {"prompt": {"mode": "default"}},
            "execution": {"rows_per_checkpoint": 1, "publication_memory_gib": 0.25},
        }
    )


@pytest.fixture
def enrichment_input(config: ResolvedMultimodalCaptionConfig) -> inputs.EnrichmentInput:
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


def _terminal_results(config: ResolvedMultimodalCaptionConfig, enrichment_input: inputs.EnrichmentInput) -> pa.Table:
    """Use the actual projector and terminal producer, including an item error."""
    runtime = resolve_runtime(config)
    source = selection_datasource(attempt_all(enrichment_input), columns=EPISODE_SCHEMA.names)
    rows = []
    for task in source.get_read_tasks(2):
        for batch in task():
            for row in runtime.project_batch(batch).to_pylist():
                row["context_digest"] = "a" * 64
                error = row["episode_id"] == "episode-3"
                rows.append(
                    runtime.build_terminal_row(
                        row,
                        caption=None if error else "A vehicle moves ahead.",
                        status="error" if error else "success",
                        prompt_token_count=4,
                        generated_token_count=8,
                        error_type="ItemMediaError" if error else None,
                        error_message="Camera unavailable" if error else None,
                    )
                )
    return pa.Table.from_pylist(rows, schema=enrichment_input.bindings.spec.result_schema)


@pytest.fixture
def results(config: ResolvedMultimodalCaptionConfig, enrichment_input: inputs.EnrichmentInput) -> pa.Table:
    """Provide canonical terminal rows for this result pair."""
    return _terminal_results(config, enrichment_input)


def _retune(config: ResolvedMultimodalCaptionConfig) -> ResolvedMultimodalCaptionConfig:
    return config.model_copy(update={"execution": config.execution.model_copy(update={"rows_per_checkpoint": 7})})


def _recontract(config: ResolvedMultimodalCaptionConfig) -> ResolvedMultimodalCaptionConfig:
    return config.model_copy(update={"model": config.model.model_copy(update={"variant": "qwen3_8_27b"})})


RECIPE = RecipeUnderTest(pipeline=pipeline, resolve_bindings=resolve_bindings, retune=_retune, recontract=_recontract)


@pytest.fixture
def recipe() -> RecipeUnderTest:
    """Drive the actual recipe entry point with shared publication stand-ins."""
    return RECIPE


class TestMultimodalCaptionConformance(EnrichmentConformance):
    """Caption fields retain atomic publication and recovery across both profiles."""


def _legacy_publish(enrichment_input: inputs.EnrichmentInput, results: pa.Table, selected: tuple[int, ...]) -> None:
    """Simulate compatible legacy output without shared receipts; do not depend on the deprecated publisher."""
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


def coc_columns(count: int) -> pa.Table:
    """Build real CoC field shapes and valid empty-event outcomes with producer helpers."""
    # Other runtime environments collect caption tests without the CoC dependency.
    from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.contracts import (  # noqa: PLC0415
        META_TYPE,
        episode_outcome,
        event_type,
        field_names,
        terminal_metadata,
    )

    model = resolve_model("qwen3_8_27b_fp8")
    events, metadata = field_names({"result_key": "default", "labeling_mode": "upstream", "model": {"key": model.key}})
    fields = owned_fields(
        pa.schema(
            [
                pa.field(events, pa.large_list(pa.field("element", event_type("upstream"), nullable=False))),
                pa.field(metadata, META_TYPE),
            ]
        ),
        owner="multimodal-alpamayo-coc",
        field_set=events,
    )
    value = terminal_metadata(
        "a" * 64,
        model={"id": model.model_id, "revision": model.revision},
        motion=0,
        camera=0,
        **episode_outcome([]),
    )
    return pa.Table.from_pylist([{events: [], metadata: value} for _ in range(count)], schema=fields)


def test_legacy_result_reuse_and_pending_selection(
    config: ResolvedMultimodalCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Published legacy rows survive while only pending whole fragments enter the shared writer."""
    _legacy_publish(enrichment_input, results, (0,))
    before = lance.dataset(enrichment_input.bindings.uri)
    coc = coc_columns(before.count_rows())
    before.add_columns(coc.to_reader())
    before = lance.dataset(before.uri)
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
    assert after.to_table(columns=[*EPISODE_SCHEMA.names, *coc.schema.names]).equals(
        before.to_table(columns=[*EPISODE_SCHEMA.names, *coc.schema.names])
    )
    assert after.get_fragment(0).metadata.to_json()["files"] == before.get_fragment(0).metadata.to_json()["files"]


def test_fully_legacy_published_noop(
    config: ResolvedMultimodalCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An all-terminal legacy table needs no model, Ray, or commit despite lacking shared proof."""
    _legacy_publish(enrichment_input, results, (0, 1))
    version = lance.dataset(enrichment_input.bindings.uri).version
    _forbid_ray(recipe, monkeypatch)
    for _ in range(2):
        summary = pipeline.run_config(config)
        assert summary["selected_rows"] == 0
        assert summary["terminal_counts"] == {"success": 0, "truncated": 0, "error": 0}
        assert lance.dataset(enrichment_input.bindings.uri).version == version


def test_configured_fragment_cap(
    config: ResolvedMultimodalCaptionConfig,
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
    assert inputs.pending_fragment_ids(lance.dataset(enrichment_input.bindings.uri), resolve_bindings(config)) == (1,)


@pytest.mark.parametrize("cap", [None, 1])
def test_module_cli_emits_run_summary(
    config: ResolvedMultimodalCaptionConfig,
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
        line.split("multimodal-caption: ", 1)[1] for line in output.err.splitlines() if "multimodal-caption: " in line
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
    assert {
        name: summary[name]
        for name in ("base_result_key", "tag_camera_key", "result_key", "context_variant", "camera_key", "model_key")
    } == {
        "base_result_key": config.output.result_key,
        "tag_camera_key": config.output.tag_camera_key,
        "result_key": config.effective_result_key,
        "context_variant": config.context.variant,
        "camera_key": config.context.camera_key,
        "model_key": config.model.variant,
    }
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
    config: ResolvedMultimodalCaptionConfig,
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
    config: ResolvedMultimodalCaptionConfig,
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
    config: ResolvedMultimodalCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second camera/result pair preserves the first pair's values and physical column files."""
    _skip_processing(recipe, results, monkeypatch)
    pipeline.run_config(config)
    first = lance.dataset(enrichment_input.bindings.uri)
    first_fields = enrichment_input.bindings.spec.output_fields.names
    other = config.model_copy(
        update={
            "context": config.context.model_copy(update={"camera_key": "front_left"}),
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
    noop = pipeline.run_config(config)
    assert noop["selected_fragments"] == 0
    assert noop["terminal_counts"] == {"success": 0, "truncated": 0, "error": 0}
    assert lance.dataset(first.uri).version == after.version


@pytest.mark.parametrize("published_by_shared", [False, True])
@pytest.mark.parametrize("source_column", ["camera_media", "sensor_media", "episode_id", "materialization_digest"])
def test_changed_source_rejects_before_pending_processing(
    config: ResolvedMultimodalCaptionConfig,
    enrichment_input: inputs.EnrichmentInput,
    results: pa.Table,
    recipe: RecipeUnderTest,
    monkeypatch: pytest.MonkeyPatch,
    *,
    published_by_shared: bool,
    source_column: str,
) -> None:
    """Legacy validation and invalidated shared proof both reject changed camera or Ego bindings."""
    if source_column == "sensor_media" and config.context.variant == "video_only":
        pytest.skip("Video-only captions have no Ego source binding")
    if published_by_shared:
        capped = config.model_copy(update={"execution": config.execution.model_copy(update={"max_fragments": 1})})
        _skip_processing(recipe, results, monkeypatch)
        pipeline.run_config(capped)
    else:
        _legacy_publish(enrichment_input, results, (0,))
    current = lance.dataset(enrichment_input.bindings.uri)
    values = current.get_fragment(0).to_table(columns=[source_column])[source_column].to_pylist()
    if source_column in {"episode_id", "materialization_digest"}:
        values = [value + "-changed" for value in values]
    else:
        for descriptors in values:
            for descriptor in descriptors:
                if source_column == "sensor_media" or descriptor["camera_key"] == config.context.camera_key:
                    descriptor["media_sha256"] = "f" * 64
    replacements = pa.array(values, type=EPISODE_SCHEMA.field(source_column).type)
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
        EnrichmentConformance._update_fragment(current, enrichment_input.bindings.spec, source_column, replacements)
    _forbid_ray(recipe, monkeypatch)
    with pytest.raises(ValueError, match="does not match the episode binding"):
        pipeline.run_config(config)
