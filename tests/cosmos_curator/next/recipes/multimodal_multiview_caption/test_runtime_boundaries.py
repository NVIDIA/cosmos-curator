# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dedicated recipe wiring and readiness boundaries without media or Ray execution."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment import inputs
from cosmos_curator.next.enrichment.attempts import reconcile_and_select_attempt
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.recipes.multimodal_multiview_caption import bindings as caption_bindings
from cosmos_curator.next.recipes.multimodal_multiview_caption import pipeline
from cosmos_curator.next.recipes.multimodal_multiview_caption.bindings import resolve_bindings, resolve_runtime
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig
from cosmos_curator.next.recipes.multimodal_multiview_caption.contracts import MultiViewContract
from cosmos_curator.next.recipes.multimodal_multiview_caption.episode_input import (
    EPISODE_SOURCE_COLUMNS,
    project_episode_views,
)
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from tests.cosmos_curator.next.recipes.multimodal_multiview_caption.conftest import camera, episode


def _write_episodes(config: ResolvedMultiviewCaptionConfig) -> lance.LanceDataset:
    return lance.write_dataset(
        pa.Table.from_pylist([episode(i) for i in range(4)], schema=EPISODE_SCHEMA),
        config.input.episodes_lance_uri,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )


def test_runtime_resolves_once_through_bindings_and_processing(
    config: ResolvedMultiviewCaptionConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Entry point, bindings and both processing layers share the same resolved contract object."""
    _write_episodes(config)
    runtimes = []

    def capture_runtime(config: ResolvedMultiviewCaptionConfig) -> MultiViewContract:
        runtime = resolve_runtime(config)
        runtimes.append(runtime)
        return runtime

    resolve = Mock(side_effect=capture_runtime)
    bind = Mock(wraps=resolve_bindings)
    process = Mock(wraps=pipeline.caption_episodes)
    source = Mock()
    scope = SimpleNamespace(read=Mock(return_value=source), write=Mock())
    caption_views = Mock(return_value=object())

    def run(bindings: EnrichmentBindings, **callbacks: Any) -> SimpleNamespace:  # noqa: ANN401
        assert bindings.spec.result_contract == runtimes[0].identity_payload
        pinned = inputs.open_enrichment_input(bindings)
        scope.result_schema = bindings.spec.result_schema
        scope.selected_rows = pinned.dataset.count_rows()
        callbacks["process"](scope)
        return SimpleNamespace(dataset=pinned.dataset, attempt=SimpleNamespace(selected=()), summary=dict)

    monkeypatch.setattr(pipeline, "resolve_runtime", resolve)
    monkeypatch.setattr(caption_bindings, "resolve_runtime", resolve)
    monkeypatch.setattr(pipeline, "resolve_bindings", bind)
    monkeypatch.setattr(pipeline, "caption_episodes", process)
    monkeypatch.setattr(pipeline, "run_enrichment", run)
    monkeypatch.setattr(pipeline, "validate_model_directory", Mock(return_value=tmp_path))
    monkeypatch.setattr(pipeline, "caption_views", caption_views)
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", Mock(side_effect=AssertionError("Ray must not start")))
    pipeline.run_config(config)

    resolve.assert_called_once_with(config)
    runtime = runtimes[0]
    bind.assert_called_once_with(config, runtime=runtime)
    process.assert_called_once_with(scope, config=config, runtime=runtime)
    assert bind.call_args.kwargs["runtime"] is runtime
    assert process.call_args.kwargs["runtime"] is runtime
    scope.read.assert_called_once_with(EPISODE_SOURCE_COLUMNS)
    source.map_batches.assert_called_once_with(
        project_episode_views, batch_format="pyarrow", batch_size=None, zero_copy_batch=True
    )
    caption_views.assert_called_once_with(
        source.map_batches.return_value,
        contract=runtime,
        execution=config.execution,
        model_dir=tmp_path,
        max_rows=4,
        result_schema=scope.result_schema,
    )
    assert caption_views.call_args.kwargs["contract"] is runtime
    scope.write.assert_called_once_with(caption_views.return_value)


def test_preregistration_and_pinned_validation_accept_named_fields(
    config: ResolvedMultiviewCaptionConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Global preflight and pinned validation handle reordered source fields and extra columns."""
    dataset = _write_episodes(config)
    table = dataset.to_table().select(list(reversed(dataset.schema.names)))
    table = table.append_column(pa.field("unrelated", pa.string(), nullable=False), pa.array(["keep"] * table.num_rows))
    lance.write_dataset(table, dataset.uri, mode="overwrite", data_storage_version="2.2")
    queries = []
    sql = lance.LanceDataset.sql

    def record_sql(self: lance.LanceDataset, query: str) -> Any:  # noqa: ANN401
        queries.append(query)
        return sql(self, query)

    def open_pinned(bindings: EnrichmentBindings, **_kwargs: object) -> None:
        pinned = inputs.open_enrichment_input(bindings)
        assert pinned.dataset.to_table(columns=["unrelated"])["unrelated"].to_pylist() == ["keep"] * table.num_rows
        source = pinned.dataset.to_table().append_column("fragment_id", pa.array([0] * table.num_rows))
        source = source.append_column("row_offset", pa.array(range(table.num_rows)))
        projected = project_episode_views(source)
        assert [row["episode"] for row in projected.to_pylist()] == table.select(EPISODE_SCHEMA.names).to_pylist()
        assert projected["episode_id"].to_pylist() == table["episode_id"].to_pylist()
        message = "pinned validation complete"
        raise RuntimeError(message)

    monkeypatch.setattr(lance.LanceDataset, "sql", record_sql)
    monkeypatch.setattr(pipeline, "run_enrichment", open_pinned)
    with pytest.raises(RuntimeError, match="pinned validation complete"):
        pipeline.run_config(config)
    domain_queries = [query for query in queries if "min_record_schema_version" in query]
    assert len(domain_queries) == 2
    assert "COUNT(DISTINCT episode_id)" in domain_queries[0]
    assert "DISTINCT" not in domain_queries[1]


def test_global_preflight_rejects_duplicate_ids(
    config: ResolvedMultiviewCaptionConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Duplicate logical episodes fail before registration or shared execution."""
    rows = [episode(0), episode(0)]
    dataset = lance.write_dataset(
        pa.Table.from_pylist(rows, schema=EPISODE_SCHEMA), config.input.episodes_lance_uri, data_storage_version="2.2"
    )
    run = Mock(side_effect=AssertionError("must reject before shared run"))
    monkeypatch.setattr(pipeline, "run_enrichment", run)
    with pytest.raises(ValueError, match="not globally unique"):
        pipeline.run_config(config)
    run.assert_not_called()
    assert lance.dataset(dataset.uri).schema.equals(EPISODE_SCHEMA, check_metadata=True)


@pytest.mark.parametrize("registered", [False, True])
def test_pipeline_always_rejects_unsupported_storage(
    config: ResolvedMultiviewCaptionConfig, monkeypatch: pytest.MonkeyPatch, *, registered: bool
) -> None:
    """A registered output pair cannot bypass the invocation's Lance storage boundary."""
    dataset = _write_episodes(config)
    lance.write_dataset(dataset.to_table(), dataset.uri, mode="overwrite", data_storage_version="2.0")
    if registered:
        lance.dataset(dataset.uri).add_columns(resolve_bindings(config).spec.output_fields)
    run = Mock(side_effect=AssertionError("must reject before shared run"))
    monkeypatch.setattr(pipeline, "run_enrichment", run)
    with pytest.raises(ValueError, match=r"data_storage_version='2\.0'; expected '2\.2'"):
        pipeline.run_config(config)
    run.assert_not_called()


@pytest.mark.parametrize("location_field", ["media_location", "index_uri"])
@pytest.mark.parametrize("malformed_unselected", [False, True])
def test_resume_discovers_nonfirst_camera_storage_without_readiness(
    config: ResolvedMultiviewCaptionConfig,
    monkeypatch: pytest.MonkeyPatch,
    location_field: str,
    *,
    malformed_unselected: bool,
) -> None:
    """Saved selections still discover credentials past missing cameras and malformed unselected locations."""
    config = config.model_copy(
        update={
            "execution": config.execution.model_copy(update={"storage_profile": "test-profile", "max_fragments": 1})
        }
    )
    rows = [episode(i) for i in range(4)]
    selected_key = config.context.cameras[1].camera_key
    rows[0]["camera_media"] = [c for c in rows[0]["camera_media"] if c["camera_key"] != selected_key]
    location = "s3://example-bucket/input/camera.mp4" + (".index.arrow" if location_field == "index_uri" else "")
    if not malformed_unselected:
        next(c for c in rows[1]["camera_media"] if c["camera_key"] == selected_key)[location_field] = location
    dataset = lance.write_dataset(
        pa.Table.from_pylist(rows, schema=EPISODE_SCHEMA),
        config.input.episodes_lance_uri,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )
    monkeypatch.setattr(inputs, "input_is_validated", lambda *_args, **_kwargs: True)
    attempt = reconcile_and_select_attempt(inputs.open_enrichment_input(resolve_bindings(config)))
    assert attempt.selected == (0,)
    assert attempt.workspace is not None
    if malformed_unselected:
        appended = []
        locations = ["s3://", "s3:///object", "s3://host[0]/object", "s3://example-bucket/\nkey", location]
        for index, candidate in enumerate(locations):
            row = deepcopy(rows[1])
            row["episode_id"] = f"appended-{index}"
            next(c for c in row["camera_media"] if c["camera_key"] == selected_key)[location_field] = candidate
            row["camera_media"].insert(0, camera("unused", "f", location="s3://"))
            appended.append(row)
        current = lance.dataset(dataset.uri)
        lance.write_dataset(
            pa.Table.from_pylist(appended, schema=current.schema),
            dataset.uri,
            mode="append",
            data_storage_version="2.2",
        )
    config = config.model_copy(update={"execution": config.execution.model_copy(update={"max_fragments": None})})
    resumed = reconcile_and_select_attempt(inputs.open_enrichment_input(resolve_bindings(config)))
    assert resumed.selected == attempt.selected
    assert resumed.workspace == attempt.workspace
    captured = {}

    def storage(self: EnrichmentBindings, *locations: str) -> dict[str, str]:
        captured["locations"] = locations
        return {"TEST_PROFILE": self.execution.storage_profile}

    class StartupCapturedError(Exception):
        pass

    def start(**kwargs: object) -> None:
        captured.update(kwargs)
        raise StartupCapturedError

    monkeypatch.setattr(
        caption_bindings, "validate_readiness", Mock(side_effect=AssertionError("proof must skip readiness"))
    )
    monkeypatch.setattr(EnrichmentBindings, "storage_env_vars", storage)
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", start)
    monkeypatch.setattr(pipeline, "validate_model_directory", Mock(side_effect=AssertionError("Model must not load")))
    with pytest.raises(StartupCapturedError):
        pipeline.run_config(config)
    assert captured["locations"] == (location,)
    assert captured["runtime_env_vars"] == {"TEST_PROFILE": "test-profile"}
