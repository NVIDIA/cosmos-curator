# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recipe boundaries that shared publication conformance cannot establish."""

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
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings, EnrichmentSpec
from cosmos_curator.next.enrichment.execution import selection_datasource
from cosmos_curator.next.recipes.multimodal_caption import bindings as caption_bindings
from cosmos_curator.next.recipes.multimodal_caption import pipeline
from cosmos_curator.next.recipes.multimodal_caption.bindings import CaptionRuntime, resolve_bindings, resolve_runtime
from cosmos_curator.next.recipes.multimodal_caption.config import ResolvedMultimodalCaptionConfig
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.recipes.video_caption import inference
from cosmos_curator.next.recipes.video_caption.contracts import resolved_max_output_tokens, resolved_sampling_params
from cosmos_curator.next.recipes.video_caption.inference import (
    CaptionRequest,
    MediaColumns,
    caption_llm_preprocess,
    fetch_media_batch,
)
from tests.cosmos_curator.next.enrichment.helpers import attempt_all
from tests.cosmos_curator.next.recipes.multimodal_caption.test_conformance import config as config  # noqa: PLC0414
from tests.cosmos_curator.next.recipes.multimodal_caption.test_recovery_integration import write_episodes


def test_engine_boundary_preserves_backend_defaults(
    config: ResolvedMultimodalCaptionConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The actual shared builder accepts caption execution without adding tuning or changing engine inputs."""
    runtime = resolve_runtime(config)
    transform = Mock()
    build = Mock(return_value=transform)
    monkeypatch.setattr(inference, "build_vllm_transform", build)
    actual = inference._build_llm_processor(
        config.execution,
        tmp_path,
        runtime.identity_columns,
        inference_bindings=runtime.inference,
        prompt_template=runtime.prompt_template,
        carried_result_columns=runtime.carried_result_columns,
        concurrency=(1, 1),
    )
    assert actual is transform
    processor = build.call_args.args[0]
    for name in ("max_num_batched_tokens", "gpu_memory_utilization"):
        assert getattr(config.execution, name) is None
        assert name not in config.execution.model_dump()
        assert name not in config.execution.model_json_schema()["properties"]
        assert name not in processor.engine_kwargs
    assert processor.max_model_len == 32768
    assert processor.tokenize_in_engine is False
    assert processor.engine_kwargs["media_io_kwargs"] == {"video": {"num_frames": -1, "fps": 2}}
    assert processor.prepare_model_config_kwargs == dict(runtime.inference.prepare_model_config_kwargs)
    assert processor.chat_template_kwargs == dict(runtime.inference.chat_template_kwargs)
    assert build.call_args.kwargs["preprocess"].keywords["prompt_template"] == runtime.prompt_template


def test_processing_preserves_legacy_requests(
    config: ResolvedMultimodalCaptionConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shared addresses and canonical results preserve the old request/preparation boundary."""
    prompt = "Describe the video." if config.context.variant == "video_only" else "Describe: {ego_trajectory_context}"
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        {
            **config.model_dump(),
            "inference": {"prompt": {"mode": "custom", "template": prompt}},
            "output": {**config.output.model_dump(), "result_key": "request_test"},
        }
    )
    write_episodes(config)
    runtime = resolve_runtime(config)
    enrichment_input = inputs.open_enrichment_input(resolve_bindings(config))
    source = selection_datasource(attempt_all(enrichment_input), columns=EPISODE_SCHEMA.names)
    batch = pa.concat_tables([batch for task in source.get_read_tasks(1) for batch in task()])
    captured = {}

    class Rows:
        def map_batches(self, function: object, **_kwargs: object) -> pa.Table:
            return function(batch)

    def capture(rows: pa.Table, request: object, *_args: object, **kwargs: object) -> object:
        captured.update(rows=rows, request=request, **kwargs)
        return rows

    monkeypatch.setattr(pipeline, "caption_rows", capture)
    monkeypatch.setattr(pipeline, "validate_model_directory", lambda *_args, **_kwargs: tmp_path)
    scope = SimpleNamespace(
        result_schema=enrichment_input.bindings.spec.result_schema,
        selected_rows=4,
        read=lambda _columns: Rows(),
        write=Mock(),
    )
    pipeline.caption_episodes(scope, config=config, runtime=runtime)
    assert captured["max_rows"] == 4
    request = captured["request"]
    assert request.prompt_template == prompt
    assert request.media == MediaColumns(uri="media_location", size="media_size_bytes", sha256="media_sha256")
    assert request.identity_columns == (
        ("episode_id", "materialization_digest", "camera_key", "media_location", "media_size_bytes", "media_sha256")
        if config.context.variant == "video_only"
        else (
            "episode_id",
            "materialization_digest",
            "camera_key",
            "media_location",
            "media_size_bytes",
            "media_sha256",
            "timestamp_source",
            "ego_sensor_key",
            "ego_sensor_type",
            "ego_media_location",
            "ego_media_size_bytes",
            "ego_media_sha256",
        )
    )
    assert request.carried_result_columns == (() if config.context.variant == "video_only" else ("context_digest",))
    assert request.inference.video_fps == 2.0
    assert request.inference.assistant_prefill is None
    assert dict(request.inference.request_mm_processor_kwargs) == {"do_sample_frames": False}
    assert dict(request.inference.engine_kwargs) == {"max_model_len": 32768}
    assert dict(request.inference.chat_template_kwargs) == {"enable_thinking": False}
    assert dict(request.inference.prepare_model_config_kwargs) == {}
    assert request.inference.sampling_params is None
    assert request.inference.tokenize_in_engine is False
    for original, projected in zip(batch.to_pylist(), captured["rows"].to_pylist(), strict=True):
        assert (projected["fragment_id"], projected["row_offset"]) == (original["fragment_id"], original["row_offset"])
        assert projected["episode_id"] == original["episode_id"]
    fetched = fetch_media_batch(captured["rows"], media=request.media, storage_profile="default", attempts=1)
    prepared = request.context_stage(fetched, storage_profile="default", attempts=1)
    assert prepared["download_error_type"].null_count == prepared.num_rows
    for row in prepared.to_pylist():
        expected_prompt = row.get("rendered_prompt", request.prompt_template)
        messages = caption_llm_preprocess(
            row,
            prompt_template=request.prompt_template,
            request_mm_processor_kwargs=request.inference.request_mm_processor_kwargs,
            sampling_params=resolved_sampling_params(request.inference),
        )
        assert messages["messages"][0]["content"][1]["text"] == expected_prompt
        _assert_terminal_projection(row, request, runtime, enrichment_input.bindings.spec)


def test_runtime_resolves_once_through_bindings_and_processing(
    config: ResolvedMultimodalCaptionConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The real entry point, bindings and processing share one resolved runtime across module aliases."""
    write_episodes(config)
    runtimes = []

    def capture_runtime(config: ResolvedMultimodalCaptionConfig) -> CaptionRuntime:
        runtime = resolve_runtime(config)
        runtimes.append(runtime)
        return runtime

    resolve = Mock(side_effect=capture_runtime)
    bind = Mock(wraps=resolve_bindings)
    process = Mock(wraps=pipeline.caption_episodes)
    source = Mock()
    scope = SimpleNamespace(read=Mock(return_value=source), write=Mock())
    caption_rows = Mock(return_value=object())

    def run(bindings: EnrichmentBindings, **callbacks: Any) -> SimpleNamespace:  # noqa: ANN401 -- runner callbacks.
        assert bindings.spec.result_contract == runtimes[0].contract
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
    monkeypatch.setattr(pipeline, "caption_rows", caption_rows)
    pipeline.run_config(config)

    resolve.assert_called_once_with(config)
    runtime = runtimes[0]
    bind.assert_called_once_with(config, runtime=runtime)
    process.assert_called_once_with(scope, config=config, runtime=runtime)
    assert bind.call_args.kwargs["runtime"] is runtime
    assert process.call_args.kwargs["runtime"] is runtime
    scope.read.assert_called_once_with(runtime.source_columns)
    assert source.map_batches.call_args.args[0] is runtime.project_batch
    request = caption_rows.call_args.args[1]
    assert request.inference is runtime.inference
    assert request.context_stage is runtime.context_stage
    scope.write.assert_called_once_with(caption_rows.return_value)


def test_preregistration_and_pinned_validation_accept_named_fields(
    config: ResolvedMultimodalCaptionConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reordered base fields and nonnullable disjoint fields work without prior validation proof."""
    dataset = write_episodes(config)
    table = dataset.to_table()
    table = table.select(list(reversed(table.schema.names)))
    table = table.append_column(pa.field("unrelated", pa.string(), nullable=False), pa.array(["keep"] * table.num_rows))
    lance.write_dataset(table, dataset.uri, mode="overwrite", data_storage_version="2.2")
    queries = []
    sql = lance.LanceDataset.sql

    def record_sql(self: lance.LanceDataset, query: str) -> Any:  # noqa: ANN401 -- Lance query builder.
        queries.append(query)
        return sql(self, query)

    def open_pinned(bindings: EnrichmentBindings, **_kwargs: object) -> None:
        pinned = inputs.open_enrichment_input(bindings)
        assert pinned.dataset.to_table(columns=["unrelated"])["unrelated"].to_pylist() == ["keep"] * table.num_rows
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


@pytest.mark.parametrize("registered", [False, True])
def test_pipeline_always_rejects_unsupported_storage(
    config: ResolvedMultimodalCaptionConfig, monkeypatch: pytest.MonkeyPatch, *, registered: bool
) -> None:
    """A compatible registered pair cannot bypass the invocation's storage-format boundary."""
    dataset = write_episodes(config)
    lance.write_dataset(dataset.to_table(), dataset.uri, mode="overwrite", data_storage_version="2.0")
    if registered:
        lance.dataset(dataset.uri).add_columns(resolve_bindings(config).spec.output_fields)
    monkeypatch.setattr(pipeline, "run_enrichment", Mock(side_effect=AssertionError("must reject before shared run")))
    with pytest.raises(ValueError, match=r"data_storage_version='2\.0'; expected '2\.2'"):
        pipeline.run_config(config)


def _assert_terminal_projection(
    row: dict[str, Any],
    request: CaptionRequest,
    runtime: CaptionRuntime,
    spec: EnrichmentSpec,
) -> None:
    """Exercise real terminal construction/validation before the adapter drops transient source columns."""
    assert spec.validate_batch is not None
    for status in ("success", "truncated", "error"):
        failed = status == "error"
        outcome = {
            "caption": None if failed else "A vehicle moves ahead.",
            "status": status,
            "prompt_token_count": None if failed else 4,
            "generated_token_count": (
                None if failed else resolved_max_output_tokens(request.inference) if status == "truncated" else 8
            ),
            "error_type": "ItemMediaError" if failed else None,
            "error_message": "Camera unavailable" if failed else None,
        }
        terminal_input = {**row, "context_digest": None} if failed else row
        expected = runtime.build_terminal_row(terminal_input, **outcome)
        runtime.validate_staged_row(expected)
        actual = request.build_terminal_row(terminal_input, **outcome)
        assert set(actual) == set(spec.result_schema.names)
        assert actual == {name: expected[name] for name in spec.result_schema.names}
        for terminal_batch in pa.Table.from_pylist([actual], schema=spec.result_schema).to_batches():
            spec.validate_batch(terminal_batch)
        caption_field, metadata_field = spec.output_fields.names
        assert actual[metadata_field]["status"] == status
        if failed:
            assert actual[caption_field] is None
            if "ego_sensor_key" in row:
                assert actual[metadata_field]["context_digest"] is None
            invalid = {**outcome, "status": "success", "error_type": None, "error_message": None}
            with pytest.raises(ValueError, match="terminal success requires a string caption"):
                request.build_terminal_row(terminal_input, **invalid)


def _set_descriptor_location(row: dict[str, Any], source: str, camera_key: str, field: str, location: str) -> None:
    for descriptor in row[source]:
        if source == "sensor_media" or descriptor["camera_key"] == camera_key:
            descriptor[field] = location


@pytest.mark.parametrize("s3_source", ["camera_media", "sensor_media"])
@pytest.mark.parametrize("location_field", ["media_location", "index_uri"])
@pytest.mark.parametrize("malformed_unselected", [False, True])
def test_resume_discovers_media_storage_without_readiness(
    config: ResolvedMultimodalCaptionConfig,
    monkeypatch: pytest.MonkeyPatch,
    s3_source: str,
    location_field: str,
    *,
    malformed_unselected: bool,
) -> None:
    """A saved selection starts with descriptor-derived credentials even when proof skips validation."""
    if s3_source == "sensor_media" and config.context.variant == "video_only":
        pytest.skip("Camera-only processing has no Ego descriptor")
    config = config.model_copy(
        update={
            "execution": config.execution.model_copy(
                update={"storage_profile": "test-profile", "max_fragments": 1 if malformed_unselected else None}
            )
        }
    )
    dataset = write_episodes(config)
    rows = dataset.to_table().to_pylist()
    location = "s3://example-bucket/input/" + ("camera.mp4" if s3_source == "camera_media" else "ego.mcap")
    if location_field == "index_uri":
        location += ".index.arrow"
    for row in () if malformed_unselected else rows:
        _set_descriptor_location(row, s3_source, config.context.camera_key, location_field, location)
    lance.write_dataset(
        pa.Table.from_pylist(rows, schema=dataset.schema),
        dataset.uri,
        mode="overwrite",
        max_rows_per_file=2,
        data_storage_version="2.2",
    )
    monkeypatch.setattr(inputs, "input_is_validated", lambda *_args, **_kwargs: True)
    attempt = reconcile_and_select_attempt(inputs.open_enrichment_input(resolve_bindings(config)))
    assert len(attempt.selected) == (1 if malformed_unselected else 2)
    assert attempt.workspace is not None
    if malformed_unselected:
        # Later appends are outside the saved selection but still visible to storage discovery.
        locations = ["s3://", "s3:///object", "s3://host[0]/object", "s3://example-bucket/\nkey", location]
        appended = []
        for index, appended_location in enumerate(locations):
            row = deepcopy(rows[0])
            row["episode_id"] = f"appended-{index}"
            _set_descriptor_location(row, s3_source, config.context.camera_key, location_field, appended_location)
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
        caption_bindings, "validate_readiness", Mock(side_effect=AssertionError("proof must skip validation"))
    )
    monkeypatch.setattr(EnrichmentBindings, "storage_env_vars", storage)
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", start)
    with pytest.raises(StartupCapturedError):
        pipeline.run_config(config)
    assert captured["locations"] == (location,)
    assert captured["runtime_env_vars"] == {"TEST_PROFILE": "test-profile"}
    assert captured["local_resources"] == pipeline.curator_io_resources()
