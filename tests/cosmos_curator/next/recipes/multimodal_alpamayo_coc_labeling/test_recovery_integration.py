# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh-cluster replay of the actual episode preparation and regroup graph."""

import json
import os
from collections import Counter
from functools import partial
from pathlib import Path

import lance
import pyarrow as pa
import pytest
import ray

from cosmos_curator.next.enrichment.execution import ProcessingScope
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling import pipeline, processing
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_bindings, resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.contracts import field_names, result_contract
from cosmos_curator.next.recipes.multimodal_split.aligned_records import EPISODE_SCHEMA
from tests.cosmos_curator.next.enrichment.fresh_cluster import assert_fresh_cluster_resume
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver, start_local_cluster
from tests.cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.conftest import (
    RECIPE,
    CpuResponseProcessor,
    mixed_rows,
    recording_prepare,
    stand_inference_units,
    terminal_rows,
)


def _write_input(config: ResolvedConfig) -> pa.Table:
    root = Path(config.input.episodes_lance_uri).parent
    original = pa.Table.from_pylist(mixed_rows(root), schema=EPISODE_SCHEMA)
    lance.write_dataset(original, config.input.episodes_lance_uri, max_rows_per_file=2, data_storage_version="2.2")
    return original


def assert_clean_reference(config: ResolvedConfig, original: pa.Table) -> None:
    """Compare recovered publication to the same planner/media path without Ray faults."""
    bindings = resolve_bindings(config)
    rows = [
        {**row, "fragment_id": index // 2, "row_offset": index % 2} for index, row in enumerate(original.to_pylist())
    ]
    clean = terminal_rows(rows, config, bindings.spec.result_schema)
    columns = ["episode_id", *bindings.spec.output_fields.names]
    output = lance.dataset(config.input.episodes_lance_uri).to_table()
    assert output.select(original.column_names).equals(original)
    assert output.select(columns).sort_by("episode_id").equals(clean.select(columns).sort_by("episode_id"))


def _process(scope: ProcessingScope, config: ResolvedConfig) -> None:
    runtime = resolve_runtime(config)
    processing.process(scope, config=runtime, columns=EPISODE_SCHEMA.names, contract=result_contract(runtime))
    report = scope.report
    assert report is not None
    if report.rows:
        assert report.stats is not None
        assert sum("ReadLanceFragment" in item["operator"] for item in report.stats["operators"]) == 1


def assert_post_regroup_resume(config_json: str) -> None:
    """Recover completed episode checkpoints without redoing event inference."""
    config = ResolvedConfig.model_validate_json(config_json)
    original = _write_input(config)
    root = Path(config.input.episodes_lance_uri).parent
    completed_preparation = Counter()

    def before_resume() -> None:
        completed_preparation.update(json.loads(line) for line in (root / "preparation.jsonl").read_text().splitlines())

    def work_logs() -> dict[str, list[str]]:
        records = [json.loads(line) for line in (root / "inference.jsonl").read_text().splitlines()]
        calls = Counter(event for _, event in records)
        assert calls
        assert max(calls.values()) == 1, calls
        prepared = [json.loads(line) for line in (root / "preparation.jsonl").read_text().splitlines()]
        return {"preparation": sorted(set(prepared))}

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(processing, "validate_model_directory", lambda *_args, **_kwargs: Path("/cpu/stand-in"))
        monkeypatch.setattr(processing, "ProcessorTokenCounter", lambda **_kwargs: lambda *_args: 100)
        monkeypatch.setattr(processing, "prepare_episode", partial(recording_prepare, root=str(root)))
        monkeypatch.setattr(processing, "build_processor", lambda *_args, **_kwargs: CpuResponseProcessor(str(root)))
        summary = assert_fresh_cluster_resume(
            RECIPE, config, process=_process, work_logs=work_logs, num_cpus=4, before_resume=before_resume
        )
    output = lance.dataset(config.input.episodes_lance_uri).to_table()
    assert output.select(original.column_names).equals(original)
    assert summary["alpamayo_coc"]["episodes"] == {"success": 2, "partial": 1, "error": 2, "no_eligible_events": 1}
    assert summary["errors"] == 2
    if config.labeling.mode == "custom":
        events_field, _ = field_names(resolve_runtime(config))
        successes = [
            event for row in output.to_pylist() for event in row[events_field] or () if event["status"] == "success"
        ]
        report = summary["alpamayo_coc"]
        assert report["labeling_mode"] == "custom"
        assert report["prompt_source"] == "packaged"
        assert report["prompt_sha256"] == summary["result_contract"]["labeling"]["prompt_sha256"]
        assert "successful_events" not in report
        assert report["events"].get("success", 0) == len(successes)
        assert report["annotation_presence"]["chain_of_causation"] == sum(
            event["annotation"]["chain_of_causation"] is not None for event in successes
        )
    counts = Counter(json.loads(line) for line in (root / "preparation.jsonl").read_text().splitlines())
    assert all(counts[episode] == count for episode, count in completed_preparation.items())
    assert counts == dict.fromkeys(original["episode_id"].to_pylist(), 1)
    assert_clean_reference(config, original)


def assert_empty_actions_resume(config_json: str) -> None:
    """Recover the processor-free plan on a new cluster without redoing checkpointed episodes."""
    config = ResolvedConfig.model_validate_json(config_json)
    config = ResolvedConfig.resolve_data({**config.model_dump(), "selection": {"selected_actions": []}})
    original = _write_input(config)
    root = Path(config.input.episodes_lance_uri).parent

    def work_logs() -> dict[str, list[str]]:
        prepared = [json.loads(line) for line in (root / "preparation.jsonl").read_text().splitlines()]
        return {"preparation": prepared}

    def unexpected_processor(*_args: object, **_kwargs: object) -> None:
        pytest.fail("empty action selection must not validate assets or construct inference/counter stages")

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(processing, "validate_model_directory", unexpected_processor)
        monkeypatch.setattr(processing, "ProcessorTokenCounter", unexpected_processor)
        monkeypatch.setattr(processing, "prepare_episode", partial(recording_prepare, root=str(root)))
        monkeypatch.setattr(processing, "build_processor", unexpected_processor)
        summary = assert_fresh_cluster_resume(RECIPE, config, process=_process, work_logs=work_logs, num_cpus=4)
    assert summary["alpamayo_coc"]["episodes"] == {"no_eligible_events": 5, "error": 1}
    assert summary["alpamayo_coc"]["events"] == {}
    assert not (root / "inference.jsonl").exists()
    assert_clean_reference(config, original)


def fail_before_assembly(_group: pa.Table, **_kwargs: object) -> pa.Table:
    """Fail assembly in the test so no episode can checkpoint before the restart."""
    msg = "deliberate pre-checkpoint regroup failure"
    raise RuntimeError(msg)


def assert_pre_regroup_replay(config_json: str) -> None:
    """Replay all uncheckpointed events on a new cluster after the inference barrier."""
    config = ResolvedConfig.model_validate_json(config_json)
    original = _write_input(config)
    root = Path(config.input.episodes_lance_uri).parent
    try:
        start_local_cluster(4)
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(processing, "validate_model_directory", lambda *_args, **_kwargs: Path("/cpu/stand-in"))
            monkeypatch.setattr(processing, "ProcessorTokenCounter", lambda **_kwargs: lambda *_args: 100)
            monkeypatch.setattr(
                processing, "build_processor", lambda *_args, **_kwargs: CpuResponseProcessor(str(root))
            )
            with monkeypatch.context() as failure:
                failure.setattr(processing, "assemble", fail_before_assembly)
                with pytest.raises(Exception, match="deliberate pre-checkpoint regroup failure"):
                    pipeline.run_config(config)
            before = [json.loads(line) for line in (root / "inference.jsonl").read_text().splitlines()]
            assert before
            fields = field_names(resolve_runtime(config))
            pending = lance.dataset(config.input.episodes_lance_uri).to_table(columns=list(fields))
            assert pending.column(0).null_count == len(original)
            ray.shutdown()
            start_local_cluster(4)
            summary = pipeline.run_config(config)
        after = [json.loads(line) for line in (root / "inference.jsonl").read_text().splitlines()]
        assert Counter(event for _, event in after) == {event: 2 for _, event in before}
        output = lance.dataset(config.input.episodes_lance_uri).to_table()
        assert output.select(original.column_names).equals(original)
        assert summary["alpamayo_coc"]["episodes"] == {"success": 2, "partial": 1, "error": 2, "no_eligible_events": 1}
        assert summary["errors"] == 2
        assert_clean_reference(config, original)
    finally:
        ray.shutdown()


class RestartingActor:
    """Exit one real actor before producing output; its replacement performs inference."""

    def __init__(self, root: str) -> None:
        """Bind the shared fault-claim and work-log directory."""
        self.root = root

    def __call__(self, batch: pa.Table) -> pa.Table:
        """Exit once across incarnations, then run the actual response seam."""
        claim = Path(self.root) / "worker-death.claim"
        try:
            descriptor = os.open(str(claim), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            os.write(descriptor, str(os.getpid()).encode())
            os.close(descriptor)
            os._exit(17)
        return stand_inference_units(batch, root=self.root)


class CpuActorProcessor:
    """Keep actual preparation/regroup while exercising Ray's default actor recovery."""

    def __init__(self, root: str) -> None:
        """Bind the shared fault directory."""
        self.root = root

    def __call__(self, dataset: ray.data.Dataset) -> ray.data.Dataset:
        """Apply the actor with Ray's default restart policy."""
        return dataset.map_batches(
            RestartingActor,
            fn_constructor_kwargs={"root": self.root},
            batch_format="pyarrow",
            batch_size=1,
            compute=ray.data.ActorPoolStrategy(size=1),
        )


def assert_worker_restart(config_json: str) -> None:
    """Recover an actual worker death without duplicating completed inference."""
    config = ResolvedConfig.model_validate_json(config_json)
    original = _write_input(config)
    root = Path(config.input.episodes_lance_uri).parent
    try:
        start_local_cluster(4)
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(processing, "validate_model_directory", lambda *_args, **_kwargs: Path("/cpu/stand-in"))
            monkeypatch.setattr(processing, "ProcessorTokenCounter", lambda **_kwargs: lambda *_args: 100)
            monkeypatch.setattr(processing, "build_processor", lambda *_args, **_kwargs: CpuActorProcessor(str(root)))
            pipeline.run_config(config)
        assert (root / "worker-death.claim").exists()
        assert_clean_reference(config, original)
        calls = [json.loads(line)[1] for line in (root / "inference.jsonl").read_text().splitlines()]
        assert max(Counter(calls).values()) == 1
    finally:
        ray.shutdown()


@pytest.mark.integration
@pytest.mark.parametrize(
    "scenario",
    [
        "assert_post_regroup_resume",
        "assert_pre_regroup_replay",
        "assert_worker_restart",
        "assert_empty_actions_resume",
    ],
)
def test_fresh_cluster_episode_recovery(config: ResolvedConfig, scenario: str) -> None:
    """Use real Ray, actual synthetic media and shared Lance publication with stand-in generation."""
    run_in_fresh_driver(f"{__name__}:{scenario}", config.model_dump_json(), timeout=240)


@pytest.mark.integration
def test_structured_recovered_reporting(config: ResolvedConfig) -> None:
    """Reuse the existing fresh-cluster scenario for nullable annotations and recovered counts."""
    config = ResolvedConfig.resolve_data({**config.model_dump(), "labeling": {"mode": "custom"}})
    run_in_fresh_driver(f"{__name__}:assert_post_regroup_resume", config.model_dump_json(), timeout=240)
