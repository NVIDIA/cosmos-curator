# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise clip scoring after interrupted processing on a fresh Ray cluster."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest
import ray

from cosmos_curator.next.filters.aesthetic.plugin import AestheticFilter
from cosmos_curator.next.filters.collector import FilterFrameCollector
from cosmos_curator.next.filters.config import FilterBlockConfig, FrameFilterConfig
from cosmos_curator.next.filters.contracts import FILTER_RESULTS_FIELD, FilterResult
from cosmos_curator.next.filters.stage import FrameFilterStage
from cosmos_curator.next.recipes.clip_scores import pipeline, processing
from cosmos_curator.next.recipes.clip_scores.bindings import resolve_bindings, scorer_contract_ids
from cosmos_curator.next.recipes.clip_scores.config import ResolvedClipScoresConfig
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA
from tests.cosmos_curator.next.enrichment.conformance import RecipeUnderTest
from tests.cosmos_curator.next.enrichment.fresh_cluster import assert_fresh_cluster_resume
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver, start_local_cluster
from tests.cosmos_curator.next.recipes.clip_scores import test_clip_scores
from tests.cosmos_curator.next.recipes.clip_scores.test_conformance import _recontract, _retune

clip_row = test_clip_scores.clip_row
config_data = test_clip_scores.config_data
encoded_clip = test_clip_scores.encoded_clip  # required by the imported clip_row fixture
score_clip_batch = test_clip_scores.score_clip_batch


def _decode_recorder(uri: str) -> tuple[Path, Callable[[Path, FilterFrameCollector], None]]:
    clips = lance.dataset(uri).to_table(columns=["clip_uri", "clip_id"])
    clip_by_path = {Path(row["clip_uri"]): row["clip_id"] for row in clips.to_pylist()}
    decode_log = Path(uri).with_name("decoded-clips.txt")
    decode_clip = processing.decode_clip

    def record_decode(path: Path, collector: FilterFrameCollector) -> None:
        with decode_log.open("a", encoding="utf-8") as log:
            log.write(f"{clip_by_path[path]}\n")
        decode_clip(path, collector)

    return decode_log, record_decode


def assert_clip_scores_resume(config_json: str) -> None:
    """Run the real CPU score plan and record the clips its workers decode."""
    config = ResolvedClipScoresConfig.model_validate_json(config_json)
    decode_log, record_decode = _decode_recorder(config.input.clips_lance_uri)

    def score_and_record(batch: pa.Table, **kwargs: Any) -> pa.Table:  # noqa: ANN401 -- forward the UDF's kwargs
        # A patch in the driver does not reach the scorer's globals in Ray workers.
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(processing, "decode_clip", record_decode)
            return processing.score_batch(batch, **kwargs)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(pipeline, "score_batch", score_and_record)
        assert_fresh_cluster_resume(
            RecipeUnderTest(pipeline, resolve_bindings, _retune, _recontract),
            config,
            process=pipeline.score_clips,
            work_logs=lambda: {"decode": decode_log.read_text(encoding="utf-8").splitlines()},
            num_cpus=4,
        )


def assert_clip_scores_gpu_resume(config_json: str) -> None:
    """Run the real GPU score plan with logical GPUs and record its decode and evaluation work."""
    config = ResolvedClipScoresConfig.model_validate_json(config_json)
    uri = config.input.clips_lance_uri
    decode_log, record_decode = _decode_recorder(uri)
    evaluate_log = Path(uri).with_name("evaluated-clips.txt")

    def prepare_and_record(batch: pa.Table, **kwargs: Any) -> pa.Table:  # noqa: ANN401 -- forward the UDF's kwargs
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(processing, "decode_clip", record_decode)
            return processing.prepare_gpu_batch(batch, **kwargs)

    def stub_evaluate(plugin: AestheticFilter, _prepared: object, _sample: object) -> FilterResult:
        return FilterResult(name=plugin.config.name, kind=plugin.config.kind, passed=None, score=0.5)

    class StubAestheticStage(FrameFilterStage):
        def __init__(self, *, filter_config: FrameFilterConfig, block: FilterBlockConfig, batch_size: int) -> None:
            # Install the model stubs for the lifetime of this isolated Ray actor.
            monkeypatch = pytest.MonkeyPatch()
            monkeypatch.setattr(AestheticFilter, "load", lambda _plugin, **_kwargs: None)
            monkeypatch.setattr(AestheticFilter, "evaluate", stub_evaluate)
            super().__init__(filter_config=filter_config, block=block, batch_size=batch_size)

        def __call__(self, batch: pa.Table) -> pa.Table:
            output = super().__call__(batch)
            with evaluate_log.open("a", encoding="utf-8") as log:
                for clip_id, results in zip(output["clip_id"], output[FILTER_RESULTS_FIELD.name], strict=True):
                    if results.as_py():
                        log.write(f"{clip_id.as_py()}\n")
            return output

    def start_ray(_bindings: object) -> None:
        if not ray.is_initialized():
            start_local_cluster(4, num_gpus=1)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(pipeline, "FrameFilterStage", StubAestheticStage)
        monkeypatch.setattr(pipeline, "prepare_gpu_batch", prepare_and_record)
        # This scenario tests resume, not worker-environment provisioning.
        monkeypatch.setattr(pipeline, "ray_data_gpu_runtime_env", lambda _env: None)
        monkeypatch.setattr(AestheticFilter, "preflight", lambda _plugin: None)
        monkeypatch.setattr(pipeline, "start_ray", start_ray)
        assert_fresh_cluster_resume(
            RecipeUnderTest(pipeline, resolve_bindings, _retune, _recontract),
            config,
            process=pipeline.score_clips,
            work_logs=lambda: {
                "decode": decode_log.read_text(encoding="utf-8").splitlines(),
                "evaluate": evaluate_log.read_text(encoding="utf-8").splitlines(),
            },
            num_cpus=4,
            num_gpus=1,
        )


def _assert_checkpoint_resume(
    config: ResolvedClipScoresConfig, clip_row: dict[str, Any], tmp_path: Path, scenario: str
) -> pa.Table:
    rows = []
    duration_ns = clip_row["clip_duration_ns"]
    for index in range(4):
        path = tmp_path / f"clip-{index}.mp4"
        path.hardlink_to(clip_row["clip_uri"])
        rows.append(
            clip_row
            | {
                "span_id": f"span-{index}",
                "clip_id": f"clip-{index}",
                "clip_uri": str(path),
                "start_ns": index * duration_ns,
                "end_ns": (index + 1) * duration_ns,
            }
        )
    uri = config.input.clips_lance_uri
    lance.write_dataset(
        pa.Table.from_pylist(rows, schema=CLIP_SCHEMA), uri, max_rows_per_file=2, data_storage_version="2.2"
    )
    run_in_fresh_driver(f"{__name__}:{scenario}", config.model_dump_json())

    score_columns = list(scorer_contract_ids(config))
    published = lance.dataset(uri).to_table(columns=["span_id", *score_columns])
    assert sorted(published["span_id"].to_pylist()) == sorted(row["span_id"] for row in rows)
    for column in score_columns:
        assert [result["status"] for result in published[column].to_pylist()] == ["ok"] * len(rows)
    return published


@pytest.mark.integration
def test_checkpoint_resume_on_fresh_cluster(
    config_data: test_clip_scores.ScoreConfigData,
    clip_row: dict[str, Any],
    tmp_path: Path,
    score_clip_batch: Callable[[], pa.Table],
) -> None:
    """Publish every CPU score after an interruption without decoding durable spans again."""
    config = ResolvedClipScoresConfig.resolve_data(
        config_data("blockiness", "blockiness_dense"), overrides=["execution.rows_per_checkpoint=2"]
    )
    published = _assert_checkpoint_resume(config, clip_row, tmp_path, assert_clip_scores_resume.__name__)
    # Each published span is backed by a hard link to the same reference clip.
    reference = score_clip_batch()
    for column in scorer_contract_ids(config):
        assert published[column].type == reference[column].type
        assert published[column].to_pylist() == reference[column].to_pylist() * published.num_rows


@pytest.mark.integration
def test_gpu_checkpoint_resume_on_fresh_cluster(
    config_data: test_clip_scores.ScoreConfigData, clip_row: dict[str, Any], tmp_path: Path
) -> None:
    """Publish every GPU score after an interruption without repeating durable decode or evaluation work."""
    data = config_data()
    data["scorers"] = [{"kind": "aesthetic", "name": "aesthetic"}]
    config = ResolvedClipScoresConfig.resolve_data(data, overrides=["execution.rows_per_checkpoint=2"])
    _assert_checkpoint_resume(config, clip_row, tmp_path, assert_clip_scores_gpu_resume.__name__)
