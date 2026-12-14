# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise clip scoring after interrupted processing on a fresh Ray cluster."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.filters.collector import FilterFrameCollector
from cosmos_curator.next.recipes.clip_scores import pipeline, processing
from cosmos_curator.next.recipes.clip_scores.bindings import resolve_bindings, scorer_contract_ids
from cosmos_curator.next.recipes.clip_scores.config import ResolvedClipScoresConfig
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA
from tests.cosmos_curator.next.enrichment.conformance import RecipeUnderTest
from tests.cosmos_curator.next.enrichment.fresh_cluster import assert_fresh_cluster_resume
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver
from tests.cosmos_curator.next.recipes.clip_scores import test_clip_scores
from tests.cosmos_curator.next.recipes.clip_scores.test_conformance import _recontract, _retune

clip_row = test_clip_scores.clip_row
config_data = test_clip_scores.config_data
encoded_clip = test_clip_scores.encoded_clip  # required by the imported clip_row fixture
score_clip_batch = test_clip_scores.score_clip_batch


def assert_clip_scores_resume(config_json: str) -> None:
    """Run the real score plan and record the clips actually decoded by its workers."""
    config = ResolvedClipScoresConfig.model_validate_json(config_json)
    uri = config.input.clips_lance_uri
    clips = lance.dataset(uri).to_table(columns=["clip_uri", "clip_id"])
    clip_by_path = {Path(row["clip_uri"]): row["clip_id"] for row in clips.to_pylist()}
    decode_log = Path(uri).with_name("decoded-clips.txt")
    decode_clip = processing.decode_clip

    def record_decode(path: Path, collector: FilterFrameCollector) -> None:
        with decode_log.open("a", encoding="utf-8") as log:
            log.write(f"{clip_by_path[path]}\n")
        decode_clip(path, collector)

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


@pytest.mark.integration
def test_checkpoint_resume_on_fresh_cluster(
    config_data: test_clip_scores.ScoreConfigData,
    clip_row: dict[str, Any],
    tmp_path: Path,
    score_clip_batch: Callable[[], pa.Table],
) -> None:
    """Publish every score after an interruption without decoding durable spans again."""
    config = ResolvedClipScoresConfig.resolve_data(
        config_data("blockiness", "blockiness_dense"), overrides=["execution.rows_per_checkpoint=2"]
    )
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
    run_in_fresh_driver(f"{__name__}:assert_clip_scores_resume", config.model_dump_json())

    score_columns = list(scorer_contract_ids(config))
    published = lance.dataset(uri).to_table(columns=["span_id", *score_columns])
    assert sorted(published["span_id"].to_pylist()) == sorted(row["span_id"] for row in rows)
    for column in score_columns:
        assert [result["status"] for result in published[column].to_pylist()] == ["ok"] * len(rows)

    # Each published span is backed by a hard link to the same reference clip.
    reference = score_clip_batch()
    for column in score_columns:
        assert published[column].type == reference[column].type
        assert published[column].to_pylist() == reference[column].to_pylist() * len(rows)
