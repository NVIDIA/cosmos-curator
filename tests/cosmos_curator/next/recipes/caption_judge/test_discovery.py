# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for same-table and cross-table clip discovery and pre-judge classification."""

from pathlib import Path

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.append.attempts import reconcile_and_select_attempt
from cosmos_curator.next.enrichment.contracts import owned_fields
from cosmos_curator.next.recipes.caption_judge import discovery, pipeline
from cosmos_curator.next.recipes.caption_judge.bindings import resolve_bindings
from cosmos_curator.next.recipes.caption_judge.config import ResolvedCaptionJudgeConfig
from cosmos_curator.next.recipes.caption_judge.discovery import discover_items
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA
from tests.cosmos_curator.next.append.helpers import replace_ray
from tests.cosmos_curator.next.recipes.caption_judge.conftest import (
    CAPTION_META_TYPE,
    CLIP_TABLE_SCHEMA,
    discover_all,
    make_caption_meta,
    make_config,
)


def test_same_table_discovery_classifies_all_pre_judge_states(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Same-table discovery skips null clip_ids and classifies every pre-judge state."""
    # Split duplicate IDs across read batches.
    monkeypatch.setattr(discovery, "_BATCH_SIZE", 2)
    rows = [
        # Failed transcode span: null clip_id is ignored.
        {
            "clip_id": None,
            "clip_uri": None,
            "clip_size_bytes": None,
            "caption_baseline_v1": None,
            "caption_baseline_v1_metadata": None,
            "caption_candidate_v1": None,
            "caption_candidate_v1_metadata": None,
        },
        # Duplicate clip_id -> single not_comparable work item.
        {
            "clip_id": "dup-1",
            "clip_uri": "/data/dup.mp4",
            "clip_size_bytes": 10,
            "caption_baseline_v1": "a",
            "caption_baseline_v1_metadata": make_caption_meta(),
            "caption_candidate_v1": "b",
            "caption_candidate_v1_metadata": make_caption_meta(),
        },
        {
            "clip_id": "dup-1",
            "clip_uri": "/data/dup.mp4",
            "clip_size_bytes": 10,
            "caption_baseline_v1": "a",
            "caption_baseline_v1_metadata": make_caption_meta(),
            "caption_candidate_v1": "b",
            "caption_candidate_v1_metadata": make_caption_meta(),
        },
        # Terminal error in baseline metadata.
        {
            "clip_id": "err-1",
            "clip_uri": "/data/err.mp4",
            "clip_size_bytes": 10,
            "caption_baseline_v1": None,
            "caption_baseline_v1_metadata": make_caption_meta(
                status="error", error_type="ItemMediaError", error_message="missing mp4"
            ),
            "caption_candidate_v1": "ok caption",
            "caption_candidate_v1_metadata": make_caption_meta(),
        },
        # Missing/blank caption without terminal error metadata -> not_comparable.
        {
            "clip_id": "blank-1",
            "clip_uri": "/data/blank.mp4",
            "clip_size_bytes": 10,
            "caption_baseline_v1": "hello",
            "caption_baseline_v1_metadata": None,
            "caption_candidate_v1": "   ",
            "caption_candidate_v1_metadata": None,
        },
        # Unchanged identical captions -> unchanged.
        {
            "clip_id": "same-1",
            "clip_uri": "/data/same.mp4",
            "clip_size_bytes": 10,
            "caption_baseline_v1": "Exact same caption.",
            "caption_baseline_v1_metadata": make_caption_meta(model_id="m1"),
            "caption_candidate_v1": "Exact same caption.",
            "caption_candidate_v1_metadata": make_caption_meta(model_id="m2"),
        },
        # Missing clip_uri on differing pair -> not_comparable.
        {
            "clip_id": "nouri-1",
            "clip_uri": None,
            "clip_size_bytes": 10,
            "caption_baseline_v1": "caption a",
            "caption_baseline_v1_metadata": make_caption_meta(),
            "caption_candidate_v1": "caption b",
            "caption_candidate_v1_metadata": make_caption_meta(),
        },
        # Valid differing pair (including truncated status on one side) -> judge_candidate.
        {
            "clip_id": "ok-1",
            "clip_uri": "/data/ok.mp4",
            "clip_size_bytes": 256,
            "caption_baseline_v1": "caption a",
            "caption_baseline_v1_metadata": make_caption_meta(status="truncated", model_id="base-id"),
            "caption_candidate_v1": "caption b",
            "caption_candidate_v1_metadata": make_caption_meta(
                status="success", model_id="cand-id", response_model_id="cand-server-id"
            ),
        },
    ]
    table_path = tmp_path / "same.lance"
    lance.write_dataset(pa.Table.from_pylist(rows, schema=CLIP_TABLE_SCHEMA), str(table_path))
    cfg = ResolvedCaptionJudgeConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "caption-judge",
            "input": {
                "baseline": {"clips_lance_uri": str(table_path), "caption_field": "caption_baseline_v1"},
                "candidate": {"caption_field": "caption_candidate_v1"},
            },
            "judge": {"model": "example/judge-vlm"},
            "output": {"output_root": str(tmp_path / "out")},
        }
    )

    discovered = {row["clip_id"]: row for row in discover_all(cfg).to_pylist()}
    assert list(discovered) == sorted(discovered)
    assert set(discovered) == {"blank-1", "dup-1", "err-1", "nouri-1", "ok-1", "same-1"}

    assert discovered["dup-1"]["pre_judge_status"] == "not_comparable"
    assert discovered["dup-1"]["pre_judge_error_type"] == "DuplicateClipIdError"
    assert discovered["err-1"]["pre_judge_status"] == "terminal_error"
    assert discovered["err-1"]["pre_judge_error_type"] == "InputCaptionError"
    assert "ItemMediaError" in discovered["err-1"]["pre_judge_reason"]
    assert discovered["blank-1"]["pre_judge_status"] == "not_comparable"
    assert discovered["blank-1"]["pre_judge_error_type"] == "MissingCaptionError"
    assert discovered["same-1"]["pre_judge_status"] == "unchanged"
    assert discovered["nouri-1"]["pre_judge_status"] == "not_comparable"
    assert discovered["nouri-1"]["pre_judge_error_type"] == "MissingClipUriError"
    assert discovered["ok-1"]["pre_judge_status"] == "judge_candidate"
    assert discovered["ok-1"]["baseline_caption_status"] == "truncated"
    assert discovered["ok-1"]["candidate_caption_model_id"] == "cand-server-id"


def test_empty_clip_id_fails_before_selection(config: ResolvedCaptionJudgeConfig) -> None:
    """A malformed ID must not silently remove a clip from the comparison."""
    clips = lance.dataset(config.input.baseline.clips_lance_uri)
    clips.update({"clip_id": "''"}, where="clip_id = 'clip-01'")

    with pytest.raises(ValueError, match="empty clip_id"):
        reconcile_and_select_attempt(resolve_bindings(config), lambda: discover_items(config))
    assert not Path(config.output.staging_root_uri).exists()


def test_cross_table_discovery_matches_clip_id_and_uses_candidate_media(tmp_path: Path) -> None:
    """Cross-table discovery joins on clip_id, flags one-sided clips, and takes candidate clip_uri."""
    base_schema = pa.schema(
        [
            pa.field("clip_id", pa.string()),
            pa.field("cap_a", pa.large_string()),
        ]
    )
    cand_schema = pa.schema(
        [
            pa.field("clip_id", pa.string()),
            pa.field("clip_uri", pa.large_string()),
            pa.field("cap_b", pa.large_string()),
            pa.field("custom_meta", CAPTION_META_TYPE),
        ]
    )
    base_path = tmp_path / "base.lance"
    cand_path = tmp_path / "cand.lance"
    lance.write_dataset(
        pa.Table.from_pylist(
            [
                {"clip_id": "both-1", "cap_a": "baseline text"},
                {"clip_id": "base-only", "cap_a": "only baseline"},
            ],
            schema=base_schema,
        ),
        str(base_path),
    )
    lance.write_dataset(
        pa.Table.from_pylist(
            [
                {
                    "clip_id": "both-1",
                    "clip_uri": "/data/cand-both-1.mp4",
                    "cap_b": "candidate text",
                    "custom_meta": make_caption_meta(model_id="example/candidate-vlm"),
                },
                {
                    "clip_id": "cand-only",
                    "clip_uri": "/data/cand-only.mp4",
                    "cap_b": "only candidate",
                    "custom_meta": make_caption_meta(model_id="example/candidate-vlm"),
                },
            ],
            schema=cand_schema,
        ),
        str(cand_path),
    )

    cfg = ResolvedCaptionJudgeConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "caption-judge",
            "input": {
                "baseline": {"clips_lance_uri": str(base_path), "caption_field": "cap_a"},
                "candidate": {
                    "clips_lance_uri": str(cand_path),
                    "caption_field": "cap_b",
                    "metadata_field": "custom_meta",
                },
            },
            "judge": {"model": "example/judge-vlm"},
            "output": {"output_root": str(tmp_path / "out")},
        }
    )

    discovered = {row["clip_id"]: row for row in discover_all(cfg).to_pylist()}
    assert discovered["both-1"]["pre_judge_status"] == "judge_candidate"
    assert discovered["both-1"]["clip_uri"] == "/data/cand-both-1.mp4"
    assert discovered["both-1"]["clip_size_bytes"] is None
    assert discovered["both-1"]["candidate_caption_model_id"] == "example/candidate-vlm"
    assert discovered["base-only"]["pre_judge_status"] == "not_comparable"
    assert discovered["base-only"]["pre_judge_error_type"] == "MissingClipError"
    assert discovered["cand-only"]["pre_judge_status"] == "not_comparable"
    assert discovered["cand-only"]["pre_judge_error_type"] == "MissingClipError"


def test_discovery_rejects_missing_caption_or_metadata_columns(tmp_path: Path) -> None:
    """Missing declared caption_field or explicit metadata_field fails fast."""
    table_path = tmp_path / "bad.lance"
    lance.write_dataset(
        pa.table({"clip_id": ["c1"], "clip_uri": ["/data/c1.mp4"], "cap_a": ["hello"]}),
        str(table_path),
    )
    cfg_missing_cap = ResolvedCaptionJudgeConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "caption-judge",
            "input": {
                "baseline": {"clips_lance_uri": str(table_path), "caption_field": "cap_a"},
                "candidate": {"caption_field": "missing_cap"},
            },
            "judge": {"model": "example/judge-vlm"},
            "output": {"output_root": str(tmp_path / "out1")},
        }
    )
    with pytest.raises(ValueError, match="missing caption_field 'missing_cap'"):
        discover_items(cfg_missing_cap)

    cfg_missing_meta = ResolvedCaptionJudgeConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "caption-judge",
            "input": {
                "baseline": {
                    "clips_lance_uri": str(table_path),
                    "caption_field": "cap_a",
                    "metadata_field": "no_such_meta",
                },
                "candidate": {"clips_lance_uri": str(table_path), "caption_field": "cap_a2"},
            },
            "judge": {"model": "example/judge-vlm"},
            "output": {"output_root": str(tmp_path / "out2")},
        }
    )
    with pytest.raises(ValueError, match="missing metadata_field 'no_such_meta'"):
        discover_items(cfg_missing_meta)


@pytest.mark.parametrize("pending_side", ["baseline", "candidate"])
def test_cross_table_discovery_waits_for_pending_transcodes(tmp_path: Path, pending_side: str) -> None:
    """A span awaiting its clip ID must not permanently mark its partner as missing."""
    schema = pa.schema([*CLIP_SCHEMA, ("caption", pa.large_string())])
    span = {"source_id": "source", "source_uri": "/data/source.mp4", "stream_index": 0, "span_id": "span"}
    ready = span | {"clip_id": "clip", "clip_uri": "/data/clip.mp4", "clip_size_bytes": 10, "caption": "ready"}
    failed = span | {"span_id": "failed", "transcode_error_type": "no_frames", "transcode_error_message": "No frames"}
    sides = {}
    for side in ("baseline", "candidate"):
        uri = str(tmp_path / f"{side}.lance")
        row = span if side == pending_side else ready
        lance.write_dataset(pa.Table.from_pylist([row, failed], schema=schema), uri)
        sides[side] = {"clips_lance_uri": uri, "caption_field": "caption"}
    config = ResolvedCaptionJudgeConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "caption-judge",
            "input": sides,
            "judge": {"model": "example/judge-vlm"},
            "output": {"output_root": str(tmp_path / "out")},
        }
    )

    with pytest.raises(ValueError, match="finish video-transcode first"):
        reconcile_and_select_attempt(resolve_bindings(config), lambda: discover_items(config))
    assert not Path(config.output.staging_root_uri).exists()

    lance.dataset(sides[pending_side]["clips_lance_uri"]).update(
        {"clip_id": "'clip'", "clip_uri": "'/data/clip.mp4'", "clip_size_bytes": "10", "caption": "'new'"},
        where="span_id = 'span'",
    )
    attempt = reconcile_and_select_attempt(resolve_bindings(config), lambda: discover_items(config))
    assert attempt.selected == ("clip",)
    assert attempt.selection["pre_judge_status"].to_pylist() == ["judge_candidate"]


@pytest.mark.parametrize("pending_side", ["baseline", "candidate"])
def test_pending_video_caption_is_not_snapshotted(tmp_path: Path, pending_side: str) -> None:
    """Registering a caption field set does not make its rows ready for an irreversible judgment."""
    clips = tmp_path / "clips.lance"
    field = f"caption_{pending_side}_v1"
    fields = owned_fields(
        pa.schema([CLIP_TABLE_SCHEMA.field(field), CLIP_TABLE_SCHEMA.field(f"{field}_metadata")]),
        owner="video-caption",
        field_set=field,
    )
    other = "caption_candidate_v1" if pending_side == "baseline" else "caption_baseline_v1"
    dataset = lance.write_dataset(
        pa.table({"clip_id": [None, "clip"], "clip_uri": [None, "/data/clip.mp4"], other: [None, "ready"]}),
        str(clips),
    )
    dataset.add_columns(fields)
    config = make_config(tmp_path, clips_uri=clips)
    with pytest.raises(ValueError, match=rf"1 {pending_side} clip.*Finish video-caption"):
        reconcile_and_select_attempt(resolve_bindings(config), lambda: discover_items(config))
    assert lance.dataset(config.output.judgments_lance_uri).count_rows() == 0
    assert not Path(config.output.staging_root_uri).exists()


def test_only_selected_captions_are_loaded_once_across_runs(
    config: ResolvedCaptionJudgeConfig, results: pa.Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each new selection fetches both captions together. Reruns need only IDs and table-wide counts."""
    limited = ResolvedCaptionJudgeConfig.resolve_data(config.model_dump(), overrides=["execution.max_items=2"])
    original_take = lance.LanceDataset.take
    reads: list[list[int]] = []

    def record_take(dataset: lance.LanceDataset, positions: list[int], *, columns: list[str]) -> pa.Table:
        assert {config.input.baseline.caption_field, config.input.candidate.caption_field} <= set(columns)
        reads.append(positions)
        return original_take(dataset, positions, columns=columns)

    monkeypatch.setattr(lance.LanceDataset, "take", record_take)
    replace_ray(pipeline, monkeypatch, results=results)
    first = pipeline.run_config(limited)
    assert (first["selected_items"], first["remaining_items"]) == (2, 2)
    assert reads == [[0, 1]]
    second = pipeline.run_config(limited)
    assert second["appended_rows"] == 2
    assert second["status_counts"] == {"judged": 2, "unchanged": 1, "input_terminal_error": 1}
    done = pipeline.run_config(limited)
    assert done["appended_rows"] == 0
    assert first["winner_counts"] == second["winner_counts"] == done["winner_counts"] == {"baseline": 1, "candidate": 1}
    assert reads == [[0, 1], [2, 3]]
