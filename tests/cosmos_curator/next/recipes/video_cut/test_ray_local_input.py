# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local MP4 discovery, real worker probes, and canonical Lance publication."""

from pathlib import Path

import lance
import pytest

from cosmos_curator.next.recipes.video_cut import pipeline
from cosmos_curator.next.recipes.video_cut.config import ResolvedVideoCutConfig
from cosmos_curator.next.recipes.video_cut.contracts import make_source_id


@pytest.mark.integration
def test_local_inputs_publish_spans_and_skip_published_sources(
    ray_local: None, video_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both input forms publish the same sources, including terminal invalid-media outcomes."""
    del ray_local
    root = tmp_path / "videos"
    (root / "nested").mkdir(parents=True)
    valid = root / "nested" / "source.MP4"
    valid.write_bytes(video_path.read_bytes())
    invalid = root / "invalid.mp4"
    invalid.write_bytes(b"not an MP4")
    settings = {
        "schema_version": 1,
        "kind": "video-cut",
        "input": {"root_uri": root.as_uri()},
        "split": {"duration_s": 0.1, "stride_s": 0.1, "min_duration_s": 0.01},
        "output": {"media_root": str(tmp_path / "output")},
        "execution": {"rows_per_checkpoint": 1, "rows_per_fragment": 2},
    }
    config = ResolvedVideoCutConfig.resolve_data(settings)
    summary = pipeline.run_config(config)
    assert (summary["selected_items"], summary["errors"], summary["remaining_items"]) == (2, 1, 0)
    rows = lance.dataset(config.output.spans_lance_uri).to_table().to_pylist()
    spans = [row for row in rows if row["span_id"] is not None]
    assert spans
    assert all(row["source_uri"] == str(valid) and row["source_id"] == make_source_id(str(valid)) for row in spans)
    assert all(row["error_stage"] is None and row["end_ns"] > row["start_ns"] for row in spans)
    errors = [row for row in rows if row["error_stage"] is not None]
    assert len(errors) == 1
    assert (errors[0]["source_uri"], errors[0]["error_stage"], errors[0]["span_id"]) == (
        str(invalid),
        "source-probe",
        None,
    )
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", lambda **_: pytest.fail("published sources reached Ray"))
    settings["input"] = {"uris": [valid.as_uri(), str(valid), invalid.as_uri()]}
    repeated = pipeline.run_config(ResolvedVideoCutConfig.resolve_data(settings))
    assert (repeated["selected_items"], repeated["appended_rows"], repeated["remaining_items"]) == (0, 0, 0)
    assert lance.dataset(config.output.spans_lance_uri).count_rows() == len(rows)
    assert valid.read_bytes() == video_path.read_bytes()
