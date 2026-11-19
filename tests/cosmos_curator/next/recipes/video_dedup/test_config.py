# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict config resolution and the derived pipeline kind."""

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cosmos_curator.next.recipes.video_dedup.config import ResolvedVideoDedupConfig
from cosmos_curator.next.recipes.video_dedup.pipeline_kind import PIPELINE_KIND


def test_template_resolves_with_derived_locations() -> None:
    """The template is runnable; the table defaults to <media_root>/lance."""
    template = PIPELINE_KIND.template_config()
    assert "clips_lance_uri" not in template["input"]
    config = ResolvedVideoDedupConfig.resolve_data(template)
    assert config.input.clips_lance_uri == "s3://example-bucket/curated/videos/lance"
    assert config.embedding.variant == "336p"
    assert config.dedup.eps == 0.01
    assert config.execution.device == "cuda"
    template_yaml = PIPELINE_KIND.template_yaml()
    assert yaml.safe_load(template_yaml) == template


def test_explicit_table_location_is_kept(tmp_path: Path) -> None:
    """An explicit table location overrides the derived one."""
    config = ResolvedVideoDedupConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-dedup",
            "input": {"media_root": str(tmp_path), "clips_lance_uri": str(tmp_path / "elsewhere.lance")},
        }
    )
    assert config.input.clips_lance_uri == str(tmp_path / "elsewhere.lance")


@pytest.mark.parametrize(
    ("override", "path", "expected"),
    [
        ("dedup.eps=0.05", ("dedup", "eps"), 0.05),
        ("embedding.variant=448p", ("embedding", "variant"), "448p"),
        ("clustering.mean_cluster_rows=500", ("clustering", "mean_cluster_rows"), 500),
        ("execution.device=cpu", ("execution", "device"), "cpu"),
    ],
)
def test_typed_overrides(override: str, path: tuple[str, str], expected: object) -> None:
    """``--set`` values are parsed as YAML and validated like file values."""
    config = ResolvedVideoDedupConfig.resolve_data(PIPELINE_KIND.template_config(), overrides=[override])
    assert getattr(getattr(config, path[0]), path[1]) == expected


@pytest.mark.parametrize(
    "override",
    [
        "dedup.eps=0",
        "dedup.eps=0.00001",
        "dedup.eps=1.0",
        "dedup.eps=.nan",
        "dedup.eps='0.01'",
        "embedding.variant=internvideo2",
        "clustering.mean_cluster_rows=0",
        "clustering.fit_sample_rows=0",
        "clustering.epochs=0",
        "clustering.epochs=2.5",
        "clustering.seed=-1",
        "clustering.k=100",
        "execution.device=tpu",
        "execution.publication_memory_gib=0",
        "execution.max_fragments=4",
        "execution.rows_per_checkpoint=10",
        "output.staging_root_uri=s3://example-bucket/staging",
        "schema_version=2",
        "kind=video-embed",
        "unknown=true",
        "input.media_root=https://example.com/clips",
    ],
)
def test_invalid_config(override: str) -> None:
    """Reject unknown knobs, coercion, recovery settings this recipe lacks, and out-of-range values."""
    with pytest.raises((ValueError, ValidationError)):
        ResolvedVideoDedupConfig.resolve_data(PIPELINE_KIND.template_config(), overrides=[override])


def test_cli_kind_shares_the_resolver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Validate, render, schema, and run all use the same resolved configuration."""
    from cosmos_curator.next.recipes.video_dedup import pipeline  # noqa: PLC0415
    from cosmos_curator.pipelines.builtin_pipeline_kinds import BUILTIN_PIPELINE_KINDS  # noqa: PLC0415

    path = tmp_path / "dedup.yaml"
    path.write_text(PIPELINE_KIND.template_yaml(), encoding="utf-8")
    kind = BUILTIN_PIPELINE_KINDS.get("video-dedup")
    assert kind is PIPELINE_KIND
    assert kind.validate(path, ()) == {"ok": True}
    rendered = json.loads(kind.render(path, ("dedup.eps=0.02",)))
    assert rendered["dedup"]["eps"] == 0.02
    assert ResolvedVideoDedupConfig.resolve_data(rendered) == ResolvedVideoDedupConfig.resolve(
        path, overrides=["dedup.eps=0.02"]
    )
    assert json.loads(kind.schema_json())["properties"]["kind"]["const"] == "video-dedup"
    summary = {
        "duplicate_rows": 7,
        "claimed_rows": 90,
        "eps": 0.03,
        "field": "dedup_cosmos_embed1_336p_v1",
        "pending_embedding_rows": 2,
    }
    monkeypatch.setattr(pipeline, "run_config", lambda config: summary | {"eps": config.dedup.eps})
    output = kind.prepare_run(path, set_overrides=["dedup.eps=0.03"])()
    assert output.json_payload == summary
    assert output.message == (
        "video-dedup: marked 7 of 90 embedded clip(s) duplicate at eps=0.03 in dedup_cosmos_embed1_336p_v1; "
        "2 clip(s) await video-embed"
    )
