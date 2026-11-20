# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed defaults, identities, and the derived pipeline kind."""

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cosmos_curator.next.recipes.video_transcode import pipeline
from cosmos_curator.next.recipes.video_transcode.config import ResolvedVideoTranscodeConfig
from cosmos_curator.next.recipes.video_transcode.contracts import make_clip_id
from cosmos_curator.next.recipes.video_transcode.pipeline_kind import PIPELINE_KIND


def test_defaults_and_cli_template() -> None:
    """Changing the template's media root updates derived paths and preserves execution defaults."""
    from cosmos_curator.pipelines.builtin_pipeline_kinds import BUILTIN_PIPELINE_KINDS  # noqa: PLC0415

    kind = BUILTIN_PIPELINE_KINDS.get("video-transcode")
    assert kind is PIPELINE_KIND
    template = kind.template_yaml()
    template_config = PIPELINE_KIND.template_config()
    assert yaml.safe_load(template) == template_config
    assert "spans_lance_uri" not in template_config["input"]
    assert "output" not in template_config
    config = ResolvedVideoTranscodeConfig.resolve_data(
        template_config, overrides=["input.media_root=s3://test-bucket/actual-videos"]
    )
    assert config.execution.media_concurrency == "auto"
    assert config.execution.rows_per_checkpoint == 1_000
    assert config.execution.transcode_memory_gib == 4.0
    assert config.execution.publication_memory_gib == 8.0
    assert config.input.spans_lance_uri == f"{config.input.media_root}/lance"
    assert config.output.staging_root_uri == f"{config.input.media_root}/staging/video-transcode"
    assert "spans_per_fragment" not in type(config.execution).model_fields
    assert json.loads(kind.schema_json())["properties"]["kind"]["const"] == "video-transcode"


def test_render_and_prepared_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Render shows the derived locations; a prepared run receives the resolved config and reports its summary."""
    path = tmp_path / "transcode.yaml"
    path.write_text(PIPELINE_KIND.template_yaml(), encoding="utf-8")
    assert PIPELINE_KIND.validate(path, ()) == {"ok": True}
    rendered = json.loads(PIPELINE_KIND.render(path, ("input.media_root=s3://test-bucket/other",)))
    assert list(rendered) == list(ResolvedVideoTranscodeConfig.model_fields)
    assert rendered["input"]["spans_lance_uri"] == "s3://test-bucket/other/lance"
    assert rendered["output"]["staging_root_uri"] == "s3://test-bucket/other/staging/video-transcode"
    seen: list[ResolvedVideoTranscodeConfig] = []

    def run_config(config: ResolvedVideoTranscodeConfig) -> dict[str, object]:
        seen.append(config)
        return {"input_rows": 4, "selected_rows": 3, "errors": 0, "remaining_fragments": 1}

    monkeypatch.setattr(pipeline, "run_config", run_config)
    output = PIPELINE_KIND.prepare_run(path, set_overrides=["execution.ffmpeg_batch_size=3"])()
    assert seen[0].execution.ffmpeg_batch_size == 3
    assert output.json_payload == {"input_rows": 4, "selected_rows": 3, "errors": 0, "remaining_fragments": 1}
    assert output.message == (
        "video-transcode: published results for 3 of 4 input row(s) with 0 terminal error(s); 1 fragment(s) pending"
    )


def test_encoding_identity_and_execution_overrides() -> None:
    """A new encoding creates a different rendition; tuning does not."""
    data = PIPELINE_KIND.template_config()
    first = ResolvedVideoTranscodeConfig.resolve_data(data)
    tuned = ResolvedVideoTranscodeConfig.resolve_data(
        data,
        overrides=[
            "execution.media_concurrency=3",
            "execution.rows_per_checkpoint=17",
            "execution.ffmpeg_batch_size=3",
            "execution.transcode_memory_gib=1.5",
            "execution.publication_memory_gib=2.0",
        ],
    )
    assert tuned.execution.media_concurrency == 3
    assert tuned.execution.transcode_memory_gib == 1.5
    assert tuned.execution.publication_memory_gib == 2.0
    assert first.transcode.contract_id == tuned.transcode.contract_id
    second = ResolvedVideoTranscodeConfig.resolve_data(data, overrides=["transcode.video_bitrate=8M"])
    assert make_clip_id("span", first.transcode.contract_id) != make_clip_id("span", second.transcode.contract_id)


@pytest.mark.parametrize(
    "override",
    [
        "execution.media_concurrency=0",
        "execution.rows_per_checkpoint=0",
        "execution.transcode_memory_gib=0",
        "execution.transcode_memory_gib=-1",
        "execution.transcode_memory_gib=.inf",
        "execution.transcode_memory_gib=.nan",
        "execution.publication_memory_gib=0",
        "execution.publication_memory_gib=-1",
        "execution.publication_memory_gib=.inf",
        "execution.publication_memory_gib=.nan",
        "execution.unknown=1",
        "output.staging_root_uri=s3://example-bucket/curated/videos/lance/staging",
    ],
)
def test_invalid_config(override: str) -> None:
    """Reject invalid tuning and staging that could overlap canonical data."""
    with pytest.raises((ValidationError, ValueError)):
        ResolvedVideoTranscodeConfig.resolve_data(PIPELINE_KIND.template_config(), overrides=[override])
