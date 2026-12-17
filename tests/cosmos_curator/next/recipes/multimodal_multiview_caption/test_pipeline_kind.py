# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone public config discovery, defaults and CLI round trips."""

import json
from pathlib import Path

from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig
from cosmos_curator.next.recipes.multimodal_multiview_caption.pipeline_kind import PIPELINE_KIND


def test_template_schema_and_resolved_defaults_agree(tmp_path: Path) -> None:
    """The first-run template validates with the exact advertised small defaults."""
    path = tmp_path / "template.yaml"
    path.write_text(PIPELINE_KIND.template_yaml())
    config = ResolvedMultiviewCaptionConfig.resolve(path)
    schema = json.loads(PIPELINE_KIND.schema_json())
    execution = schema["$defs"]["MultiviewCaptionExecutionConfig"]
    for name in ("media_batch_size", "inference_batch_size", "max_concurrent_batches"):
        assert execution["properties"][name]["default"] == getattr(config.execution, name) == 1
    assert "tag_camera_key" not in schema["$defs"]["MultiviewCaptionOutputConfig"]["properties"]
    context = schema["$defs"]["MultiViewContextConfig"]
    assert "cameras" in context["required"]
    assert "variant" not in context["required"]
    assert context["properties"]["variant"]["default"] == "video_only"
    assert execution["properties"]["media_concurrency"]["default"] == config.execution.media_concurrency == 1
    assert "camera_key" not in context["properties"]
    assert all("|" not in item["path"] for item in PIPELINE_KIND.template_payload()["required_fields"])


def test_public_cli_validate_render_reload(tmp_path: Path) -> None:
    """CLI dispatch exposes the new recipe without single-camera switches."""
    from typer.testing import CliRunner  # noqa: PLC0415

    from cosmos_curator.client.cli import cosmos_curator  # noqa: PLC0415

    path = Path(__file__).resolve().parents[5] / "examples/multimodal-multicamera-multiview-caption.yaml"
    runner = CliRunner()
    template = runner.invoke(cosmos_curator, ["pipeline", "template", "multimodal-multiview-caption"])
    assert template.exit_code == 0, template.output
    validation = runner.invoke(cosmos_curator, ["pipeline", "validate", str(path), "--json"])
    assert validation.exit_code == 0, validation.output
    assert json.loads(validation.stdout)["ok"] is True
    rendered = runner.invoke(cosmos_curator, ["pipeline", "render", str(path)])
    assert rendered.exit_code == 0, rendered.output
    saved = tmp_path / "rendered.json"
    saved.write_text(rendered.stdout)
    assert ResolvedMultiviewCaptionConfig.resolve(saved) == ResolvedMultiviewCaptionConfig.resolve(path)
