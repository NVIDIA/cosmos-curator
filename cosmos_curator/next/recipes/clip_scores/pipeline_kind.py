# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declare the CLI schema and the deferred runtime entry point."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.clip_scores.config import ResolvedClipScoresConfig


def _run(config: ResolvedClipScoresConfig) -> PipelineRunOutput:
    from cosmos_curator.next.enrichment.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.clip_scores.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(json_payload=summary, message=summary_message(config.kind, summary))


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedClipScoresConfig,
    template=ConfigTemplate(
        description="Score encoded clips and fill score groups on an existing video-transcode clip table.",
        example={
            "input": {"media_root": "/data/video-transcode"},
            "scorers": [{"kind": "aesthetic", "name": "aesthetic"}, {"kind": "motion", "name": "motion"}],
        },
    ),
    run=_run,
)
