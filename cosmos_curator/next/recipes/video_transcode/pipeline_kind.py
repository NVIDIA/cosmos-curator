# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline kind for checkpointed span transcoding."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.video_transcode.config import ResolvedVideoTranscodeConfig


def _run(config: ResolvedVideoTranscodeConfig) -> PipelineRunOutput:
    from cosmos_curator.next.enrichment.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.video_transcode.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(json_payload=summary, message=summary_message("video-transcode", summary))


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedVideoTranscodeConfig,
    template=ConfigTemplate(
        description="Encode video-cut spans with Ray checkpoints and atomically enrich their Lance rows.",
        example={"input": {"media_root": "s3://example-bucket/curated/videos"}},
    ),
    run=_run,
)
