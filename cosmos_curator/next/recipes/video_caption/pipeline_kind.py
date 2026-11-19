# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline kind for Curator Next ``video-caption``."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.video_caption.config import ResolvedVideoCaptionConfig


def _run(config: ResolvedVideoCaptionConfig) -> PipelineRunOutput:
    from cosmos_curator.next.enrichment.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.video_caption.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(json_payload=summary, message=summary_message("video-caption", summary))


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedVideoCaptionConfig,
    template=ConfigTemplate(
        description="Caption complete video-transcode clips and atomically enrich their canonical Lance rows.",
        example={
            "input": {"media_root": "s3://example-bucket/curated/video-transcode"},
            "model": {"variant": "qwen3_8_27b_fp8"},
        },
    ),
    run=_run,
)
