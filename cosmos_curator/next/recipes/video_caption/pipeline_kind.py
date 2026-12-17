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


_ENDPOINT_TEMPLATE_COMMENTS = """\
To run against a remote OpenAI-compatible endpoint (0 GPUs) instead of local vLLM:
1. Configure endpoints.default (base_url and optional api_key) in
   ~/.config/cosmos_curator/config.yaml.
2. Switch backend and model.name (writes caption_endpoint_<slug>_v1):

backend: endpoint
model:
  name: example/nim-vlm
  # Defaults: sampling.max_tokens=8192, sampling.reasoning_effort=none
execution:
  endpoint_profile: default"""


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedVideoCaptionConfig,
    template=ConfigTemplate(
        description="Caption complete video-transcode clips and atomically enrich their canonical Lance rows.",
        example={
            "input": {"media_root": "s3://example-bucket/curated/video-transcode"},
            "model": {"name": "qwen3_8_27b_fp8"},
        },
        comments=_ENDPOINT_TEMPLATE_COMMENTS,
    ),
    run=_run,
)
