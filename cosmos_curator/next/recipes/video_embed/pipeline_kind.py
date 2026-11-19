# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline kind for visual Cosmos-Embed1 enrichment."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.video_embed.config import ResolvedVideoEmbedConfig


def _run(config: ResolvedVideoEmbedConfig) -> PipelineRunOutput:
    from cosmos_curator.next.enrichment.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.video_embed.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(json_payload=summary, message=summary_message("video-embed", summary))


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedVideoEmbedConfig,
    template=ConfigTemplate(
        description="Embed transcoded clips with Cosmos-Embed1 and atomically enrich their Lance rows.",
        example={"input": {"media_root": "s3://example-bucket/curated/videos"}},
    ),
    run=_run,
)
