# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline kind for video SemDeDup."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.video_dedup.config import ResolvedVideoDedupConfig


def _run(config: ResolvedVideoDedupConfig) -> PipelineRunOutput:
    from cosmos_curator.next.recipes.video_dedup.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(
        json_payload=summary,
        message=(
            f"video-dedup: marked {summary['duplicate_rows']} of {summary['claimed_rows']} embedded clip(s) "
            f"duplicate at eps={summary['eps']} in {summary['field']}; "
            f"{summary['pending_embedding_rows']} clip(s) await video-embed"
        ),
    )


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedVideoDedupConfig,
    template=ConfigTemplate(
        description="Mark near-duplicate clips with SemDeDup over video-embed vectors, clustered by e-means.",
        example={"input": {"media_root": "s3://example-bucket/curated/videos"}},
    ),
    run=_run,
)
