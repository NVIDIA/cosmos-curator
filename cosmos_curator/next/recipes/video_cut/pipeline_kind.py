# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline kind for checkpointed source video cutting."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.video_cut.config import ResolvedVideoCutConfig


def _run(config: ResolvedVideoCutConfig) -> PipelineRunOutput:
    from cosmos_curator.next.append.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.video_cut.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(json_payload=summary, message=summary_message("video-cut", summary))


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedVideoCutConfig,
    template=ConfigTemplate(
        description="Plan fixed-stride or TransNetV2 spans with source-level Ray checkpoints.",
        example={
            "input": {"uris": ["s3://example-bucket/raw/example.mp4"]},
            "output": {"media_root": "s3://example-bucket/curated/video-cut"},
        },
        required=("input.uris|input.root_uri",),
    ),
    run=_run,
)
