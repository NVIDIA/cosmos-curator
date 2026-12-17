# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register the Curator Next video task annotation pipeline kind."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.video_task_annotate.config import ResolvedVideoTaskAnnotateConfig


def _run(config: ResolvedVideoTaskAnnotateConfig) -> PipelineRunOutput:
    # Config operations run in the client CLI without Ray, Lance, or model runtimes.
    from cosmos_curator.next.enrichment.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.video_task_annotate.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(json_payload=summary, message=summary_message(config.kind, summary))


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedVideoTaskAnnotateConfig,
    template=ConfigTemplate(
        description="Annotate transcoded clips with whole-clip task text and defect answers.",
        example={"input": {"media_root": "s3://example-bucket/curated/video-transcode"}},
    ),
    run=_run,
)
