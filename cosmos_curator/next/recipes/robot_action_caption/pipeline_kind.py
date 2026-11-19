# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline kind for Curator Next ``robot-action-caption``."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.robot_action_caption.config import ResolvedRobotActionCaptionConfig


def _run(config: ResolvedRobotActionCaptionConfig) -> PipelineRunOutput:
    from cosmos_curator.next.recipes.robot_action_caption.pipeline import run_config  # noqa: PLC0415

    result = run_config(config)
    # Both halves come off the result: the human line and the JSON payload
    # are two renderings of one outcome, so neither is composed here.
    return PipelineRunOutput(json_payload=result.as_summary(), message=result.as_message())


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedRobotActionCaptionConfig,
    template=ConfigTemplate(
        description="Caption egocentric robot-action clips and atomically enrich their canonical Lance rows.",
        example={"input": {"clips_lance_uri": "s3://example-bucket/robot_clips/lance/clips.lance"}},
    ),
    run=_run,
)
