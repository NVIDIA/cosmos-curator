# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline kind for Curator Next ``video-decide``."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.video_decide.config import ResolvedVideoDecideConfig


def _run(config: ResolvedVideoDecideConfig) -> PipelineRunOutput:
    from cosmos_curator.next.enrichment.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.video_decide.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(json_payload=summary, message=summary_message("video-decide", summary))


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedVideoDecideConfig,
    template=ConfigTemplate(
        description="Answer typed questions about captioned clips and atomically enrich their canonical Lance rows.",
        example={
            "input": {"media_root": "s3://example-bucket/curated/video-transcode"},
            "decisions": {
                "name": "scene_v1",
                "questions": {
                    "night": {"type": "noul", "instructions": "Is the scene at night or in darkness?"},
                    "weather": {
                        "type": "choice",
                        "instructions": "What is the weather in the scene?",
                        "criteria": {
                            "clear": "Clear or sunny",
                            "rain": "Rain, or wet from rain",
                            "snow": "Falling or lying snow",
                            "fog": "Fog or haze",
                            "cannot_tell": "Indoors, or the caption does not say",
                        },
                    },
                    "motion": {
                        "type": "score",
                        "instructions": "How much motion is in the scene?",
                        "criteria": ["none", "low", "moderate", "high"],
                    },
                },
            },
        },
    ),
    run=_run,
)
