# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline kind for ``multimodal-caption``."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.multimodal_caption.config import ResolvedMultimodalCaptionConfig


def _run(config: ResolvedMultimodalCaptionConfig) -> PipelineRunOutput:
    from cosmos_curator.next.enrichment.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.multimodal_caption.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(
        json_payload=summary,
        message=summary_message("multimodal-caption", summary),
    )


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedMultimodalCaptionConfig,
    template=ConfigTemplate(
        description=(
            "Caption one explicitly selected complete camera MP4 per canonical episode, optionally augmented with "
            "Ego-trajectory context."
        ),
        example={
            "input": {"episodes_lance_uri": "s3://example-bucket/curated/multimodal-split/episodes.lance"},
            "context": {"variant": "video_only", "camera_key": "front_wide", "camera_max_delta_s": 0.05},
            "inference": {"prompt": {"mode": "default"}},
            "execution": {"max_fragments": 1},
        },
    ),
    run=_run,
)
