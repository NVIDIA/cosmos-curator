# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public standalone multi-view recipe registration."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig


def _run(config: ResolvedMultiviewCaptionConfig) -> PipelineRunOutput:
    from cosmos_curator.next.enrichment.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.multimodal_multiview_caption.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(json_payload=summary, message=summary_message("multimodal-multiview-caption", summary))


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedMultiviewCaptionConfig,
    template=ConfigTemplate(
        description="Generate one joint caption from ordered synchronized episode camera videos.",
        example={
            "input": {"episodes_lance_uri": "s3://example-bucket/curated/episodes.lance"},
            "context": {
                "cameras": [
                    {"camera_key": "front", "label": "Front view"},
                    {"camera_key": "left", "label": "Left view"},
                ],
            },
            "inference": {"prompt": {"mode": "default"}},
            "execution": {"max_fragments": 1},
        },
    ),
    run=_run,
)
