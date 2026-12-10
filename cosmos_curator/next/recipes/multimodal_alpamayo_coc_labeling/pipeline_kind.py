# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lazy config-backed CoC recipe registration."""

import importlib

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig


def _run(config: ResolvedConfig) -> PipelineRunOutput:
    try:
        importlib.import_module("coc_labeling")
    except ImportError as exc:
        msg = (
            "multimodal-alpamayo-coc requires the pinned alpamayo-coc feature; use the dev or default Pixi environment"
        )
        raise ValueError(msg) from exc
    from cosmos_curator.next.enrichment.execution import summary_message  # noqa: PLC0415

    from .pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(json_payload=summary, message=summary_message(config.kind, summary))


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedConfig,
    template=ConfigTemplate(
        description="Label driving events in indexed multimodal episodes with Alpamayo CoC.",
        example={
            "input": {"episodes_lance_uri": "s3://example-bucket/multimodal-split/episodes.lance"},
            "context": {
                "camera_key": "front_wide",
                "camera_max_delta_s": 0.017,
                "ego": {
                    "sensor_key": "ego",
                    "topic": "/ego/pose",
                    "frame": "world_enu",
                    "pose_convention": "rfu_body_local_enu_v1",
                    "max_delta_s": 0.02,
                },
            },
            "model": {"variant": "qwen3_8_27b_fp8"},
            "execution": {"inference_concurrency": 1, "max_events_per_episode": 16, "max_fragments": 1},
        },
    ),
    run=_run,
)
