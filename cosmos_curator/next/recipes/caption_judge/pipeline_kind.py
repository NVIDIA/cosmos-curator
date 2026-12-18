# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pipeline kind for Curator Next ``caption-judge``."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.caption_judge.config import ResolvedCaptionJudgeConfig


def _run(config: ResolvedCaptionJudgeConfig) -> PipelineRunOutput:
    from cosmos_curator.next.append.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.caption_judge.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    base_message = summary_message("caption-judge", summary)
    winners = summary.get("winner_counts")
    if isinstance(winners, dict) and winners:
        verdict_summary = ", ".join(f"{name}={count}" for name, count in sorted(winners.items()))
        return PipelineRunOutput(
            json_payload=summary, message=f"{base_message} (judgment table totals, {verdict_summary})"
        )
    return PipelineRunOutput(json_payload=summary, message=base_message)


_TEMPLATE_COMMENTS = """\
Configure endpoints.default (base_url and optional api_key) in
~/.config/cosmos_curator/config.yaml (or COSMOS_CURATOR_CONFIG_FILE),
and set judge.model to a multimodal model served by that endpoint.
Omit input.candidate.clips_lance_uri to compare two caption columns on the
same table, or set it explicitly to join baseline and candidate by clip_id.
Defaults: judge.sampling.reasoning_effort=medium,
judge.sampling.max_tokens=8192,
judge.presentation_order=deterministic_swap."""


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedCaptionJudgeConfig,
    template=ConfigTemplate(
        description=(
            "Compare baseline and candidate clip captions with a multimodal judge and "
            "publish canonical verdicts to Lance."
        ),
        example={
            "input": {
                "baseline": {
                    "clips_lance_uri": "s3://example-bucket/curated/video-transcode/lance",
                    "caption_field": "caption_qwen3_8_27b_fp8_v1",
                },
                "candidate": {
                    "caption_field": "caption_endpoint_candidate_v1",
                },
            },
            "judge": {
                "model": "example/judge-vlm",
            },
            "output": {
                "output_root": "s3://example-bucket/curated/caption-judge",
            },
        },
        comments=_TEMPLATE_COMMENTS,
    ),
    run=_run,
)
