# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline kind for checkpointed MCAP measurement indexing."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.mcap_index.config import ResolvedMcapIndexConfig


def _run(config: ResolvedMcapIndexConfig) -> PipelineRunOutput:
    from cosmos_curator.next.append.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.mcap_index.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(json_payload=summary, message=summary_message("mcap-index", summary))


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedMcapIndexConfig,
    template=ConfigTemplate(
        description="Checkpointed MCAP measurement indexing.",
        example={
            "input": {"path_prefix": "s3://example-bucket/recordings", "globs": ["*.mcap"]},
            "index": {
                "channels": [
                    {
                        "schema_name": f"cosmos_curator.sensors.{name}.v1.{sample}",
                        "decoder": name,
                        "time_axes": {"sensor_timestamp_ns": "sensor_clock", "log_time_ns": "recorder_clock"},
                    }
                    for name, sample in (
                        ("gps", "GpsSample"),
                        ("imu", "ImuSample"),
                        ("egotrajectory", "EgotrajectorySample"),
                    )
                ]
            },
            "output": {"path": "s3://example-bucket/index/mcaps"},
        },
        required=("input.path_prefix+input.globs|input.uris",),
    ),
    run=_run,
)
