# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pipeline kind for the ``robot-action-split`` recipe."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.robot_action_split.config import ResolvedRobotActionSplitConfig


def _run(config: ResolvedRobotActionSplitConfig) -> PipelineRunOutput:
    from cosmos_curator.next.append.execution import summary_message  # noqa: PLC0415
    from cosmos_curator.next.recipes.robot_action_split.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    message = f"{summary_message('robot-action-split', summary)}; {summary['failed_clips']} clip(s) failed"
    return PipelineRunOutput(json_payload=summary, message=message)


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedRobotActionSplitConfig,
    template=ConfigTemplate(
        description="Extract subtask clips from a LeRobot/Mecka dataset with chunk-level Ray checkpoints.",
        example={
            "input": {
                "uris": ["s3://example-bucket/robot_data/lerobot_v30/libero_10/"],
                "source_dataset": "libero_10",
            },
            "output": {"media_root": "s3://example-bucket/robot_clips/"},
        },
    ),
    run=_run,
)
