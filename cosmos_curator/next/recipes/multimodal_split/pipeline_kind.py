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

"""Pipeline kind for planning AV sessions and creating complete multimodal episodes."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig


def _run(config: ResolvedMultimodalSplitConfig) -> PipelineRunOutput:
    from cosmos_curator.next.recipes.multimodal_split.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(
        json_payload=summary,
        message=(
            f"multimodal-split: published {summary['episodes_newly_published']} new episode(s), "
            f"recorded terminal data errors for {summary['episodes_dropped']} episode(s), and wrote "
            f"{summary['camera_clips_written']} camera clip(s) and "
            f"{summary['sensor_clips_written']} sensor clip(s) from {summary['sessions']} session(s) to "
            f"{summary['episodes_lance_uri']} at Lance v{summary['episodes_lance_version']}, with "
            f"{summary['failures']} failure(s)."
        ),
    )


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedMultimodalSplitConfig,
    template=ConfigTemplate(
        description="Plan AV sessions and independently create complete multimodal episodes.",
        example={
            "input": {
                "input_path_prefix": "s3://example-bucket/recordings",
                "mp4_index_uri": "s3://example-bucket/mp4-index/manifest.lance",
            },
            "sensors": {
                "front": {
                    "sensor_type": "camera",
                    "uri_pattern": "*/camera_front.mp4",
                    "time_axis": {"field": "eof_ns", "clock": "sensor_clock"},
                }
            },
            "output": {"path": "s3://example-bucket/media"},
        },
    ),
    run=_run,
)
