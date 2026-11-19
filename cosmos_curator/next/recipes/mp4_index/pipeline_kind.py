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

"""Pipeline kind for MP4 metadata and frame-index extraction."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.mp4_index.config import ResolvedMp4IndexConfig


def _run(config: ResolvedMp4IndexConfig) -> PipelineRunOutput:
    from cosmos_curator.next.recipes.mp4_index.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(
        json_payload=summary,
        message=f"mp4-index: {summary['videos_extracted']} video(s) indexed, {summary['videos_failed']} error(s)",
    )


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedMp4IndexConfig,
    template=ConfigTemplate(
        description=(
            "Discover source video files, write one index artifact (metadata, frame index, moov/moof) per "
            "fragmented or non-fragmented MP4, reusing a current artifact, and publish per-video summaries "
            "and artifact locations to Lance."
        ),
        example={
            "input": {
                "uris": ["s3://example-bucket/raw/session-01/unit-00/front.mp4"],
                "container_kind": "nonfragmented",
            },
            "output": {"path": "s3://example-bucket/mp4-index"},
        },
        required=("input.uris|input.path_prefix+input.globs",),
    ),
    run=_run,
)
