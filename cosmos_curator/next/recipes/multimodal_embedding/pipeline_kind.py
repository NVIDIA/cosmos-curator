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

"""Pipeline kind for ``multimodal-embedding``."""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.multimodal_embedding.config import ResolvedMultimodalEmbeddingConfig


def _run(config: ResolvedMultimodalEmbeddingConfig) -> PipelineRunOutput:
    from cosmos_curator.next.recipes.multimodal_embedding.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    return PipelineRunOutput(
        json_payload=summary,
        message=(
            f"multimodal-embedding: {summary['published_fragments']} fragment(s) published, "
            f"{summary['skipped_complete_fragments']} complete fragment(s) skipped"
        ),
    )


PIPELINE_KIND = ConfigPipelineKind(
    model=ResolvedMultimodalEmbeddingConfig,
    template=ConfigTemplate(
        description="Embed all camera MP4s per canonical episode, with optional camera selection.",
        example={"input": {"episodes_lance_uri": "s3://example-bucket/curated/multimodal-split/episodes.lance"}},
    ),
    run=_run,
)
