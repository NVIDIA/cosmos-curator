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

"""Explicit composition root for built-in config-backed pipeline kinds.

Each entry maps a config ``kind`` to the ``module:attribute`` path of its
``PipelineKind``. The registry imports a kind's module only when that kind is
selected, so importing this module loads no recipe, config model, or runtime.

Both the deployment CLI and the runtime entrypoint use this registry. Keep it
outside ``cosmos_curator.client``, which is excluded from runtime images.
"""

from cosmos_curator.next.core.pipeline_kind import PipelineKindRegistry

BUILTIN_PIPELINE_KINDS = PipelineKindRegistry(
    {
        "caption-judge": "cosmos_curator.next.recipes.caption_judge.pipeline_kind:PIPELINE_KIND",
        "clip-scores": "cosmos_curator.next.recipes.clip_scores.pipeline_kind:PIPELINE_KIND",
        "curate": "cosmos_curator.next.recipes.curation.pipeline_kind:PIPELINE_KIND",
        "data-integrity": "cosmos_curator.next.recipes.data_integrity.pipeline_kind:PIPELINE_KIND",
        "embeddings": "cosmos_curator.next.recipes.embeddings.pipeline_kind:PIPELINE_KIND",
        "mcap-index": "cosmos_curator.next.recipes.mcap_index.pipeline_kind:PIPELINE_KIND",
        "mp4-index": "cosmos_curator.next.recipes.mp4_index.pipeline_kind:PIPELINE_KIND",
        "multimodal-alpamayo-coc": (
            "cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.pipeline_kind:PIPELINE_KIND"
        ),
        "multimodal-multiview-caption": (
            "cosmos_curator.next.recipes.multimodal_multiview_caption.pipeline_kind:PIPELINE_KIND"
        ),
        "multimodal-caption": "cosmos_curator.next.recipes.multimodal_caption.pipeline_kind:PIPELINE_KIND",
        "multimodal-embedding": "cosmos_curator.next.recipes.multimodal_embedding.pipeline_kind:PIPELINE_KIND",
        "multimodal-split": "cosmos_curator.next.recipes.multimodal_split.pipeline_kind:PIPELINE_KIND",
        "robot-action-caption": "cosmos_curator.next.recipes.robot_action_caption.pipeline_kind:PIPELINE_KIND",
        "robot-action-split": "cosmos_curator.next.recipes.robot_action_split.pipeline_kind:PIPELINE_KIND",
        "video-caption": "cosmos_curator.next.recipes.video_caption.pipeline_kind:PIPELINE_KIND",
        "video-cut": "cosmos_curator.next.recipes.video_cut.pipeline_kind:PIPELINE_KIND",
        "video-decide": "cosmos_curator.next.recipes.video_decide.pipeline_kind:PIPELINE_KIND",
        "video-dedup": "cosmos_curator.next.recipes.video_dedup.pipeline_kind:PIPELINE_KIND",
        "video-embed": "cosmos_curator.next.recipes.video_embed.pipeline_kind:PIPELINE_KIND",
        "video-task-annotate": "cosmos_curator.next.recipes.video_task_annotate.pipeline_kind:PIPELINE_KIND",
        "video-transcode": "cosmos_curator.next.recipes.video_transcode.pipeline_kind:PIPELINE_KIND",
        # Deprecated alongside cosmos_curator.pipelines.ray_data; delete these
        # two entries and legacy_kinds.py together with that tree.
        "video_split": "cosmos_curator.pipelines.legacy_kinds:VIDEO_SPLIT_LEGACY_KIND",
        "caption_judge": "cosmos_curator.pipelines.legacy_kinds:CAPTION_JUDGE_KIND",
    }
)
