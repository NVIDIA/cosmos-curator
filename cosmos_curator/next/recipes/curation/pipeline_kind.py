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

"""Pipeline kind for the ``curate`` recipe.

``ConfigPipelineKind`` derives the template, validation, rendering, and schema
from ``CurateConfig``, so one resolver, ``CurateConfig.resolve``, serves every
operation that reads a config file. This module adds only the template's example
input and the run function, which projects ``CurateResult`` onto the CLI's
output shape.

The two-phase ``prepare_run`` and the catch-nothing rule are shared across every
kind and stated once in ``next.core.pipeline_kind``. What is specific here is the
weight of the deferral: the Curate runtime reaches lance, ray, cuml and cupy, so
``_run`` imports it lazily rather than putting the whole GPU stack on the path of
``pipeline template``.
"""

from typing import TYPE_CHECKING

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.curation.columns import CurateReason
from cosmos_curator.next.recipes.curation.config import CurateConfig

if TYPE_CHECKING:
    from cosmos_curator.next.recipes.curation.pipeline import CurateResult


def _run_payload(result: "CurateResult") -> dict[str, object]:
    """Project one run's summary onto the machine-readable ``--json`` payload.

    Assembled here rather than in the recipe so the reported shape is owned by
    the CLI surface that promises it, and the recipe keeps returning its own
    verification summary unchanged. Every field is ``O(1)``, which is what keeps
    the payload a report rather than a second copy of the verdict column.
    """
    merge = result.merge_stats
    return {
        "clips_lance_uri": result.clips_lance_uri,
        "read_version": result.read_version,
        "committed_version": result.committed_version,
        "eligible_rows": result.eligible_rows,
        "written_rows": result.written_rows,
        "requested_k": result.requested_k,
        "effective_k": result.effective_k,
        "subtask_k": result.subtask_k,
        "fit_rows": result.fit_rows,
        "fairness_groups": result.fairness_groups,
        "unfunded_groups": result.unfunded_groups,
        "target": result.target,
        "reason_counts": result.reason_counts,
        "merge_stats": {
            "labels_in": merge.labels_in,
            "labels_out": merge.labels_out,
            "clips_moved": merge.clips_moved,
            "seconds": merge.seconds,
        },
        "centroids_uri": result.centroids_uri,
    }


def _run_message(result: "CurateResult") -> str:
    """Summarize one run in a single line: the selection, the versions, then any unfunded groups.

    Unfunded groups are part of the verdict rather than a detail. A group that
    received a quota of zero contributed nothing, and which of its siblings were
    funded instead was decided by ``fairness_residual_seed`` alone - a fact no
    column preserves, because fairness groups are never persisted.
    """
    selected = result.reason_counts.get(CurateReason.SELECTED.value, 0)
    unfunded = (
        f"; {result.unfunded_groups} of {result.fairness_groups} fairness group(s) UNFUNDED, "
        "which ones decided by fairness_residual_seed alone"
        if result.unfunded_groups
        else ""
    )
    return (
        f"curate: {selected} of {result.eligible_rows} eligible row(s) selected at target {result.target}; "
        f"clips.lance v{result.read_version} -> v{result.committed_version}; "
        f"k={result.effective_k} over {result.fairness_groups} fairness group(s); "
        f"centroids -> {result.centroids_uri}{unfunded}"
    )


def _run(config: CurateConfig) -> PipelineRunOutput:
    from cosmos_curator.next.recipes.curation.pipeline import run_curate  # noqa: PLC0415

    result = run_curate(config)
    return PipelineRunOutput(json_payload=_run_payload(result), message=_run_message(result))


PIPELINE_KIND = ConfigPipelineKind(
    model=CurateConfig,
    template=ConfigTemplate(
        description="Cluster, de-duplicate and task-balance clips.lance, writing the verdict back onto its rows.",
        example={
            "clips_lance_uri": "s3://example-bucket/robot_clips/lance/clips.lance",
            "target": {"target_count": 50000},
        },
    ),
    run=_run,
)
