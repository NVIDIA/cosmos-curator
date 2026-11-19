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

"""Pipeline kind for the ``embeddings`` recipe.

``ConfigPipelineKind`` derives the template, validation, rendering, and schema
from ``EmbeddingPipelineConfig``, so one resolver, ``EmbeddingPipelineConfig.resolve``,
serves every operation that reads a config file. This module adds only the
template's example inputs and the run function, which projects the run's summary
onto the CLI's output shape. The embedding runtime reaches torch, transformers,
sentence_transformers, lance, and ray, so ``_run`` imports it lazily rather than
putting all of them on the path of ``pipeline template``.

The kind catches nothing and raises nothing of its own. That is what lets the
generic runtime tell a config fault from a run fault by where it arose: the
former surfaces from ``prepare_run``, the latter from the returned closure. It
also needs no partial-success channel, because every way a modality can fail to
publish raises before its own commit, so a returned result always describes work
that is canonical. How a raise is labelled and what it exits with belongs to
``pipeline_runtime`` - see that module rather than a paraphrase here.
"""

from typing import TYPE_CHECKING

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.embeddings.config import EmbeddingPipelineConfig

if TYPE_CHECKING:
    from cosmos_curator.next.recipes.embeddings.embed import EmbeddingRunResult


def _run_payload(result: "EmbeddingRunResult", *, clips_lance_uri: str) -> dict[str, object]:
    """Project one run's summary onto the machine-readable ``--json`` payload.

    Assembled here rather than in the recipe so the reported shape is owned by
    the CLI surface that promises it, and the recipe keeps returning its own
    verification summary unchanged.

    ``result_identity`` is reported because it is the only fact here that answers
    "did my model change take effect": a rebuilt group and an untouched one
    differ in the identity their rows now carry, not in the counts.

    A non-null ``ending_version`` with every ``committed_version`` null is the
    schema widening: the columns were added and no fill followed them.
    """
    return {
        "clips_lance_uri": clips_lance_uri,
        "ending_version": result.ending_version,
        "modalities": [
            {
                "modality": modality.modality.value,
                "selected": modality.selected,
                "filled": modality.filled,
                "failed": modality.failed,
                "committed_version": modality.committed_version,
                "result_identity": modality.result_identity,
            }
            for modality in result.modalities
        ],
        "action_pca": (
            None
            if result.action is None
            else {"fingerprint": result.action.fingerprint, "samples_used": result.action.samples_used}
        ),
    }


def _version_phrase(result: "EmbeddingRunResult") -> str:
    """Describe what the run left on the table: nothing, a fill, or only the columns.

    "unchanged" is reserved for a run that committed nothing at all, widening
    included, so a version named here always describes the table the reader was
    given.
    """
    if result.ending_version is None:
        return "clips.lance unchanged"
    if result.committed_only_the_widening:
        return f"clips.lance at v{result.ending_version} (columns added, no fill committed)"
    return f"clips.lance at v{result.ending_version}"


def _run_message(result: "EmbeddingRunResult") -> str:
    """Summarize one run in a single line: filled/selected per modality, then the table version.

    The counts describe only what this run published, never how much of the group
    is complete: a top-up that embedded four new clips onto a million filled rows
    reads ``4/4``. Completeness is not claimed here because nothing claims it -
    the owed-work predicate is re-evaluated every run.
    """
    per_modality = ", ".join(
        f"{modality.modality.value} {modality.filled}/{modality.selected}" for modality in result.modalities
    )
    return f"embeddings: {per_modality}; {_version_phrase(result)}"


def _run(config: EmbeddingPipelineConfig) -> PipelineRunOutput:
    from cosmos_curator.next.recipes.embeddings.embed import run_embedding_pipeline  # noqa: PLC0415

    result = run_embedding_pipeline(config)
    # Returned unconditionally: a modality either published its owed rows or
    # raised, so there is no partial outcome for this kind to turn into an exit
    # status. A row counted in ``failed`` WAS attempted and left NULL, which the
    # next run's own predicate re-selects, so it is reported rather than refused.
    return PipelineRunOutput(
        json_payload=_run_payload(result, clips_lance_uri=config.clips_lance_uri),
        message=_run_message(result),
    )


PIPELINE_KIND = ConfigPipelineKind(
    model=EmbeddingPipelineConfig,
    template=ConfigTemplate(
        description="Embed clips in place, adding one embedding column group per enabled modality.",
        example={
            "clips_lance_uri": "s3://example-bucket/robot_clips/lance/clips.lance",
            # Defaulted in the model, but to a placeholder bucket, so a config
            # that leaves it alone cannot load a checkpoint.
            "model_weights_path": "s3://example-bucket/model_weights/",
        },
        required=("model_weights_path",),
    ),
    run=_run,
)
