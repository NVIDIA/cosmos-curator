# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual Ray checkpoint/publication plan, with the decision engine replaced by a CPU strategy.

The recipe builds its real decision transform: the repartition, the async actor
pool with concurrent calls, and the actor's own call path. Only the engine and
its read strategy are stand-ins, and the actors hold no GPU.
"""

import asyncio
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import lance
import pyarrow as pa
import pytest
import ray

from cosmos_curator.next.inference import decisions
from cosmos_curator.next.inference.decision_questions import (
    ChoiceQuestion,
    DecisionQuestion,
    NoulQuestion,
    answers_type,
)
from cosmos_curator.next.inference.decisions import DecisionReader
from cosmos_curator.next.recipes.video_decide import pipeline
from cosmos_curator.next.recipes.video_decide.config import ResolvedVideoDecideConfig
from cosmos_curator.next.recipes.video_decide.contracts import resolve_contract
from tests.cosmos_curator.next.enrichment.fresh_cluster import assert_fresh_cluster_resume
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver
from tests.cosmos_curator.next.recipes.video_decide.conftest import RECIPE, answers_for, write_captioned_clips


class _AnswerType:
    """Build System One answers from read probabilities, like vLLM's question types."""

    def __init__(self, question: DecisionQuestion) -> None:
        self._question = question

    def answer(self, _question: object, probs: list[float], _label_mass: float) -> dict[str, Any]:
        if isinstance(self._question, NoulQuestion):
            return {"type": "noul", "noul": probs[0], "probabilities": {"yes": probs[0], "no": probs[1]}}
        if isinstance(self._question, ChoiceQuestion):
            options = list(self._question.criteria)
            return {
                "type": "choice",
                "choice": options[max(range(len(probs)), key=probs.__getitem__)],
                "probabilities": dict(zip(options, probs, strict=True)),
            }
        return {
            "type": "score",
            "score": sum(index * probability for index, probability in enumerate(probs)),
            "probabilities": {str(index): probability for index, probability in enumerate(probs)},
        }


class _WordStrategy:
    """Read each question from the caption's words, as a strategy reads: one read per question."""

    def render_state(self, state: object) -> str:
        return str(state)

    async def read(self, questions: list[Any], instructions: object, state: str, **_kwargs: Any) -> list[Any]:  # noqa: ANN401
        assert instructions is None
        await asyncio.sleep(0)
        answers = answers_for(state)
        probs = {
            "night": [answers["night"], 1.0 - answers["night"]],
            "weather": list(answers["weather"]["probabilities"].values()),
            "motion": answers["motion"]["probabilities"],
        }
        return [SimpleNamespace(probs=probs[question.id], label_mass=1.0, input_tokens=4) for question in questions]


class StubDecisionReader(DecisionReader):
    """The decision actor's own call path, with its engine and read strategy replaced."""

    def __init__(
        self,
        *,
        model: str,
        max_model_len: int | None,
        engine_kwargs: dict[str, Any],
        questions: dict[str, DecisionQuestion],
        state_column: str,
        answers_column: str,
        input_tokens_column: str,
    ) -> None:
        """Answer from words instead of a model; the staged model directory holds the work log."""
        del max_model_len, engine_kwargs
        self._log = Path(model) / "decisions.jsonl"
        self._fatal_errors = ()
        self._row_slots = asyncio.Semaphore(2)
        self._questions = questions
        self._answers_type = answers_type(questions)
        self._state_column = state_column
        self._answers_column = answers_column
        self._input_tokens_column = input_tokens_column
        self._strategy = _WordStrategy()
        self._reads = [SimpleNamespace(id=key, type=_AnswerType(question)) for key, question in questions.items()]
        self._ready = asyncio.Lock()
        self._request_prefix = "decide-stub"
        self._request_numbers = itertools.count()

    async def __call__(self, batch: pa.Table) -> pa.Table:
        """Record every clip the call receives, then answer through the real call path."""
        with self._log.open("a") as log:
            for clip_id in batch.column("clip_id").to_pylist():
                log.write(json.dumps(clip_id) + "\n")
        return await super().__call__(batch)


def assert_resume(config_json: str) -> None:
    """Resume on a fresh cluster after durable results, then publish answers and the failed caption."""
    config = ResolvedVideoDecideConfig.model_validate_json(config_json)
    write_captioned_clips(config)
    root = Path(config.input.media_root)
    map_batches = ray.data.Dataset.map_batches

    def cpu_batches(self: ray.data.Dataset, fn: Any, **kwargs: Any) -> ray.data.Dataset:  # noqa: ANN401
        if fn is StubDecisionReader:
            kwargs.pop("runtime_env", None)
            kwargs.update(num_cpus=0.5, num_gpus=0)
        return map_batches(self, fn, **kwargs)

    def work_logs() -> dict[str, list[Any]]:
        return {"decisions": [json.loads(line) for line in (root / "decisions.jsonl").read_text().splitlines()]}

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(decisions, "DecisionReader", StubDecisionReader)
        monkeypatch.setattr(pipeline, "validate_model_directory", lambda *_args, **_kwargs: root)
        monkeypatch.setattr(ray.data.Dataset, "map_batches", cpu_batches)
        summary = assert_fresh_cluster_resume(
            RECIPE,
            config,
            process=lambda processing, resolved: pipeline.decide_clips(
                processing, resolved, resolve_contract(resolved)
            ),
            work_logs=work_logs,
            num_cpus=4,
        )
    published = lance.dataset(config.input.clips_lance_uri)
    assert summary["clips_lance_version"] == published.version
    assert summary["errors"] == 1
    assert published.count_rows(filter="decision_scene_v1 IS NOT NULL") == 3
    rainy = published.to_table(columns=["clip_id"], filter="decision_scene_v1.weather.choice = 'rain'")
    assert rainy.num_rows == 1


@pytest.mark.integration
def test_checkpoint_resume_on_fresh_cluster(config: ResolvedVideoDecideConfig) -> None:
    """Exercise the decision actor pool, terminal rows, and checkpoint recovery on real Ray."""
    run_in_fresh_driver(
        "tests.cosmos_curator.next.recipes.video_decide.test_ray_pipeline:assert_resume", config.model_dump_json()
    )
