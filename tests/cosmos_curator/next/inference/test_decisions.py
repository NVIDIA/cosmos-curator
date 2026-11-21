# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The decision actor's row handling and the Ray settings the transform hands ``map_batches``.

The unit suite has no vLLM, so a stand-in strategy replaces the one the actor
selects from the engine; ``test_decisions_env.py`` runs vLLM's own code.
"""

import asyncio
import itertools
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pytest
from pydantic import TypeAdapter
from ray.data import ActorPoolStrategy

from cosmos_curator.next.inference import decisions
from cosmos_curator.next.inference.decision_questions import DecisionQuestion, QuestionSet, answers_type
from cosmos_curator.next.inference.decisions import DecisionReader, VllmDecisionConfig, build_decision_transform

QUESTIONS: dict[str, DecisionQuestion] = TypeAdapter(QuestionSet).validate_python(
    {
        "night": {"type": "noul", "instructions": "Is it night?"},
        "weather": {"type": "choice", "instructions": "Weather?", "criteria": {"clear": None, "rain": None}},
    }
)


class _AnswerType:
    """Build System One answers from read probabilities, like vLLM's question types."""

    def __init__(self, name: str, options: Sequence[str]) -> None:
        self.name = name
        self._options = options

    def answer(self, _question: object, probs: list[float], label_mass: float) -> dict[str, Any]:
        if self.name == "noul":
            return {"type": "noul", "noul": probs[0], "probabilities": {"yes": probs[0], "no": probs[1]}}
        top = max(range(len(probs)), key=probs.__getitem__)
        return {
            "type": "choice",
            "choice": self._options[top],
            "probabilities": dict(zip(self._options, probs, strict=True)),
            "confidence": probs[top] * label_mass,
        }


class _Strategy:
    """Answer each state from its text, recording what each read saw."""

    def __init__(self) -> None:
        self.states: list[str] = []
        self.request_ids: list[str] = []

    def render_state(self, state: object) -> str:
        return str(state)

    async def read(self, questions: list[Any], instructions: object, state: str, **kwargs: Any) -> list[Any]:  # noqa: ANN401
        assert instructions is None
        self.states.append(state)
        self.request_ids.append(kwargs["request_id"])
        await asyncio.sleep(0)
        night = 0.75 if "night" in state else 0.25
        rain = 0.75 if "rain" in state else 0.25
        probs = {"night": [night, 1 - night], "weather": [1 - rain, rain]}
        return [SimpleNamespace(probs=probs[q.id], label_mass=1.0, input_tokens=10) for q in questions]


class _EngineDeadError(RuntimeError):
    """Stand in for vLLM's EngineDeadError."""


def reader(strategy: _Strategy) -> DecisionReader:
    """Build an actor with a selected strategy, skipping the engine."""
    actor = DecisionReader.__new__(DecisionReader)
    actor._fatal_errors = (_EngineDeadError,)
    actor._row_slots = asyncio.Semaphore(1)
    actor._questions = QUESTIONS
    actor._answers_type = answers_type(QUESTIONS)
    actor._state_column = "caption"
    actor._answers_column = "answers"
    actor._input_tokens_column = "tokens"
    actor._ready = asyncio.Lock()
    actor._request_prefix = "decide-test"
    actor._request_numbers = itertools.count()
    actor._strategy = strategy
    actor._reads = [
        SimpleNamespace(id="night", type=_AnswerType("noul", ["yes", "no"])),
        SimpleNamespace(id="weather", type=_AnswerType("choice", ["clear", "rain"])),
    ]
    return actor


def test_reader_answers_rows_with_a_state_and_skips_the_rest() -> None:
    """Null states keep null answers; every other row gets typed answers and its input tokens."""
    strategy = _Strategy()
    batch = pa.table({"clip_id": ["a", "b", "c"], "caption": ["rain at night", None, "sunny day"]})
    result = asyncio.run(reader(strategy)(batch))

    assert result.column_names == ["clip_id", "caption", "answers", "tokens"]
    assert result.schema.field("answers").type == answers_type(QUESTIONS)
    rows = result.to_pylist()
    assert rows[0]["answers"] == {
        "night": 0.75,
        "weather": {"choice": "rain", "probabilities": {"clear": 0.25, "rain": 0.75}},
    }
    assert rows[0]["tokens"] == 20
    assert rows[1]["answers"] is None
    assert rows[1]["tokens"] is None
    assert rows[2]["answers"]["weather"]["choice"] == "clear"
    assert strategy.states == ["rain at night", "sunny day"]
    assert len(set(strategy.request_ids)) == 2


def test_reader_rejects_answers_outside_the_contract() -> None:
    """A strategy answer that breaks the probability contract fails the batch."""

    class _BrokenStrategy(_Strategy):
        async def read(self, questions: list[Any], instructions: object, state: str, **kwargs: Any) -> list[Any]:  # noqa: ANN401
            reads = await super().read(questions, instructions, state, **kwargs)
            reads[1].probs = [0.9, 0.9]
            return reads

    with pytest.raises(ValueError, match="sum to 1"):
        asyncio.run(reader(_BrokenStrategy())(pa.table({"caption": ["rain"]})))


@pytest.mark.parametrize("dies_during", ["strategy selection", "a read"])
def test_a_dead_engine_exits_the_actor_so_ray_restarts_it(monkeypatch: pytest.MonkeyPatch, dies_during: str) -> None:
    """Ray retries a call on the actor it was bound to, so a dead engine must take the process down.

    The first call reaches the engine before any read, to select the read strategy.
    """

    class _Exited(BaseException):
        pass

    class _DeadStrategy(_Strategy):
        async def read(self, *_args: object, **_kwargs: object) -> list[Any]:
            raise _EngineDeadError

    async def select_on_a_dead_engine() -> tuple[list[Any], Any]:
        raise _EngineDeadError

    def exit_process(code: int) -> None:
        raise _Exited(code)

    actor = reader(_DeadStrategy())
    if dies_during == "strategy selection":
        actor._strategy = None
        monkeypatch.setattr(actor, "_build_strategy", select_on_a_dead_engine)
    monkeypatch.setattr(decisions.os, "_exit", exit_process)
    with pytest.raises(_Exited) as exited:
        asyncio.run(actor(pa.table({"caption": ["rain"]})))
    assert exited.value.args == (1,)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"concurrency": (0, 2)}, "concurrency"),
        ({"concurrency": (3, 2)}, "concurrency"),
        ({"batch_size": 0}, "batch_size"),
        ({"engine_kwargs": {"tensor_parallel_size": 2}}, "owns them"),
        ({"engine_kwargs": {"max_model_len": 8192}}, "owns them"),
    ],
)
def test_config_rejects_settings_the_transform_owns_or_cannot_run(change: Mapping[str, Any], error: str) -> None:
    """Replica ranges are valid, and engine width and context length come from typed fields."""
    with pytest.raises(ValueError, match=error):
        VllmDecisionConfig(**({"model": "/models/d3", "concurrency": (1, 2)} | dict(change)))


def test_transform_runs_one_batch_per_call_on_single_gpu_actors() -> None:
    """One batch per call, one GPU per replica, the pool follows the range, and restarts keep Ray Data's defaults."""
    calls: list[tuple[Any, dict[str, Any]]] = []
    repartitions: list[dict[str, Any]] = []

    class _Dataset:
        def repartition(self, **kwargs: Any) -> "_Dataset":  # noqa: ANN401
            repartitions.append(kwargs)
            return self

        def map_batches(self, fn: Any, **kwargs: Any) -> str:  # noqa: ANN401
            calls.append((fn, kwargs))
            return "decided"

    config = VllmDecisionConfig(
        model="/models/d3",
        concurrency=(2, 5),
        batch_size=8,
        max_concurrent_batches=3,
        max_model_len=32_768,
        engine_kwargs={"gpu_memory_utilization": 0.9},
        runtime_env={"env_vars": {"A": "1"}},
    )
    transform = build_decision_transform(
        config, QUESTIONS, state_column="caption", answers_column="answers", input_tokens_column="tokens"
    )
    assert transform(_Dataset()) == "decided"  # type: ignore[arg-type]

    assert repartitions == [{"target_num_rows_per_block": 8, "strict": True}]
    ((fn, kwargs),) = calls
    assert fn is decisions.DecisionReader
    compute = kwargs.pop("compute")
    assert isinstance(compute, ActorPoolStrategy)
    assert (compute.min_size, compute.max_size) == (2, 5)
    assert compute.max_concurrent_calls_per_actor == 3
    assert compute.max_tasks_in_flight_per_actor == 6
    # No max_restarts or max_task_retries: Ray Data's unlimited defaults are the restart policy.
    assert kwargs == {
        "fn_constructor_kwargs": {
            "model": "/models/d3",
            "max_model_len": 32_768,
            "engine_kwargs": {"gpu_memory_utilization": 0.9},
            "questions": QUESTIONS,
            "state_column": "caption",
            "answers_column": "answers",
            "input_tokens_column": "tokens",
        },
        "batch_format": "pyarrow",
        "batch_size": 8,
        "zero_copy_batch": True,
        "num_cpus": 1,
        "num_gpus": 1,
        "runtime_env": {"env_vars": {"A": "1"}},
    }
