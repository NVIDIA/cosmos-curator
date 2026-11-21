# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The decision actor against vLLM's own decision code, and against d3 on a GPU.

The engine stand-in replaces only what needs a GPU and weights: the engine
itself and the model's tokenizer. The actor's calls into vLLM, from engine
arguments and the renderer to read-strategy selection, d3's prompt and read,
and vLLM's answers, run vLLM's own code, so an upgrade that changes one of them
fails here even where d3 is not staged.
"""

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from pydantic import TypeAdapter

from cosmos_curator.models.registry import resolve_registered_model, validate_model_directory
from cosmos_curator.next.inference import decisions
from cosmos_curator.next.inference.decision_questions import (
    DecisionQuestion,
    QuestionSet,
    canonical_answers,
    system_one_questions,
    validate_answers,
)
from cosmos_curator.next.inference.decisions import DecisionReader

pytestmark = pytest.mark.env("default")

QUESTIONS: dict[str, DecisionQuestion] = TypeAdapter(QuestionSet).validate_python(
    {
        "night": {"type": "noul", "instructions": "Is the scene at night or in darkness?"},
        "weather": {
            "type": "choice",
            "instructions": "What is the weather in the scene?",
            "criteria": {"clear": "Clear or sunny", "rain": "Rain, or wet from rain", "cannot_tell": "Not stated"},
        },
        "motion": {
            "type": "score",
            "instructions": "How much motion is in the scene?",
            "criteria": ["none", "low", "moderate", "high"],
        },
    }
)


_CODES = list("ABCDEFGHIJ")
# Every read favors the second code: yes for a noul, the second option of a choice, level 1 of a score.
_FAVORED_CODE = 1


class _Tokenizer:
    """Render and count prompt characters; d3's read only needs a chat template and token ids."""

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:  # noqa: ANN401
        assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        return "".join(f"<{message['role']}>{message['content']}" for message in messages) + "<assistant>"

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [ord(character) % 1_000 for character in text]


class _Engine:
    """Stand in for AsyncLLM serving d3: classify reads that favor one answer code."""

    def __init__(self, engine_args: Any, *, architecture: str, tasks: tuple[str, ...]) -> None:  # noqa: ANN401
        self.engine_args = engine_args
        self.tasks = tasks
        tokenizer = _Tokenizer()
        self.renderer = SimpleNamespace(tokenizer=tokenizer, get_tokenizer=lambda: tokenizer)
        self.model_config = SimpleNamespace(
            architecture=architecture,
            model=engine_args.model,
            max_model_len=engine_args.max_model_len,
            logprobs_mode="raw_logprobs",
            hf_config=SimpleNamespace(
                model_type="qwen3_5",
                decision_config={"prompt": "d3", "codes": _CODES, "temperature": 1.0},
            ),
        )
        self.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=8))
        self.requests: list[tuple[str, str]] = []

    async def get_supported_tasks(self) -> tuple[str, ...]:
        return self.tasks

    async def encode(
        self,
        engine_input: dict[str, Any],
        pooling_params: SimpleNamespace,
        request_id: str,
        **_kwargs: object,
    ) -> AsyncIterator[SimpleNamespace]:
        assert engine_input["prompt_token_ids"]
        self.requests.append((request_id, pooling_params.task))
        logits = np.zeros(len(_CODES))
        logits[_FAVORED_CODE] = 4.0
        yield SimpleNamespace(error=None, outputs=SimpleNamespace(data=logits))

    def shutdown(self) -> None:
        pass


def stubbed_reader(monkeypatch: pytest.MonkeyPatch, *, architecture: str, tasks: tuple[str, ...]) -> DecisionReader:
    """Build the real actor with the engine replaced, so every other vLLM call is real."""
    import vllm  # noqa: PLC0415

    monkeypatch.setattr(
        vllm.AsyncLLMEngine,
        "from_engine_args",
        lambda engine_args: _Engine(engine_args, architecture=architecture, tasks=tasks),
    )
    return DecisionReader(
        model="/models/vllm-sr/d3",
        max_model_len=32_768,
        engine_kwargs={},
        questions=QUESTIONS,
        state_column="caption",
        answers_column="answers",
        input_tokens_column="tokens",
    )


def test_actor_reads_through_vllms_d3_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    """VLLM's d3 strategy reads each question of each captioned row, and its answers become stored values."""
    reader = stubbed_reader(monkeypatch, architecture="D3ForSequenceClassification", tasks=("classify",))
    engine = reader._engine
    assert (engine.engine_args.tensor_parallel_size, engine.engine_args.distributed_executor_backend) == (1, "uni")
    assert engine.engine_args.max_model_len == 32_768

    batch = pa.table({"clip_id": ["a", "b", "c"], "caption": ["Rain at night.", None, "A sunny kitchen."]})
    rows = asyncio.run(reader(batch)).to_pylist()

    assert rows[1]["answers"] is None
    for row in (rows[0], rows[2]):
        answers = row["answers"]
        validate_answers(QUESTIONS, answers)
        assert answers["night"] > 0.9
        assert answers["weather"]["choice"] == "rain"
        assert answers["motion"]["score"] == pytest.approx(1.0, abs=0.1)
        assert row["tokens"] > 0
    assert [task for _, task in engine.requests] == ["classify"] * 6
    assert len({request_id for request_id, _ in engine.requests}) == 6


def test_actor_refuses_unqualified_read_strategies(monkeypatch: pytest.MonkeyPatch) -> None:
    """A chat model's label reads have other limits and semantics, so it fails before its first read."""
    reader = stubbed_reader(monkeypatch, architecture="Qwen3ForCausalLM", tasks=("generate",))
    with pytest.raises(ValueError, match=r"NextTokenStrategy, which is not qualified"):
        asyncio.run(reader(pa.table({"caption": ["Rain at night."]})))
    assert {"D3Strategy"} == decisions.QUALIFIED_READ_STRATEGIES


def test_vllm_question_types_answer_in_the_canonical_shape() -> None:
    """Our System One questions build in vLLM and its answers convert, so an upgrade changing either fails here."""
    from vllm.entrypoints.openai.decisions.question_types import build_question  # noqa: PLC0415

    answers: dict[str, Any] = {}
    for question_id, payload in system_one_questions(QUESTIONS).items():
        question = build_question(
            question_id, payload["type"], payload["instructions"], payload.get("criteria"), max_options=255
        )
        probs = [1 / len(question.options)] * len(question.options)
        answers[question_id] = question.type.answer(question, probs, 1.0)
    validate_answers(QUESTIONS, canonical_answers(QUESTIONS, answers))


def test_d3_answers_caption_states_on_a_gpu() -> None:
    """The pinned model answers through the actor exactly as the recipe runs it.

    Runs in the GPU suite, which stages registered weights; missing d3 weights fail with the download command.
    """
    model = resolve_registered_model("d3")
    model_dir = validate_model_directory(model.runtime_model_dir, model_key=model.key)
    reader = DecisionReader(
        model=str(model_dir),
        max_model_len=32_768,
        engine_kwargs={},
        questions=QUESTIONS,
        state_column="caption",
        answers_column="answers",
        input_tokens_column="tokens",
    )
    try:
        batch = pa.table(
            {
                "caption": [
                    "Dashcam video at night. Rain streaks the windshield and the wet road reflects streetlights.",
                    None,
                    "A person chops carrots in a sunny kitchen. The camera is on a tripod and does not move.",
                ]
            }
        )
        rows = asyncio.run(reader(batch)).to_pylist()
    finally:
        reader._engine.shutdown()

    assert rows[1]["answers"] is None
    assert rows[1]["tokens"] is None
    night_rain, kitchen = rows[0]["answers"], rows[2]["answers"]
    assert night_rain["night"] > 0.5
    assert night_rain["weather"]["choice"] == "rain"
    assert kitchen["night"] < 0.5
    assert rows[0]["tokens"] > 0
    validate_answers(QUESTIONS, night_rain)
