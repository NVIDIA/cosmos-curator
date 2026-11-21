# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Answer a fixed set of typed questions about each row's state with vLLM in Ray Data actors.

``build_decision_transform`` returns a ``Dataset`` transform. Each actor owns one
vLLM engine on one GPU and answers every question of the set for each row through
vLLM's structured-decision read strategy for the model. That is the code behind
vLLM's own ``/v1/systemone`` endpoint, so a pinned model answers here as it does
when served.

Only strategies in ``QUALIFIED_READ_STRATEGIES`` run. Strategies differ in what a
recipe's contract has to record: Clef's truncates a long state to fit its context,
and chat models read through answer labels allow at most 26 options per choice and
report how much probability landed on a label at all. A strategy joins the set
once its limits are in config validation and its semantics are in the result
contract. Decision 3.0 (d3) reads each question on its own and refuses a read
longer than ``max_model_len`` instead of truncating it.

::

  rows with a text state column
        |  repartitioned to batch_size rows per block: one block per actor call
        v
  DecisionReader actor (one per GPU): AsyncLLM + vLLM read strategy
        |  all of a row's questions in one strategy read
        v
  rows + answers column (decision_questions.answers_type) + input-token column

A null state skips its row: the answers and token columns stay null, and the
recipe decides what that means. An invalid request, such as a read longer than
``max_model_len``, raises and fails the run rather than becoming a row value. A
dead engine exits its actor, so Ray restarts the actor and retries the actor's
calls. The pool keeps Ray Data's default restart policy, unlimited restarts and
task retries, like every Curator Next actor pool.
"""

import asyncio
import itertools
import math
import os
import uuid
from collections.abc import Callable, Mapping
from typing import Any, Final

import attrs
import pyarrow as pa
from loguru import logger
from ray.data import ActorPoolStrategy, Dataset

from cosmos_curator.next.inference.decision_questions import (
    DecisionQuestion,
    answers_type,
    canonical_answers,
    system_one_questions,
)

QUALIFIED_READ_STRATEGIES: Final = frozenset({"D3Strategy"})

# Ray Data replicates actors; one replica answers on one GPU. Wider replicas need
# Ray's placement-group executor and stay out of scope until a model needs them.
_ENGINE_KWARGS_OWNED_HERE: Final = frozenset(
    {
        "model",
        "max_model_len",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "distributed_executor_backend",
    }
)

# Ray Data LLM bounds an engine's pending requests at this multiple of
# ``max_num_seqs``; a deeper queue slows vLLM's scheduler without adding throughput.
_PENDING_REQUESTS_PER_ENGINE_SEQUENCE: Final = 1.1


def _positive_int(_instance: object, attribute: "attrs.Attribute[Any]", value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        msg = f"{attribute.name} must be a positive int, got {value!r}"
        raise ValueError(msg)


def _optional_positive_int(instance: object, attribute: "attrs.Attribute[Any]", value: object) -> None:
    if value is not None:
        _positive_int(instance, attribute, value)


def _replica_range(_instance: object, attribute: "attrs.Attribute[Any]", value: object) -> None:
    if not (
        isinstance(value, tuple)
        and len(value) == 2  # noqa: PLR2004 - (floor, ceiling)
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
        and 1 <= value[0] <= value[1]
    ):
        msg = f"{attribute.name} must be a (floor, ceiling) pair of ints with 1 <= floor <= ceiling, got {value!r}"
        raise ValueError(msg)


def _engine_kwargs(value: Mapping[str, Any]) -> dict[str, Any]:
    owned = sorted(_ENGINE_KWARGS_OWNED_HERE & value.keys())
    if owned:
        msg = f"engine_kwargs must not set {owned}; the decision transform owns them"
        raise ValueError(msg)
    return dict(value)


@attrs.frozen
class VllmDecisionConfig:
    """Engine and actor-pool settings for one decision transform; every field crosses a Ray boundary.

    Attributes:
        model: Local directory of the pinned model, staged on every worker.
        concurrency: ``(floor, ceiling)`` engine replicas, one GPU each. Ray starts
            at least ``floor`` and scales up to ``ceiling`` as GPUs appear. Recipes
            derive it with ``vllm.replica_range`` and ``gpus_per_replica=1``.
        batch_size: Rows per actor call. Rows are repartitioned to this many per
            block, so a call is also the unit Ray retries.
        max_concurrent_batches: Concurrent calls per replica, so the engine always
            holds queued reads.
        max_model_len: Longest prompt the engine admits, or ``None`` for the model's
            maximum. One question's read longer than this raises.
        engine_kwargs: Further ``vllm.AsyncEngineArgs``; settings this transform owns are rejected.
        runtime_env: Ray runtime environment for the engine actors.

    """

    model: str = attrs.field(validator=attrs.validators.min_len(1))
    concurrency: tuple[int, int] = attrs.field(validator=_replica_range)
    batch_size: int = attrs.field(default=16, validator=_positive_int)
    max_concurrent_batches: int = attrs.field(default=4, validator=_positive_int)
    max_model_len: int | None = attrs.field(default=None, validator=_optional_positive_int)
    engine_kwargs: dict[str, Any] = attrs.field(factory=dict, converter=_engine_kwargs)
    runtime_env: dict[str, Any] | None = None


class DecisionReader:
    """One vLLM engine answering a fixed question set for each row's state, on one GPU.

    Every actor incarnation builds its engine from the staged model. The read
    strategy needs the engine's supported tasks, which vLLM reports
    asynchronously, so the first call selects it.
    """

    def __init__(  # noqa: PLR0913 -- each argument is one independent actor setting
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
        """Start the engine; reads begin on the first call."""
        import vllm  # noqa: PLC0415 - heavyweight engine stack, loaded only in actors
        from vllm.renderers.online_renderer import OnlineRenderer  # noqa: PLC0415
        from vllm.v1.engine.exceptions import EngineDeadError  # noqa: PLC0415

        engine_args = vllm.AsyncEngineArgs(
            model=model,
            max_model_len=max_model_len,
            tensor_parallel_size=1,
            # One process per replica, as Ray Data LLM runs single-GPU engines.
            distributed_executor_backend="uni",
            **engine_kwargs,
        )
        self._engine = vllm.AsyncLLMEngine.from_engine_args(engine_args)
        self._renderer = OnlineRenderer(
            self._engine.model_config,
            self._engine.renderer,
            request_logger=None,
            chat_template=None,
            chat_template_content_format="auto",
        )
        self._fatal_errors: tuple[type[BaseException], ...] = (EngineDeadError,)
        # A row submits one read per question at once, so bound rows rather than reads.
        max_num_seqs = self._engine.vllm_config.scheduler_config.max_num_seqs
        pending_rows = math.ceil(_PENDING_REQUESTS_PER_ENGINE_SEQUENCE * max_num_seqs / len(questions))
        self._row_slots = asyncio.Semaphore(max(1, pending_rows))
        self._questions = questions
        self._answers_type = answers_type(questions)
        self._state_column = state_column
        self._answers_column = answers_column
        self._input_tokens_column = input_tokens_column
        self._strategy: Any = None
        self._reads: list[Any] = []
        self._ready = asyncio.Lock()
        self._request_prefix = f"decide-{uuid.uuid4().hex[:12]}"
        self._request_numbers = itertools.count()

    def __del__(self) -> None:
        """Stop the engine's processes with the actor."""
        engine = getattr(self, "_engine", None)
        if engine is not None:
            engine.shutdown()

    async def _select_strategy(self) -> None:
        """Select the model's read strategy and build its questions, once per actor."""
        if self._strategy is not None:
            return
        async with self._ready:
            if self._strategy is None:
                self._reads, self._strategy = await self._build_strategy()

    async def _build_strategy(self) -> tuple[list[Any], Any]:
        from vllm.entrypoints.openai.decisions.question_types import build_question  # noqa: PLC0415
        from vllm.entrypoints.openai.decisions.strategies import (  # noqa: PLC0415
            ReadContext,
            select_read_strategy,
        )

        model_config = self._engine.model_config
        strategy_class = select_read_strategy(model_config, await self._engine.get_supported_tasks())
        if strategy_class.__name__ not in QUALIFIED_READ_STRATEGIES:
            msg = (
                f"{model_config.architecture} reads through {strategy_class.__name__}, which is not qualified for "
                f"decisions here; qualified: {sorted(QUALIFIED_READ_STRATEGIES)}"
            )
            raise ValueError(msg)
        strategy = strategy_class(
            ReadContext(
                engine_client=self._engine,
                online_renderer=self._renderer,
                chat_template=None,
                chat_template_content_format="auto",
                default_chat_template_kwargs={},
            )
        )
        limits = strategy.limits()
        if len(self._questions) > limits.max_questions:
            msg = f"{strategy_class.__name__} answers at most {limits.max_questions} questions per read"
            raise ValueError(msg)
        reads = [
            build_question(
                question_id,
                question["type"],
                question["instructions"],
                question.get("criteria"),
                limits.max_options,
                labeled=limits.labeled,
            )
            for question_id, question in system_one_questions(self._questions).items()
        ]
        logger.info(f"Decision reads use {strategy_class.__name__} for {model_config.model}")
        return reads, strategy

    async def _decide(self, state: object) -> tuple[dict[str, Any], int]:
        strategy = self._strategy
        async with self._row_slots:
            reads = await strategy.read(
                self._reads,
                None,
                strategy.render_state(state),
                request_id=f"{self._request_prefix}-{next(self._request_numbers)}",
                chat_template_kwargs=None,
                lora_request=None,
                priority=0,
            )
        answers = {
            question.id: question.type.answer(question, read.probs, read.label_mass)
            for question, read in zip(self._reads, reads, strict=True)
        }
        return canonical_answers(self._questions, answers), sum(read.input_tokens for read in reads)

    async def __call__(self, batch: pa.Table) -> pa.Table:
        """Answer every question for each row with a state, concurrently across the batch."""
        states = batch.column(self._state_column).to_pylist()
        try:
            # The first call also reaches the engine, to select the read strategy.
            await self._select_strategy()
            decided = await asyncio.gather(*(self._decide(state) for state in states if state is not None))
        except self._fatal_errors as error:
            # The engine process died and this actor lives on. Raised from the call, the
            # error would fail the run. Ray retries a call on the actor it was bound to,
            # so only exiting the process lets Ray restart the actor and retry its calls,
            # as Ray Data LLM does for its engines.
            logger.error(f"vLLM engine died; exiting the decision actor so Ray restarts it: {error}")
            os._exit(1)
        results = iter(decided)
        answered = [None if state is None else next(results) for state in states]
        return batch.append_column(
            pa.field(self._answers_column, self._answers_type),
            pa.array([None if result is None else result[0] for result in answered], type=self._answers_type),
        ).append_column(
            pa.field(self._input_tokens_column, pa.int64()),
            pa.array([None if result is None else result[1] for result in answered], type=pa.int64()),
        )


def build_decision_transform(
    config: VllmDecisionConfig,
    questions: Mapping[str, DecisionQuestion],
    *,
    state_column: str,
    answers_column: str,
    input_tokens_column: str,
) -> Callable[[Dataset], Dataset]:
    """Build a transform appending each row's answers and the input tokens its reads used.

    Args:
        config: Engine and actor-pool settings.
        questions: The question set, in answer-field order.
        state_column: Column holding each row's state; null skips the row.
        answers_column: New column of ``decision_questions.answers_type(questions)``.
        input_tokens_column: New int64 column: prompt tokens across the row's reads.

    Returns:
        A callable applying the decision actors to a ``Dataset``.

    """
    question_set = dict(questions)
    floor, ceiling = config.concurrency

    def transform(rows: Dataset) -> Dataset:
        # One block per call. A call is what Ray binds to one actor and retries, and what
        # reaches the checkpoint when it finishes, so small calls let replicas that join
        # late take queued work and bound the work an actor's loss repeats.
        batches = rows.repartition(target_num_rows_per_block=config.batch_size, strict=True)
        return batches.map_batches(
            DecisionReader,  # type: ignore[arg-type]
            fn_constructor_kwargs={
                "model": config.model,
                "max_model_len": config.max_model_len,
                "engine_kwargs": dict(config.engine_kwargs),
                "questions": question_set,
                "state_column": state_column,
                "answers_column": answers_column,
                "input_tokens_column": input_tokens_column,
            },
            batch_format="pyarrow",
            batch_size=config.batch_size,
            zero_copy_batch=True,
            compute=ActorPoolStrategy(
                min_size=floor,
                max_size=ceiling,
                max_concurrent_calls_per_actor=config.max_concurrent_batches,
                # Overlap Ray's batching with reads, as Ray Data LLM does for its engines.
                max_tasks_in_flight_per_actor=2 * config.max_concurrent_batches,
            ),
            num_cpus=1,
            num_gpus=1,
            runtime_env=config.runtime_env,
        )

    logger.info(
        f"Built decision transform for {config.model}: {len(question_set)} question(s), between {floor} and "
        f"{ceiling} single-GPU replica(s); the floor pins {floor} GPU(s) for the run."
    )
    return transform
