# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a shared Ray Data vLLM transform from recipe-owned configuration and row hooks.

Recipes supply model settings, stage memory, and request/result hooks. This
module sizes the engine pool, constructs the processor, and installs the pinned
Ray/vLLM compatibility adapter. Exact engine batches are an explicit option.
Media fetching, result semantics, checkpointing, and publication stay in recipes.

::

  VllmProcessorConfig (with VllmStageMemory for media)
        |
        v
  build_vllm_transform(config, preprocess, postprocess)
        |
        +--> vLLMEngineProcessorConfig --> build_processor
                                                |
                                                v
                                       Callable[[Dataset], Dataset]
"""

import copy
import math
import time
from collections.abc import Callable, Mapping
from functools import wraps
from typing import Any, Final, Literal, Self

import attrs
import ray
from loguru import logger
from ray.data import Dataset

# Private: Ray Data sizes a map actor's default logical memory with this function
# and exposes no public equivalent. Re-check it on every Ray upgrade: a moved
# module fails this import, but a change in how Ray Data sizes the engine actor's
# request, or in which group it places that actor, fails nothing here.
from ray.data._internal.execution.operators.map_operator import get_safe_default_logical_memory

from cosmos_curator.next.core.config import Concurrency
from cosmos_curator.next.core.ray_autoscaling import actor_pool_ceiling

# Ray Data owns horizontal replication through ``concurrency``. Letting engine
# data parallelism fan out beside it puts two schedulers on the same GPUs.
# Tensor and pipeline parallelism instead determine one replica's width.
_REJECTED_ENGINE_PARALLELISM: Final = frozenset({"data_parallel_size"})

_DEFAULT_BATCH_SIZE: Final = 32

# Matches the pinned vLLMEngineProcessorConfig default. Restated rather than left
# unpassed so a Ray upgrade cannot change a run's in-flight batch shape silently.
_DEFAULT_MAX_CONCURRENT_BATCHES: Final = 8

# The engine argument the media preparation stage and the engine itself must both
# be built from. Named here because this module copies it from one to the other;
# what goes IN it (frame budgets, decode backends) is owned by the recipe config.
_MEDIA_IO_KWARGS: Final = "media_io_kwargs"
_VLLM_ENGINE_STAGE_NAME: Final = "vLLMEngineStage"

# Copies of ONE batch's media a stage holds at its peak. Two for a stage that
# only forwards the payload: it holds the unpickled input while pickle builds
# the output buffer beside it. Every hand-off between these stages pays that
# round trip, because Arrow has no representation for an ndarray nested inside
# a struct, so the column falls back to pickle at each boundary. Three where the
# stage also decodes, which adds the resized output beside the decoded frames.
_FORWARDED_MEDIA_COPIES: Final = 2
_DECODED_MEDIA_COPIES: Final = 3

# Batches Ray Data keeps resident per actor, which multiplies the copies above.
# NOT a knob this layer owns, and the reason the reservation must restate it:
# ActorPoolMapOperator resolves the depth as the compute strategy's own value,
# else the DataContext's, else max_actor_concurrency * 2. ray.data.llm's
# build_cpu_stage_map_kwargs supplies none of the three and sets no
# max_concurrency, so a CPU stage lands on the default 1 * 2. Sizing a
# reservation for one batch therefore under-declares every such stage by half,
# and `memory` is a placement hint Ray never enforces, so the pool is admitted
# at twice the density its working set fits and the node OOMs rather than
# raising. The 2 is env_integer-backed
# (RAY_DATA_ACTOR_DEFAULT_MAX_TASKS_IN_FLIGHT_TO_MAX_CONCURRENCY_FACTOR), so it is
# a default rather than an invariant and a raised override under-declares in the
# direction that OOMs. Re-measure on a Ray upgrade or an override: only the
# factor can move, not the shape.
_BATCHES_IN_FLIGHT_PER_ACTOR: Final = 2

# Resident bytes an actor holds whatever the batch size: interpreter, tokenizer,
# and for the preparation stage the vLLM ModelConfig it builds for itself. A
# purely per-batch formula omits this and so scales to zero on a small batch,
# where the fixed cost is most of the footprint. Measured 2.45 GB on a settled
# chat-template actor between batches, rounded up for the heavier decode stage.
_ACTOR_RESIDENT_BYTES: Final = 3 * 1024 * 1024 * 1024

# Rows one worker's hook completes between timing summaries. Chosen so a run
# produces tens of lines per worker rather than one per row, which at the batch
# sizes captioning recipes use would be hundreds of thousands of lines.
_HOOK_REPORT_EVERY_ROWS: Final = 2000


def _copied_mapping(
    value: object,
    field_name: str,
) -> dict[str, Any]:
    """Validate and deep-copy a mapping into caller-independent storage."""
    if not isinstance(value, Mapping):
        msg = f"{field_name} must be a mapping, got {type(value).__name__}: {value!r}"
        raise TypeError(msg)
    return copy.deepcopy(dict(value))


def _copied_engine_kwargs(value: object) -> dict[str, Any]:
    """Validate and copy engine keyword arguments."""
    return _copied_mapping(value, "engine_kwargs")


def _copied_chat_template_kwargs(value: object) -> dict[str, Any]:
    """Copy recipe-owned chat-template arguments."""
    return _copied_mapping(value, "chat_template_kwargs")


def _copied_prepare_model_config_kwargs(value: object) -> dict[str, Any]:
    """Copy model overrides used by multimodal preparation."""
    return _copied_mapping(value, "prepare_model_config_kwargs")


def _optional_copied_runtime_env(value: object) -> dict[str, Any] | None:
    """Validate and deep-copy an optional mapping, preserving ``None``."""
    return None if value is None else _copied_mapping(value, "runtime_env")


def _validate_nonblank_string(
    _instance: object,
    attribute: "attrs.Attribute[Any]",
    value: object,
) -> None:
    """Reject non-string and blank field values."""
    if not isinstance(value, str):
        msg = f"{attribute.name} must be a str, got {type(value).__name__}: {value!r}"
        raise TypeError(msg)
    if not value.strip():
        msg = f"{attribute.name} must be a nonblank string, got {value!r}"
        raise ValueError(msg)


def _require_strict_positive_int(name: str, value: object) -> None:
    """Reject non-integer and non-positive values."""
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"{name} must be an int, got {type(value).__name__}: {value!r}"
        raise TypeError(msg)
    if value < 1:
        msg = f"{name} must be at least 1, got {value}"
        raise ValueError(msg)


def _validate_strict_positive_int(
    _instance: object,
    attribute: "attrs.Attribute[Any]",
    value: object,
) -> None:
    """Reject non-integer and non-positive field values."""
    _require_strict_positive_int(attribute.name, value)


def _validate_positive_finite_float(
    _instance: object,
    attribute: "attrs.Attribute[Any]",
    value: float,
) -> None:
    """Reject non-positive or non-finite reservations."""
    if not math.isfinite(value) or value <= 0:
        msg = f"{attribute.name} must be positive and finite, got {value!r}"
        raise ValueError(msg)


def _validate_concurrency(_instance: object, attribute: "attrs.Attribute[Any]", value: object) -> None:
    """Accept an ``(initial, ceiling)`` autoscaling range.

    Raises:
        TypeError: If the value is not a 2-tuple of ints.
        ValueError: If the initial count is below one, or the range is inverted.

    """
    # A bare bool needs no special case here even though it is an int subclass:
    # the shape check below rejects every non-tuple, bools included.
    if not (isinstance(value, tuple) and len(value) == 2):  # noqa: PLR2004 - (initial, ceiling)
        msg = f"{attribute.name} must be a 2-tuple of ints, got {value!r}"
        raise TypeError(msg)
    initial, ceiling = value
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        msg = f"{attribute.name} range must hold two ints, got {value!r}"
        raise TypeError(msg)
    if initial < 1:
        msg = f"{attribute.name} initial replica count must be at least 1, got {initial}"
        raise ValueError(msg)
    if initial > ceiling:
        msg = f"{attribute.name} range must be (initial <= ceiling), got {value!r}"
        raise ValueError(msg)


@attrs.frozen
class VllmStageMemory:
    """Per-actor heap reservations, in bytes, for the CPU stages that hold decoded media.

    Ray's resolver copies batch size, concurrency, and runtime environment from
    the processor into each stage, but not ``memory``, so every stage holding
    the decoded batch must declare its own. Ray merges each stage's output into
    the row it received, so the decoded payload rides from preparation through
    chat templating and tokenization to the engine. Detokenization runs after
    the engine has replaced the media with text and keeps Ray's default.

    Named fields rather than an ordered pair because the two are the same type
    and are told apart only by role. An ordered range validates its own order,
    so a transposition is loud; a role pair does not, and handing the
    preparation stage the smaller figure re-creates the under-declaration these
    reservations exist to prevent -- silently, and visible only as an OOM kill.
    Ray treats both as placement reservations, not enforced limits, so a stage
    exceeding one overcommits its node rather than raising.

    Attributes:
        preparation: Bytes declared by each media-preparation actor, which
            decodes the media and so peaks highest.
        forwarding: Bytes declared by each chat-template and tokenizer actor,
            which only carry the decoded column onward.

    """

    preparation: float = attrs.field(validator=_validate_positive_finite_float)
    forwarding: float = attrs.field(validator=_validate_positive_finite_float)

    def __attrs_post_init__(self) -> None:
        """Reject a pair whose preparation figure does not exceed forwarding."""
        # Equal or inverted figures mean both roles were derived from one copy
        # count, or transposed, which is the defect rather than a tuning choice:
        # it either strands budget on the two cheap stages or overcommits the
        # node on the expensive one. Raised here so no caller has to remember
        # the ordering.
        if self.preparation <= self.forwarding:
            msg = (
                f"preparation must reserve more than forwarding, got "
                f"preparation={self.preparation} forwarding={self.forwarding}"
            )
            raise ValueError(msg)

    @classmethod
    def for_decoded_media(cls, *, media_bytes_per_row: int, batch_size: int) -> Self:
        """Derive both reservations from the largest decoded payload one row can carry.

        Args:
            media_bytes_per_row: Decoded media bytes in one row at its ceiling.
                Pass a ceiling rather than an average: a reservation admitting
                the mean row is exceeded by every row above it.
            batch_size: Rows per processor batch, the same value the processor
                config uses.

        Returns:
            Reservations covering every batch Ray Data keeps in flight per actor
            plus a resident cost that does not shrink with the batch.

        """
        _require_strict_positive_int("media_bytes_per_row", media_bytes_per_row)
        _require_strict_positive_int("batch_size", batch_size)
        payload = batch_size * media_bytes_per_row

        def reservation(copies_held: int) -> float:
            return float(_ACTOR_RESIDENT_BYTES + _BATCHES_IN_FLIGHT_PER_ACTOR * copies_held * payload)

        return cls(
            preparation=reservation(_DECODED_MEDIA_COPIES),
            forwarding=reservation(_FORWARDED_MEDIA_COPIES),
        )


@attrs.frozen
class VllmProcessorConfig:
    """Engine-facing configuration for one vLLM inference transform.

    Crosses a Ray boundary, so every field is picklable. Common knobs are typed;
    everything else goes through ``engine_kwargs`` rather than growing one field
    per vLLM argument.

    Attributes:
        model: Model source the engine loads (repository id or local directory).
        max_model_len: Context length the engine and preparation stage use, or
            ``None`` to retain the model/backend default.
        tensor_parallel_size: Tensor-parallel factor within one engine replica.
        pipeline_parallel_size: Pipeline-parallel factor within one engine
            replica.
        concurrency: Engine replicas Ray Data may run, as ``(floor, ceiling)``:
            Ray starts at ``floor`` and autoscales up to ``ceiling``, so a
            cluster that gains capacity mid-run can still be used. Recipes
            derive it with ``replica_range``. Pass equal values to pin the pool
            to a fixed size. Media preparation, chat templating, and tokenization
            inherit these bounds unless ``cpu_stage_concurrency`` is set.
            Detokenization always inherits the engine bounds.
        cpu_stage_concurrency: Optional actor pool floor and ceiling for media
            preparation, chat templating, and tokenization, independent of the engine.
        batch_size: Rows per engine-stage batch (one UDF invocation).
        max_concurrent_batches: Maximum concurrent Ray actor calls per engine replica
            (``max_concurrency``). One call can process multiple inference batches.
            Costs host memory, not GPUs.
        prepare_multimodal: Whether to run the processor's media preparation
            stage. Any request whose message content references media rather than
            carrying a decoded payload needs it; a text-only request does not.
        stage_memory: Heap reservations for the stages that hold decoded media.
            Required with ``prepare_multimodal`` and rejected without it; derive
            it with ``VllmStageMemory.for_decoded_media`` or pass measured
            figures.
        chat_template_kwargs: Recipe/model-specific chat-template arguments.
        prepare_model_config_kwargs: Additional model overrides for preparation;
            model, media IO, and context length come from the shared config.
            Nonempty overrides require ``prepare_multimodal=True``.
        prepare_multimodal_content_format: Ray's text conversion by default;
            ``openai`` preserves interleaved content blocks for templates that accept them.
        tokenize_in_engine: Send rendered prompts to vLLM rather than sending decoded media through a
            separate tokenizer stage. Enable only for models with equivalent prompt tokenization.
        exact_batches: Repartition immediately before the engine so every
            non-final input block has exactly ``batch_size`` rows.
        engine_kwargs: Additional engine arguments, validated at construction.
            Consumers take a copy through ``engine_kwargs_payload`` rather than
            reading this mapping directly.
        runtime_env: Ray runtime environment for every actor the processor
            starts, copied before it is handed to the processor. On vLLM's Ray
            executor the engine stage's copy also sets ``RAY_ADDRESS`` to the
            driver's Ray cluster.

    """

    model: str = attrs.field(validator=_validate_nonblank_string)
    max_model_len: int | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(_validate_strict_positive_int),
    )
    tensor_parallel_size: int = attrs.field(default=1, validator=_validate_strict_positive_int)
    pipeline_parallel_size: int = attrs.field(default=1, validator=_validate_strict_positive_int)
    concurrency: tuple[int, int] = attrs.field(default=(1, 1), validator=_validate_concurrency)
    cpu_stage_concurrency: tuple[int, int] | None = attrs.field(
        default=None, validator=attrs.validators.optional(_validate_concurrency), kw_only=True
    )
    batch_size: int = attrs.field(default=_DEFAULT_BATCH_SIZE, validator=_validate_strict_positive_int)
    max_concurrent_batches: int = attrs.field(
        default=_DEFAULT_MAX_CONCURRENT_BATCHES,
        validator=_validate_strict_positive_int,
    )
    # Deliberately has no default, unlike every other optional field here. This
    # layer cannot derive the value: ``preprocess`` is an opaque row callable, so
    # nothing at construction time can see whether the rows it emits will
    # reference media. Defaulting to False (the pinned processor's own default)
    # would make forgetting it produce a request whose prompt carries the model's
    # vision placeholder tokens and no media - which no layer of the stack
    # rejects, so the engine generates fluent text describing nothing instead of
    # failing. Requiring the answer is what keeps that outcome unreachable by
    # omission.
    prepare_multimodal: bool = attrs.field(kw_only=True, validator=attrs.validators.instance_of(bool))
    # Paired with ``prepare_multimodal`` rather than defaulted, for that field's
    # own reason: only the caller knows the media geometry or the measured stage
    # footprint its rows produce. A number invented here would be one corpus's
    # measurement applied to every later one, and since understating it is what
    # gets a node OOM-killed, there is no safe generic guess to fall back on.
    stage_memory: VllmStageMemory | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.instance_of(VllmStageMemory)),
    )
    chat_template_kwargs: dict[str, Any] = attrs.field(factory=dict, converter=_copied_chat_template_kwargs)
    prepare_model_config_kwargs: dict[str, Any] = attrs.field(
        factory=dict, converter=_copied_prepare_model_config_kwargs
    )
    prepare_multimodal_content_format: Literal["string", "openai"] = attrs.field(
        default="string", validator=attrs.validators.in_(("string", "openai"))
    )
    tokenize_in_engine: bool = attrs.field(kw_only=True, default=False, validator=attrs.validators.instance_of(bool))
    exact_batches: bool = attrs.field(default=False, validator=attrs.validators.instance_of(bool))
    engine_kwargs: dict[str, Any] = attrs.field(
        factory=dict,
        converter=_copied_engine_kwargs,
    )
    runtime_env: dict[str, Any] | None = attrs.field(
        default=None,
        converter=_optional_copied_runtime_env,
    )

    def __attrs_post_init__(self) -> None:
        """Reject unusable media settings and conflicting engine arguments.

        Raises:
            ValueError: If stage memory or preparation overrides disagree with ``prepare_multimodal``,
                if ``engine_kwargs`` names a typed field of this class, or if it
                requests engine-side data parallelism.

        """
        # Enforced in both directions. Missing, the carrying stages silently keep
        # Ray's text-sized footprint, which is the packing error this field
        # exists to correct. Present without media preparation, it is a number
        # that reads as tuned and reserves nothing, since no stage carries a
        # payload for it to describe.
        if self.prepare_multimodal and self.stage_memory is None:
            msg = (
                "prepare_multimodal=True requires stage_memory: the stages between preparation and the "
                "engine carry the decoded payload, and Ray would otherwise schedule them on its "
                "text-sized default footprint"
            )
            raise ValueError(msg)
        if not self.prepare_multimodal and self.stage_memory is not None:
            msg = (
                "stage_memory has no effect without prepare_multimodal=True, because no stage then "
                "carries decoded media; drop it or enable media preparation"
            )
            raise ValueError(msg)
        if not self.prepare_multimodal and self.prepare_model_config_kwargs:
            msg = (
                "prepare_model_config_kwargs requires prepare_multimodal=True; drop the overrides or enable preparation"
            )
            raise ValueError(msg)
        if not self.prepare_multimodal and self.prepare_multimodal_content_format != "string":
            msg = "prepare_multimodal_content_format='openai' requires prepare_multimodal=True"
            raise ValueError(msg)
        shared_model_keys = {"model", "max_model_len", _MEDIA_IO_KWARGS}
        shadowed_model_keys = sorted(shared_model_keys & self.prepare_model_config_kwargs.keys())
        if shadowed_model_keys:
            msg = f"prepare_model_config_kwargs must not override shared model settings {shadowed_model_keys}"
            raise ValueError(msg)
        # Derived from the class rather than a hand-kept list, so a new typed
        # field is reserved automatically. Two sources of truth for a value like
        # max_model_len surfaces as an engine crash an hour into a run.
        typed_fields = {field.name for field in attrs.fields(type(self))}
        shadowed = sorted(typed_fields & self.engine_kwargs.keys())
        if shadowed:
            msg = (
                f"engine_kwargs must not duplicate typed VllmProcessorConfig fields {shadowed}; "
                "set them as config fields instead"
            )
            raise ValueError(msg)
        fanout = sorted(_REJECTED_ENGINE_PARALLELISM & self.engine_kwargs.keys())
        if fanout:
            msg = (
                f"engine_kwargs must not set {fanout}; Ray Data owns replication through "
                "concurrency, so the engine must not replicate beside it"
            )
            raise ValueError(msg)

    def engine_kwargs_payload(self) -> dict[str, Any]:
        """Return the full engine argument mapping, typed fields merged in.

        Returns:
            A fresh deep copy on every call.

        """
        # Fresh and deep per call because the pinned vLLM stack mutates both the
        # top-level mapping and nested media processor kwargs. Sharing either
        # layer would carry engine state into the next build from this config.
        return {
            **copy.deepcopy(self.engine_kwargs),
            **({"max_model_len": self.max_model_len} if self.max_model_len is not None else {}),
            "tensor_parallel_size": self.tensor_parallel_size,
            "pipeline_parallel_size": self.pipeline_parallel_size,
        }


class _ExactVLLMBatchProcessor:
    """Run a public Ray LLM processor with exact row blocks at its GPU boundary.

    Ray Data's ordinary ``map_batches(batch_size=N)`` rebundler stops after it
    accumulates *at least* ``N`` rows. It does not split the final input block,
    so a 33-row bundle reaches the stage UDF as calls of 32 and 1. Multimodal
    rows are byte-shaped into variable-size blocks, which makes those remainders
    common rather than a single end-of-stream tail.

    Ray's public Processor does not expose an operator insertion hook. Replay its
    ``__call__`` from the public stage descriptions and insert a strict streaming
    repartition directly before the vLLM stage so every non-final GPU task
    contains an exact batch.

    The replay must match the pinned ``Processor.__call__`` call for call. Ray
    2.60 builds stages with ``map_batches_internal``; the public ``map_batches``
    would send the engine's ``max_concurrency`` through its deprecated
    ``ray_remote_args`` path. A test compares the replay with
    Ray's method, so an upgrade that changes the original fails there.
    """

    def __init__(self, processor: Any) -> None:  # noqa: ANN401 -- public Ray Processor facade
        stage_names = processor.list_stage_names()
        if stage_names.count(_VLLM_ENGINE_STAGE_NAME) != 1:
            msg = f"Expected exactly one {_VLLM_ENGINE_STAGE_NAME}, found {stage_names}"
            raise ValueError(msg)
        self._processor = processor

    def __call__(self, dataset: Dataset) -> Dataset:
        """Build the processor DAG with exact batches immediately before vLLM."""
        processor = self._processor
        batch_size = processor.config.batch_size
        if processor.preprocess is not None:
            dataset = dataset.map(processor.preprocess, **processor.preprocess_map_kwargs)

        for stage_name in processor.list_stage_names():
            if stage_name == _VLLM_ENGINE_STAGE_NAME:
                logger.info("Enforcing exact {}-row blocks at the vLLM boundary", batch_size)
                dataset = dataset.repartition(target_num_rows_per_block=batch_size, strict=True)
            stage = processor.get_stage_by_name(stage_name)
            stage_kwargs = stage.get_dataset_map_batches_kwargs(
                batch_size=batch_size,
                data_column=processor.DATA_COLUMN,
            )
            dataset = dataset.map_batches_internal(stage.fn, **stage_kwargs)

        if processor.postprocess is not None:
            dataset = dataset.map(processor.postprocess, **processor.postprocess_map_kwargs)
        return dataset


def _timed_hook(
    hook: Callable[[dict[str, Any]], dict[str, Any]], label: str
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Wrap a row hook so its cumulative cost is reported periodically.

    These two hooks are the seam a recipe owns inside the processor's
    stage graph: every other stage is Ray's, runs in its own actor, and emits no
    timing. Without this, a phase that spends its time in request construction
    or result canonicalization is indistinguishable from one that spends it in
    the engine.

    Args:
        hook: The row callable to wrap.
        label: Name used in the diagnostic.

    Returns:
        A callable with the same contract as ``hook``.

    """
    state = {"rows": 0, "seconds": 0.0}

    @wraps(hook)
    def timed(row: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        try:
            return hook(row)
        finally:
            # In a finally so a raising row still contributes its cost: a hook
            # that fails slowly is exactly the case worth seeing.
            state["seconds"] += time.monotonic() - started
            state["rows"] += 1
            if not state["rows"] % _HOOK_REPORT_EVERY_ROWS:
                logger.info(
                    f"Engine {label} hook after {state['rows']} row(s): {state['seconds']:.1f}s "
                    f"cumulative, {state['seconds'] / state['rows'] * 1000:.2f} ms/row. Wall time in "
                    f"this worker only; Ray runs several of them per stage."
                )

    return timed


def replica_range(  # noqa: PLR0913 -- explicit sizing and GPU budget inputs
    concurrency: Concurrency,
    *,
    rows: int | None,
    batch_size: int,
    gpus_per_replica: int,
    available_gpus: float,
    max_gpus: float | None = None,
) -> tuple[int, int]:
    """Return the ``(floor, ceiling)`` engine replicas for ``VllmProcessorConfig.concurrency``.

    The ceiling delegates to ``actor_pool_ceiling``: the tightest finite bound among
    batches of ``rows``, a configured ``concurrency`` cap, and ``max_gpus``. Pass
    ``rows=None`` when upstream fan-out makes the row count unknown; that requires an
    integer ``concurrency`` or finite ``max_gpus`` (not an uncapped ``max_gpus=None``
    from ``allocate_gpu_budgets``).

    The floor starts as many replicas as ``available_gpus`` and the ceiling allow,
    since engines take minutes to load and Ray otherwise scales gradually.
    Because Ray never scales below the floor while inputs remain, shared
    plans must pass the stage's budgeted ``available_gpus`` and ``max_gpus`` together
    rather than cluster-wide free GPUs. Standalone plans pass
    ``ray.available_resources().get("GPU", 0.0)`` with ``max_gpus=None``. Replicas for
    workers that join later grow toward the ceiling without raising the floor.

    Args:
        concurrency: The recipe's replica cap, a positive count or ``auto``.
        rows: Rows the plan sends to the engine, such as
            ``ProcessingScope.selected_rows``, or ``None`` when unknown.
        batch_size: Rows per engine batch.
        gpus_per_replica: GPUs one replica reserves (TP times PP).
        available_gpus: Startup GPUs available to this stage at plan build. Passed in
            so sizing never depends on a live cluster.
        max_gpus: Optional GPU ceiling bounding both ``floor`` and ``ceiling``.

    Returns:
        ``(floor, ceiling)``, both at least one and ``floor <= ceiling``.

    """
    _require_strict_positive_int("gpus_per_replica", gpus_per_replica)
    if not isinstance(available_gpus, (int, float)) or isinstance(available_gpus, bool):
        msg = f"available_gpus must be a non-negative finite number, got {available_gpus!r}"
        raise TypeError(msg)
    if not math.isfinite(available_gpus) or available_gpus < 0:
        msg = f"available_gpus must be a non-negative finite number, got {available_gpus!r}"
        raise ValueError(msg)
    ceiling = actor_pool_ceiling(
        concurrency,
        rows=rows,
        batch_size=batch_size,
        gpus_per_actor=gpus_per_replica,
        max_gpus=max_gpus,
    )
    floor = min(ceiling, max(1, int(available_gpus) // gpus_per_replica))
    work = f"{rows} row(s)" if rows is not None else "streaming rows"
    budget_note = f" (budgeted to {max_gpus:g} GPU(s))" if max_gpus is not None else ""
    logger.info(
        f"vLLM engine pool for {work} in batches of {batch_size}: starting {floor} replica(s) with "
        f"{available_gpus:g} available GPU(s){budget_note} and scaling to at most {ceiling}, each on "
        f"{gpus_per_replica} GPU(s). GPUs that register later join as the pool grows, but never raise the floor."
    )
    return floor, ceiling


def _engine_placement_group_config(gpus_per_replica: int) -> dict[str, Any]:
    """Return the Ray executor's placement group with room for the engine actor.

    ``ray.data.llm`` starts the Ray executor's engine actor inside the replica's
    placement group, and Ray Core refuses an actor whose request fits no bundle.
    The pinned processor's own bundles hold only CPU and GPU, while Ray Data gives
    the actor a default logical ``memory`` request once
    ``configure_ray_data_stability`` turns that default on. The first bundle
    therefore also carries that memory, the way Ray Serve LLM merges its replica
    actor into the first bundle.
    """
    # The processor's own per-rank bundle; vLLM places one rank on each.
    rank_bundle = {"CPU": 1, "GPU": 1}
    # Sized by the function Ray Data sizes the actor's request with, for the one
    # CPU it assigns an actor that names none. A copied figure would refuse the
    # actor again if a smaller object-store or system-reserved proportion raised
    # the request above the copied figure.
    engine_memory = get_safe_default_logical_memory({"num_cpus": 1})
    return {
        "bundles": [
            {**rank_bundle, "memory": engine_memory},
            *(dict(rank_bundle) for _ in range(gpus_per_replica - 1)),
        ],
        "strategy": "PACK",
    }


def build_vllm_transform(
    config: VllmProcessorConfig,
    preprocess: Callable[[dict[str, Any]], dict[str, Any]],
    postprocess: Callable[[dict[str, Any]], dict[str, Any]],
) -> Callable[[Dataset], Dataset]:
    """Build a vLLM inference transform from row-shaped hooks.

    This module treats both hooks as opaque so request and result semantics
    remain owned by the rest of the recipe.

    Args:
        config: Engine-facing configuration.
        preprocess: Maps one input row onto the engine's expected keys.
        postprocess: Maps one generated row onto the caller's output keys.

    Returns:
        A callable applicable to a ``Dataset``.

    """
    # Keep processor construction and its dependencies outside recipe config
    # and CLI import paths.
    from ray.data.llm import (  # noqa: PLC0415 - heavyweight engine stack
        ChatTemplateStageConfig,
        PrepareMultimodalStageConfig,
        TokenizerStageConfig,
        build_processor,
        vLLMEngineProcessorConfig,
    )

    engine_kwargs = config.engine_kwargs_payload()
    gpus_per_replica = config.tensor_parallel_size * config.pipeline_parallel_size
    # Match Ray Data's vLLMEngineStage: only an absent backend key gets the width-based default.
    default_executor_backend = "uni" if gpus_per_replica == 1 else "ray"
    uses_ray_executor = engine_kwargs.get("distributed_executor_backend", default_executor_backend) == "ray"
    # None only for text-only configurations, which keep Ray's default footprint.
    stage_memory = config.stage_memory
    processor_config = vLLMEngineProcessorConfig(
        model_source=config.model,
        batch_size=config.batch_size,
        # Pass the validated (initial, ceiling) tuple through unchanged so this
        # facade and Ray share one interpretation of the autoscaling bounds.
        concurrency=config.concurrency,
        max_concurrent_batches=config.max_concurrent_batches,
        # Other backends start the actor without a group and fold every bundle key
        # other than CPU and GPU into its custom resources, where Ray rejects ``memory``.
        placement_group_config=_engine_placement_group_config(gpus_per_replica) if uses_ray_executor else None,
        # Copied for the same reason the engine kwargs are: the processor may
        # mutate what it is handed, and the config outlives one build.
        runtime_env=copy.deepcopy(config.runtime_env),
        # The preparation stage builds its own vLLM ModelConfig, so its media
        # arguments come from the engine mapping rather than a second caller
        # setting. It still receives a separate deep copy because both vLLM
        # consumers may mutate nested processor kwargs while they initialize.
        prepare_multimodal_stage=(
            PrepareMultimodalStageConfig(
                enabled=True,
                concurrency=config.cpu_stage_concurrency,
                chat_template_content_format=config.prepare_multimodal_content_format,
                memory=stage_memory.preparation if stage_memory else None,
                model_config_kwargs={
                    **copy.deepcopy(config.prepare_model_config_kwargs),
                    _MEDIA_IO_KWARGS: copy.deepcopy(engine_kwargs.get(_MEDIA_IO_KWARGS, {})),
                    # Passed so the preparation stage budgets against the SAME
                    # context length the engine admits. Left out, it builds its
                    # ModelConfig on the checkpoint's native maximum instead -
                    # measured at 262,144 against an engine configured for
                    # 32,768 - so the two halves of one request disagree about
                    # the window they are sizing for, and only the engine's
                    # limit is ever enforced.
                    **({"max_model_len": config.max_model_len} if config.max_model_len is not None else {}),
                },
            )
            if config.prepare_multimodal
            else False
        ),
        # Declared here to carry the reservation (and disable tokenization when
        # the engine owns it): both stages are enabled by default under this
        # pin, and the resolver still fills batch_size, concurrency, runtime_env
        # and model_source from the processor-level settings above when unset
        # on a stage. It does NOT
        # propagate ``memory``, which is why each stage that holds the media has
        # to name it.
        #
        # Detokenize is absent on purpose. It runs downstream of the engine,
        # which has already replaced the media with generated text, so its rows
        # are text-sized and Ray's default footprint is the right one.
        chat_template_stage=ChatTemplateStageConfig(
            enabled=True,
            concurrency=config.cpu_stage_concurrency,
            memory=stage_memory.forwarding if stage_memory else None,
            chat_template_kwargs=copy.deepcopy(config.chat_template_kwargs),
        ),
        tokenize_stage=(
            False
            if config.tokenize_in_engine
            else TokenizerStageConfig(
                enabled=True,
                concurrency=config.cpu_stage_concurrency,
                memory=stage_memory.forwarding if stage_memory else None,
            )
        ),
        engine_kwargs=engine_kwargs,
        # Passed explicitly even though it matches the pinned default: True makes
        # the engine stage swallow request failures and continue, which is right
        # for one unusable input row and wrong for a dead engine. Callers that
        # need per-row error rows pre-seed them in ``preprocess`` instead,
        # because Ray bypasses ``postprocess`` for a failed row entirely.
        #
        # The consequence is that under this pin the stage RE-RAISES a per-row
        # failure and never emits an `__inference_error__` row of its own, so an
        # engine fault ends the run. That is the intended trade, and what makes
        # it affordable is a caller-installed row checkpoint bounding the loss to
        # the rows not yet committed. A caller that has no checkpoint pays a full
        # re-run per fault; flipping this flag to buy that back instead would
        # publish a corrupt engine's output as ordinary per-row data.
        should_continue_on_error=False,
    )
    processor = build_processor(
        processor_config,
        preprocess=_timed_hook(preprocess, "preprocess"),
        postprocess=_timed_hook(postprocess, "postprocess"),
    )
    # Only the Ray executor's engine core joins the Ray cluster, so other
    # backends keep the caller's environment as given.
    if uses_ray_executor:
        engine_stage = processor.get_stage_by_name(_VLLM_ENGINE_STAGE_NAME)
        # Copied, not edited in place: the engine stage holds the processor-level
        # mapping that the CPU stages are built from as well.
        engine_env = copy.deepcopy(engine_stage.map_batches_kwargs.get("runtime_env")) or {}
        env_vars = engine_env.get("env_vars")
        # The engine core is a separate process that calls ``ray.init()`` without
        # an address and then reads the replica's placement group. vLLM hands it
        # the cluster address only when the start method is not already spawn,
        # and the image presets spawn, so without this the core can start a
        # separate Ray instance that does not know the group. ``build_processor``
        # has already connected this driver, so the address names the cluster
        # the replicas run on.
        engine_env["env_vars"] = {
            **({} if env_vars is None else env_vars),
            "RAY_ADDRESS": ray.get_runtime_context().gcs_address,
        }
        engine_stage.map_batches_kwargs["runtime_env"] = engine_env
    # ``min_size`` is a FLOOR, not a starting point: Ray Data never scales an
    # actor pool below it, so those GPUs are reserved for the whole run whether
    # or not work ever reaches them. Spelled out in GPU terms because that is the
    # figure an idle-GPU reaper reports back, and reconstructing it from a
    # replica count and a parallel size is exactly the arithmetic this line
    # exists to spare an operator.
    floor, ceiling = config.concurrency
    logger.info(
        f"Built vLLM transform for {config.model} with an engine pool floored at {floor} replica(s) and "
        f"capped at {ceiling}, each on {gpus_per_replica} GPU(s); the floor pins "
        f"{floor * gpus_per_replica} GPU(s) for the run's duration.",
    )
    if config.exact_batches:
        return _ExactVLLMBatchProcessor(processor)
    return processor
