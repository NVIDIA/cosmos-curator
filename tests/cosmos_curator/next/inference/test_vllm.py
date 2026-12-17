# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared vLLM config, stage memory, replica range, and exact-batch replay.

Tests that build a transform run against a local stub processor rather than a
real one: ``build_processor`` calls ``ray.init`` and downloads tokenizer files,
so building a real processor needs a live cluster and a network. The stub
reproduces stage names and each stage's ``map_batches`` kwargs.
"""

import collections
import pickle
import sys
import types
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import attrs
import pyarrow as pa
import pytest
import ray
from ray.data import ActorPoolStrategy
from ray.llm._internal.batch.processor.base import Processor

from cosmos_curator.next.inference import vllm as engine
from cosmos_curator.next.inference.vllm import (
    VllmProcessorConfig,
    VllmStageMemory,
    build_vllm_transform,
    replica_range,
)

# Any valid pair; tests that size reservations derive their own.
_MEDIA_STAGE_MEMORY = VllmStageMemory(preparation=8192, forwarding=4096)


@attrs.define
class _StubStage:
    """Stage that accepts a kwargs assignment, like the pinned pydantic stage."""

    map_batches_kwargs: dict[str, Any]


@attrs.define
class _StubProcessor:
    """Minimal stand-in exposing the processor's two stage accessors."""

    stages: dict[str, Any]

    def list_stage_names(self) -> list[str]:
        """Return the stage names in insertion order."""
        return list(self.stages)

    def get_stage_by_name(self, name: str) -> Any:  # noqa: ANN401 -- stubs vary by test
        """Return one stage by name."""
        return self.stages[name]


@pytest.fixture
def make_config() -> Callable[..., VllmProcessorConfig]:
    """Return a factory building a valid config with per-test overrides."""

    def _factory(**overrides: Any) -> VllmProcessorConfig:  # noqa: ANN401 -- passthrough overrides
        defaults: dict[str, Any] = {
            "model": "stub/model",
            "max_model_len": 4096,
            "prepare_multimodal": False,
        }
        return VllmProcessorConfig(**(defaults | overrides))

    return _factory


def test_config_rejects_non_positive_tensor_parallel_size(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """A replica must shard across at least one GPU."""
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        make_config(tensor_parallel_size=0)


def test_config_rejects_non_positive_pipeline_parallel_size(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """A replica must contain at least one pipeline stage."""
    with pytest.raises(ValueError, match="pipeline_parallel_size"):
        make_config(pipeline_parallel_size=0)


def test_config_rejects_a_non_string_model(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """A model source must use the documented string category."""
    with pytest.raises(TypeError, match="model"):
        make_config(model=["stub/model"])


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("max_model_len", 1.5),
        ("max_model_len", True),
        ("tensor_parallel_size", 1.5),
        ("tensor_parallel_size", True),
        ("pipeline_parallel_size", 1.5),
        ("pipeline_parallel_size", True),
        ("batch_size", 1.5),
        ("batch_size", True),
        ("max_concurrent_batches", 1.5),
        ("max_concurrent_batches", True),
    ],
)
def test_config_rejects_non_integer_values_for_positive_integer_fields(
    make_config: Callable[..., VllmProcessorConfig],
    field_name: str,
    invalid_value: object,
) -> None:
    """Positive-integer fields reject comparison-compatible wrong types."""
    with pytest.raises(TypeError, match=field_name):
        make_config(**{field_name: invalid_value})


@pytest.mark.parametrize(
    "field_name",
    ["max_model_len", "tensor_parallel_size", "pipeline_parallel_size", "batch_size", "max_concurrent_batches"],
)
def test_config_accepts_one_for_positive_integer_fields(
    make_config: Callable[..., VllmProcessorConfig],
    field_name: str,
) -> None:
    """One remains the valid lower boundary for every positive-integer field."""
    assert getattr(make_config(**{field_name: 1}), field_name) == 1


@pytest.mark.parametrize("invalid_value", [1, "false"])
def test_config_rejects_non_boolean_multimodal_choices(
    make_config: Callable[..., VllmProcessorConfig],
    invalid_value: object,
) -> None:
    """The required media-preparation choice must be an actual boolean."""
    with pytest.raises(TypeError, match="prepare_multimodal"):
        make_config(prepare_multimodal=invalid_value)


@pytest.mark.parametrize(
    ("prepare_multimodal", "stage_memory"),
    [(False, None), (True, _MEDIA_STAGE_MEMORY)],
)
def test_config_accepts_boolean_multimodal_choices(
    make_config: Callable[..., VllmProcessorConfig],
    prepare_multimodal: object,
    stage_memory: VllmStageMemory | None,
) -> None:
    """Both explicit media-preparation choices remain valid, each with its own memory.

    The memory is parametrized alongside the flag because the two are accepted
    only in agreement; the pairing itself is asserted elsewhere.
    """
    config = make_config(prepare_multimodal=prepare_multimodal, stage_memory=stage_memory)
    assert config.prepare_multimodal is prepare_multimodal


@pytest.mark.parametrize("field_name", ["preparation", "forwarding"])
@pytest.mark.parametrize("invalid_value", [float("inf"), float("-inf"), float("nan"), 0, -1])
def test_stage_memory_rejects_unusable_reservations(field_name: str, invalid_value: float) -> None:
    """Every reservation must describe positive, finite schedulable memory."""
    reservations = {"preparation": 8192, "forwarding": 4096, field_name: invalid_value}
    with pytest.raises(ValueError, match=field_name):
        VllmStageMemory(**reservations)


def test_stage_memory_accepts_integer_and_float_reservations() -> None:
    """Measured figures may be given in either numeric type."""
    reservations = VllmStageMemory(preparation=8192, forwarding=4096.5)
    assert (reservations.preparation, reservations.forwarding) == (8192, 4096.5)


def test_media_reservations_cover_every_batch_in_flight_and_the_resident_cost() -> None:
    """Each reservation must cover both in-flight batches plus the resident cost.

    Pinned against literals rather than the formula: an assertion re-deriving
    its expectation from the same constants would hold just as well if the
    in-flight factor or the resident term were dropped, which is the regression
    that packs twice the actors a node can hold and OOM-kills it.
    """
    # 3 GiB resident, plus 7 rows x 11 MiB x 2 batches in flight x the copies held.
    assert VllmStageMemory.for_decoded_media(media_bytes_per_row=11 * 1024 * 1024, batch_size=7) == VllmStageMemory(
        preparation=3_705_667_584.0,
        forwarding=3_544_186_880.0,
    )


@pytest.mark.parametrize(
    ("field_name", "invalid_value", "error"),
    [
        ("media_bytes_per_row", 0, ValueError),
        ("media_bytes_per_row", 1.5, TypeError),
        ("batch_size", 0, ValueError),
        ("batch_size", True, TypeError),
    ],
)
def test_derived_reservations_reject_unusable_inputs(
    field_name: str,
    invalid_value: object,
    error: type[Exception],
) -> None:
    """A zero or non-integer payload or batch would size a reservation for nothing."""
    inputs: dict[str, Any] = {"media_bytes_per_row": 1024, "batch_size": 8, field_name: invalid_value}
    with pytest.raises(error, match=field_name):
        VllmStageMemory.for_decoded_media(**inputs)


@pytest.fixture
def short_hook_report_interval(monkeypatch: pytest.MonkeyPatch) -> int:
    """Shorten the timed hook's reporting interval and return the value set.

    The shipped interval is a log-volume choice rather than a contract, so
    driving thousands of rows to observe one line would pin the constant instead
    of the accounting it gates.
    """
    interval = 3
    monkeypatch.setattr(engine, "_HOOK_REPORT_EVERY_ROWS", interval, raising=True)
    return interval


def test_a_timed_hook_returns_what_the_wrapped_hook_returned() -> None:
    """Timing must be transparent: the row the engine sees is the hook's own.

    The wrapper sits on the request-construction and result-canonicalization
    path, so a row it rebuilt, copied, or replaced with its own bookkeeping
    would change what the engine is asked to generate.
    """
    produced = {"prompt": "describe", "sampling_params": {"temperature": 0.0}}

    returned = engine._timed_hook(lambda _row: produced, "preprocess")({"clip_id": "c0"})

    assert returned is produced


def test_a_timed_hook_propagates_the_wrapped_hooks_failure() -> None:
    """A failing row must still fail. Timing may not convert a fault into a row."""

    def explode(row: dict[str, Any]) -> dict[str, Any]:
        del row
        msg = "request could not be built"
        raise ValueError(msg)

    with pytest.raises(ValueError, match="request could not be built"):
        engine._timed_hook(explode, "preprocess")({"clip_id": "c0"})


def test_a_timed_hook_accounts_a_row_that_raised(
    short_hook_report_interval: int,
    loguru_records: list[dict[str, Any]],
) -> None:
    """A raising row must contribute its cost, which is what the ``finally`` buys.

    A hook that fails slowly is exactly the case worth seeing, and accounting
    only successful rows hides it: the tally then advances on the surviving rows
    alone. Driven so the LAST row of the interval is the one that raises, so the
    report can only appear if that row was counted -- accounting placed after
    the wrapped call leaves the tally one short and emits nothing.
    """
    calls = iter(range(short_hook_report_interval))

    def failing_last(row: dict[str, Any]) -> dict[str, Any]:
        if next(calls) == short_hook_report_interval - 1:
            msg = "the slow one"
            raise ValueError(msg)
        return row

    hook = engine._timed_hook(failing_last, "preprocess")
    for _ in range(short_hook_report_interval - 1):
        hook({"clip_id": "c0"})
    with pytest.raises(ValueError, match="the slow one"):
        hook({"clip_id": "c0"})

    (reported,) = [record["message"] for record in loguru_records if record["level"].name == "INFO"]
    assert f"preprocess hook after {short_hook_report_interval} row(s)" in reported


def test_a_timed_hook_stays_silent_below_its_reporting_interval(
    short_hook_report_interval: int,
    loguru_records: list[dict[str, Any]],
) -> None:
    """The negative control for the interval, on the other side of its comparison.

    Every assertion above is satisfied by a hook that logged on each row, which
    at this recipe's batch sizes is hundreds of thousands of lines. Only a row
    count BELOW the interval can tell periodic reporting from unconditional.
    """
    hook = engine._timed_hook(lambda row: row, "postprocess")
    for _ in range(short_hook_report_interval - 1):
        hook({"clip_id": "c0"})

    assert [record for record in loguru_records if record["level"].name == "INFO"] == []


def test_reservations_refuse_a_preparation_figure_that_does_not_exceed_forwarding() -> None:
    """The carrier of the two figures must reject them equal or inverted.

    Both roles derived from one copy count is the defect the split exists to
    prevent, and it is silent: it either strands budget on the two cheap stages
    or overcommits the node on the expensive one. Enforced at construction so
    no caller has to remember which figure belongs to which stage.
    """
    with pytest.raises(ValueError, match="preparation must reserve more"):
        VllmStageMemory(preparation=1.0, forwarding=1.0)


def test_shrinking_the_batch_leaves_the_resident_cost_standing() -> None:
    """Only the payload term scales with the batch; the resident cost does not.

    A purely per-batch formula trends to zero as the batch shrinks, which is
    where the interpreter, tokenizer and vLLM ``ModelConfig`` are most of an
    actor's footprint. Two batch sizes are compared because a single one cannot
    distinguish a fixed term from a proportional one.
    """
    wide = VllmStageMemory.for_decoded_media(media_bytes_per_row=11 * 1024 * 1024, batch_size=7)
    narrow = VllmStageMemory.for_decoded_media(media_bytes_per_row=11 * 1024 * 1024, batch_size=1)

    # Six rows fewer, at 11 MiB each, over 2 batches in flight x 3 copies decoded.
    assert wide.preparation - narrow.preparation == 6 * 11 * 1024 * 1024 * 2 * 3
    # What remains under the smallest possible batch is the resident cost alone.
    assert narrow.preparation - 1 * 11 * 1024 * 1024 * 2 * 3 == 3 * 1024**3


def test_config_rejects_a_scalar_concurrency(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """The pool is always a range, so a bare replica count is not a valid shape.

    A fixed-size pool is expressed as equal bounds. Accepting a scalar too would
    give one concept two spellings, and every reader of the field would have to
    handle both. The zero-replica case is covered by the range tests.
    """
    with pytest.raises(TypeError, match="concurrency"):
        make_config(concurrency=1)


def test_config_rejects_non_positive_batch_size(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """A zero-row batch would hand the engine nothing."""
    with pytest.raises(ValueError, match="batch_size"):
        make_config(batch_size=0)


def test_config_accepts_an_autoscaling_replica_range(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """A run that starts on partial capacity must still be able to use more when it arrives."""
    assert make_config(concurrency=(1, 4)).concurrency == (1, 4)


def test_config_rejects_an_inverted_replica_range(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """A ceiling below the initial size would ask Ray for a pool it may not hold.

    Both bounds are individually valid here, so only the ordering rule can
    produce this refusal.
    """
    with pytest.raises(ValueError, match="initial <= ceiling"):
        make_config(concurrency=(4, 1))


def test_config_rejects_a_replica_range_of_the_wrong_arity(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """A 3-tuple is not a range; accepting it would silently ignore an element."""
    with pytest.raises(TypeError, match="2-tuple"):
        make_config(concurrency=(1, 2, 3))


@pytest.mark.parametrize("invalid_member", [1.0, True])
def test_config_rejects_non_integer_replica_range_members(
    make_config: Callable[..., VllmProcessorConfig],
    invalid_member: object,
) -> None:
    """Replica range members must be actual integers, not numeric substitutes."""
    with pytest.raises(TypeError, match="concurrency"):
        make_config(concurrency=(invalid_member, 4))


def test_config_rejects_a_zero_initial_replica_count_in_a_range(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """A pool starting at zero replicas never makes the first request that would grow it."""
    with pytest.raises(ValueError, match="initial replica count"):
        make_config(concurrency=(0, 4))


@pytest.mark.parametrize("invalid_model", ["", " \t\n"])
def test_config_rejects_blank_model(
    make_config: Callable[..., VllmProcessorConfig],
    invalid_model: str,
) -> None:
    """A model source needs at least one non-whitespace character."""
    with pytest.raises(ValueError, match="model"):
        make_config(model=invalid_model)


def test_config_refuses_to_infer_whether_media_preparation_is_needed() -> None:
    """Omitting the media-preparation choice fails at construction, not at inference.

    A caller who leaves it out would otherwise inherit "off" and get an engine
    request carrying vision placeholders with no media, which nothing rejects.
    """
    with pytest.raises(TypeError, match="prepare_multimodal"):
        VllmProcessorConfig(model="stub/model", max_model_len=4096)  # type: ignore[call-arg]


def test_config_rejects_engine_kwargs_shadowing_a_typed_field(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """Two sources of truth for one engine argument must fail at construction."""
    with pytest.raises(ValueError, match="max_model_len"):
        make_config(engine_kwargs={"max_model_len": 8192})


def test_config_rejects_engine_side_data_parallelism(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """Ray Data owns replication, so the engine must not fan out as well."""
    with pytest.raises(ValueError, match="data_parallel_size"):
        make_config(engine_kwargs={"data_parallel_size": 2})


def test_config_rejects_openai_format_without_media_preparation(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """Reject a non-default format when there is no preparation stage to consume it."""
    with pytest.raises(ValueError, match=r"prepare_multimodal_content_format.*prepare_multimodal=True"):
        make_config(prepare_multimodal=False, prepare_multimodal_content_format="openai")


def test_config_rejects_overrides_without_media_preparation(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """Preparation overrides must not be silently discarded when their stage is disabled."""
    with pytest.raises(ValueError, match=r"prepare_model_config_kwargs.*prepare_multimodal=True"):
        make_config(
            prepare_multimodal=False,
            prepare_model_config_kwargs={"hf_overrides": {"architectures": ["Cosmos3ForConditionalGeneration"]}},
        )


def test_config_accepts_empty_overrides_without_media_preparation(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """An explicitly empty override mapping remains valid for text-only processing."""
    config = make_config(prepare_multimodal=False, prepare_model_config_kwargs={})
    assert config.prepare_model_config_kwargs == {}


@pytest.mark.parametrize("shared_key", ["model", "max_model_len", "media_io_kwargs"])
def test_config_rejects_conflicting_preparation_model_settings(
    make_config: Callable[..., VllmProcessorConfig], shared_key: str
) -> None:
    """Preparation and inference must agree on shared model settings."""
    with pytest.raises(ValueError, match="must not override shared model settings"):
        make_config(
            prepare_multimodal=True,
            stage_memory=_MEDIA_STAGE_MEMORY,
            prepare_model_config_kwargs={shared_key: "conflict"},
        )


def test_config_survives_a_pickle_round_trip(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """The config crosses a Ray boundary, so it must pickle unchanged."""
    config = make_config(concurrency=(3, 3), engine_kwargs={"gpu_memory_utilization": 0.85})
    assert pickle.loads(pickle.dumps(config)) == config  # noqa: S301 -- round-tripping our own value


def test_config_deep_copies_caller_supplied_engine_kwargs(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """Keep later nested caller mutation out of the stored engine config."""
    caller_kwargs: dict[str, Any] = {"media_io_kwargs": {"video": {"num_frames": 32}}}
    config = make_config(engine_kwargs=caller_kwargs)
    caller_kwargs["media_io_kwargs"]["video"]["num_frames"] = 8
    assert config.engine_kwargs["media_io_kwargs"]["video"]["num_frames"] == 32


def test_config_deep_copies_caller_supplied_runtime_env(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """Keep later nested caller mutation out of the stored runtime environment."""
    caller_runtime_env: dict[str, Any] = {"env_vars": {"MODEL_REVISION": "pinned"}}
    config = make_config(runtime_env=caller_runtime_env)
    caller_runtime_env["env_vars"]["MODEL_REVISION"] = "changed"
    assert config.runtime_env == {"env_vars": {"MODEL_REVISION": "pinned"}}


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("engine_kwargs", [("gpu_memory_utilization", 0.8)]),
        ("runtime_env", [("env_vars", {"MODEL_REVISION": "pinned"})]),
    ],
)
def test_config_rejects_non_mapping_inputs_before_copying(
    make_config: Callable[..., VllmProcessorConfig],
    field_name: str,
    invalid_value: object,
) -> None:
    """Iterable pairs are not mappings even though ``dict`` can consume them."""
    with pytest.raises(TypeError, match=field_name):
        make_config(**{field_name: invalid_value})


@pytest.mark.parametrize(
    ("field_name", "mapping"),
    [
        ("engine_kwargs", collections.UserDict({"gpu_memory_utilization": 0.8})),
        ("runtime_env", collections.UserDict({"env_vars": {"MODEL_REVISION": "pinned"}})),
    ],
)
def test_config_accepts_mapping_inputs_and_stores_plain_dicts(
    make_config: Callable[..., VllmProcessorConfig],
    field_name: str,
    mapping: collections.UserDict[str, Any],
) -> None:
    """Retain the mapping input contract while taking ownership as a dict."""
    stored = getattr(make_config(**{field_name: mapping}), field_name)
    assert stored == dict(mapping)
    assert type(stored) is dict


def test_the_transform_hands_the_processor_a_copy_of_the_runtime_env(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """A processor that mutates the runtime env cannot reach back into the config."""
    captured: list[dict[str, Any]] = []

    def capture_engine_config(**kwargs: Any) -> dict[str, Any]:  # noqa: ANN401 - mirrors pydantic kwargs
        captured.append(kwargs)
        return kwargs

    fake_llm = types.ModuleType("ray.data.llm")
    fake_llm.PrepareMultimodalStageConfig = _unasserted_stage_config
    fake_llm.ChatTemplateStageConfig = _unasserted_stage_config
    fake_llm.TokenizerStageConfig = _unasserted_stage_config
    fake_llm.vLLMEngineProcessorConfig = capture_engine_config
    fake_llm.build_processor = lambda _config, **_kwargs: _StubProcessor(
        {"vLLMEngineStage": _StubStage({"concurrency": 1})}
    )
    monkeypatch.setitem(sys.modules, "ray.data.llm", fake_llm)

    config = make_config(runtime_env={"env_vars": {"MODEL_REVISION": "pinned"}})
    build_vllm_transform(config, preprocess=lambda row: row, postprocess=lambda row: row)

    captured[0]["runtime_env"]["env_vars"]["MODEL_REVISION"] = "mutated"
    assert config.runtime_env == {"env_vars": {"MODEL_REVISION": "pinned"}}


def test_config_engine_kwargs_payload_is_deeply_fresh_on_every_call(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """Keep nested consumer mutation out of the config and sibling payloads."""
    config = make_config(engine_kwargs={"media_io_kwargs": {"video": {"num_frames": 32}}})
    first = config.engine_kwargs_payload()
    second = config.engine_kwargs_payload()

    first["media_io_kwargs"]["video"]["num_frames"] = 8
    assert config.engine_kwargs["media_io_kwargs"]["video"]["num_frames"] == 32
    assert second["media_io_kwargs"]["video"]["num_frames"] == 32

    second["media_io_kwargs"]["video"]["num_frames"] = 16
    assert first["media_io_kwargs"]["video"]["num_frames"] == 8
    assert config.engine_kwargs_payload()["media_io_kwargs"]["video"]["num_frames"] == 32


def _unasserted_stage_config(**kwargs: Any) -> dict[str, Any]:  # noqa: ANN401 - mirrors pydantic kwargs
    """Stand in for a stage config these tests do not assert on.

    The chat-template and tokenizer stage configs are constructed on every
    build, so a stub module must supply something callable for them even when
    the test under way only cares about the engine config.
    """
    return kwargs


def test_config_engine_kwargs_payload_carries_the_typed_engine_fields(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """Typed fields reach the engine through the payload, not a second channel."""
    payload = make_config(
        max_model_len=2048,
        tensor_parallel_size=2,
        pipeline_parallel_size=3,
    ).engine_kwargs_payload()
    assert payload["max_model_len"] == 2048
    assert payload["tensor_parallel_size"] == 2
    assert payload["pipeline_parallel_size"] == 3


@pytest.mark.parametrize("content_format", ["string", "openai"])
def test_repeated_builds_give_preparation_and_engine_independent_media_kwargs(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., VllmProcessorConfig],
    content_format: str,
) -> None:
    """Give every build and consumer independent nested media kwargs."""

    @attrs.define
    class CapturedPreparationConfig:
        """Capture the preparation-stage model configuration."""

        enabled: bool
        model_config_kwargs: dict[str, Any]
        chat_template_content_format: str
        memory: float | None = None
        concurrency: tuple[int, int] | None = None

    captured_engine_configs: list[dict[str, Any]] = []

    def capture_engine_config(**kwargs: Any) -> dict[str, Any]:  # noqa: ANN401 - mirrors pydantic kwargs
        captured_engine_configs.append(kwargs)
        return kwargs

    def build_processor(
        _config: dict[str, Any],
        **_kwargs: Any,  # noqa: ANN401 - mirrors the external builder
    ) -> _StubProcessor:
        return _StubProcessor({"vLLMEngineStage": _StubStage({"concurrency": 1})})

    fake_llm = types.ModuleType("ray.data.llm")
    fake_llm.PrepareMultimodalStageConfig = CapturedPreparationConfig
    fake_llm.ChatTemplateStageConfig = _unasserted_stage_config
    fake_llm.TokenizerStageConfig = _unasserted_stage_config
    fake_llm.vLLMEngineProcessorConfig = capture_engine_config
    fake_llm.build_processor = build_processor
    monkeypatch.setitem(sys.modules, "ray.data.llm", fake_llm)

    config = make_config(
        prepare_multimodal=True,
        prepare_multimodal_content_format=content_format,
        stage_memory=_MEDIA_STAGE_MEMORY,
        engine_kwargs={"media_io_kwargs": {"video": {"num_frames": 32}}},
    )
    build_vllm_transform(
        config,
        preprocess=lambda row: row,
        postprocess=lambda row: row,
    )

    first_engine_config = captured_engine_configs[0]
    assert first_engine_config["prepare_multimodal_stage"].chat_template_content_format == content_format
    first_preparation_config = first_engine_config["prepare_multimodal_stage"].model_config_kwargs
    first_engine_media_kwargs = first_engine_config["engine_kwargs"]["media_io_kwargs"]
    first_preparation_media_kwargs = first_preparation_config["media_io_kwargs"]

    first_engine_media_kwargs["video"]["num_frames"] = 8
    assert first_preparation_media_kwargs["video"]["num_frames"] == 32

    first_preparation_media_kwargs["video"]["num_frames"] = 16
    assert first_engine_media_kwargs["video"]["num_frames"] == 8

    build_vllm_transform(
        config,
        preprocess=lambda row: row,
        postprocess=lambda row: row,
    )

    second_engine_config = captured_engine_configs[1]
    second_preparation_config = second_engine_config["prepare_multimodal_stage"].model_config_kwargs
    assert config.engine_kwargs["media_io_kwargs"]["video"]["num_frames"] == 32
    assert second_engine_config["engine_kwargs"]["media_io_kwargs"]["video"]["num_frames"] == 32
    assert second_preparation_config["media_io_kwargs"]["video"]["num_frames"] == 32


def test_build_propagates_vllm_model_compatibility_errors(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """Preserve the engine's native incompatibility diagnostic."""

    def incompatible_config(**_kwargs: Any) -> None:  # noqa: ANN401 - mirrors pydantic kwargs
        msg = "registered artifact is incompatible with this vLLM engine"
        raise RuntimeError(msg)

    fake_llm = types.ModuleType("ray.data.llm")
    fake_llm.PrepareMultimodalStageConfig = object
    fake_llm.ChatTemplateStageConfig = _unasserted_stage_config
    fake_llm.TokenizerStageConfig = _unasserted_stage_config
    fake_llm.vLLMEngineProcessorConfig = incompatible_config
    fake_llm.build_processor = pytest.fail
    monkeypatch.setitem(sys.modules, "ray.data.llm", fake_llm)

    with pytest.raises(RuntimeError, match="registered artifact is incompatible"):
        build_vllm_transform(
            make_config(),
            preprocess=lambda row: row,
            postprocess=lambda row: row,
        )


def test_build_hands_the_replica_range_to_the_engine_pool_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """Both bounds reach Ray Data as given, so element 0 is the pool's floor.

    Two layers describe this one pair - the caller that derives it from the GPUs
    it can see, and this facade that reports the floor as a reservation - and
    both accounts are only true if the range arrives unrewritten. A build that
    lowered the lower bound to let the pool ramp, or raised it to fill a
    cluster, would leave each layer stating a GPU count the other does not hold.
    """
    captured: list[dict[str, Any]] = []

    def capture_engine_config(**kwargs: Any) -> dict[str, Any]:  # noqa: ANN401 - mirrors pydantic kwargs
        captured.append(kwargs)
        return kwargs

    fake_llm = types.ModuleType("ray.data.llm")
    fake_llm.PrepareMultimodalStageConfig = object
    fake_llm.ChatTemplateStageConfig = _unasserted_stage_config
    fake_llm.TokenizerStageConfig = _unasserted_stage_config
    fake_llm.vLLMEngineProcessorConfig = capture_engine_config
    fake_llm.build_processor = lambda _config, **_kwargs: _StubProcessor(
        {"vLLMEngineStage": _StubStage({"concurrency": 1})}
    )
    monkeypatch.setitem(sys.modules, "ray.data.llm", fake_llm)

    build_vllm_transform(
        # Distinct from each other and from the (1, 1) config default, so neither
        # bound can be satisfied by the default nor by the other's value.
        make_config(concurrency=(3, 7)),
        preprocess=lambda row: row,
        postprocess=lambda row: row,
    )

    assert captured[0]["concurrency"] == (3, 7)


@pytest.mark.parametrize("cpu_range", [None, (1, 7)], ids=["inherit", "independent"])
def test_cpu_stage_concurrency_can_differ_from_the_engine(
    monkeypatch: pytest.MonkeyPatch,
    make_config: Callable[..., VllmProcessorConfig],
    cpu_range: tuple[int, int] | None,
) -> None:
    """A CPU floor overrides every media-carrying stage without changing the GPU floor."""
    captured: list[SimpleNamespace] = []

    def capture(config: SimpleNamespace, **_hooks: Any) -> _StubProcessor:  # noqa: ANN401 -- external builder hooks
        captured.append(config)
        return _StubProcessor({"vLLMEngineStage": _StubStage({"concurrency": 1})})

    fake_llm = types.ModuleType("ray.data.llm")
    fake_llm.PrepareMultimodalStageConfig = SimpleNamespace
    fake_llm.ChatTemplateStageConfig = SimpleNamespace
    fake_llm.TokenizerStageConfig = SimpleNamespace
    fake_llm.vLLMEngineProcessorConfig = SimpleNamespace
    fake_llm.build_processor = capture
    monkeypatch.setitem(sys.modules, "ray.data.llm", fake_llm)
    build_vllm_transform(
        make_config(
            concurrency=(4, 8),
            cpu_stage_concurrency=cpu_range,
            prepare_multimodal=True,
            stage_memory=_MEDIA_STAGE_MEMORY,
        ),
        preprocess=lambda row: row,
        postprocess=lambda row: row,
    )

    (config,) = captured
    assert config.concurrency == (4, 8)
    assert config.prepare_multimodal_stage.concurrency == cpu_range
    assert config.chat_template_stage.concurrency == cpu_range
    assert config.tokenize_stage.concurrency == cpu_range


@pytest.mark.parametrize(
    ("concurrency", "rows", "available_gpus", "gpus_per_replica", "expected"),
    [
        ("auto", 64_000, 8.0, 1, (8, 2_000)),  # Start on the free GPUs; grow toward one replica per batch.
        ("auto", 64_000, 0.0, 1, (1, 2_000)),  # A cluster still starting reads near zero GPUs.
        ("auto", 64, 8.0, 1, (2, 2)),  # A small run starts only the replicas it has batches for.
        ("auto", 0, 8.0, 1, (1, 1)),  # Never a pool of zero.
        ("auto", 64_000, 8.0, 2, (4, 2_000)),  # Each replica takes TP x PP GPUs.
        ("auto", 64_000, 7.5, 2, (3, 2_000)),  # A partial replica's GPUs do not count.
        (3, 64_000, 8.0, 1, (3, 3)),  # A configured cap bounds both ends.
    ],
)
def test_replica_range_starts_on_free_gpus_and_caps_at_the_work(
    concurrency: int | str,
    rows: int,
    available_gpus: float,
    gpus_per_replica: int,
    expected: tuple[int, int],
) -> None:
    """The ceiling comes from the work and the floor from the GPUs free when the plan is built."""
    assert (
        replica_range(
            concurrency,  # type: ignore[arg-type]
            rows=rows,
            batch_size=32,
            gpus_per_replica=gpus_per_replica,
            available_gpus=available_gpus,
        )
        == expected
    )


def test_replica_range_is_a_valid_processor_concurrency(make_config: Callable[..., VllmProcessorConfig]) -> None:
    """The range feeds VllmProcessorConfig unchanged, including when the work is smaller than the GPUs."""
    concurrency = replica_range("auto", rows=1, batch_size=32, gpus_per_replica=1, available_gpus=64.0)

    assert make_config(concurrency=concurrency).concurrency == (1, 1)


@pytest.mark.parametrize(
    ("concurrency", "gpus_per_replica", "error", "message"),
    [
        (0, 1, ValueError, "concurrency must be a positive actor count or auto"),
        ("auto", 0, ValueError, "gpus_per_replica must be at least 1"),
        ("auto", 1.5, TypeError, "gpus_per_replica must be an int"),
    ],
)
def test_replica_range_rejects_invalid_inputs(
    concurrency: object, gpus_per_replica: object, error: type[Exception], message: str
) -> None:
    """A pool of zero, or a fractional replica width, would stall the plan or misplace replicas."""
    with pytest.raises(error, match=message):
        replica_range(
            concurrency,  # type: ignore[arg-type]
            rows=64,
            batch_size=32,
            gpus_per_replica=gpus_per_replica,  # type: ignore[arg-type]
            available_gpus=8.0,
        )


@pytest.mark.parametrize(
    ("concurrency", "rows", "available_gpus", "gpus_per_replica", "max_gpus", "expected"),
    [
        ("auto", 64_000, 8.0, 1, 4.0, (4, 4)),  # Budget caps both floor and ceiling on an 8-GPU node.
        ("auto", 64_000, 2.0, 1, 6.0, (2, 6)),  # Late-joining workers grow from live GPUs up to max_gpus.
        ("auto", 64_000, 0.0, 1, 6.0, (1, 6)),  # No workers registered yet: floor 1, ceiling from budget.
        ("auto", None, 8.0, 1, 4.0, (4, 4)),  # Unknown 1-to-N fan-out bounded by max_gpus.
        ("auto", None, 8.0, 2, 6.0, (3, 3)),  # Multi-GPU replica width divides max_gpus cleanly.
        (2, None, 8.0, 1, 4.0, (2, 2)),  # Explicit concurrency tighter than max_gpus.
        (5, None, 2.0, 1, None, (2, 5)),  # Unknown fan-out bounded by concurrency without max_gpus.
        ("auto", 32, 8.0, 1, 4.0, (1, 1)),  # Work still bounds a small run below max_gpus.
        ("auto", None, 1.0, 1, 2.0, (1, 2)),  # Stage startup availability keeps floor below oversubscribed max_gpus.
    ],
)
def test_replica_range_respects_gpu_budget_and_unknown_fanout(
    concurrency: int | str,
    rows: int | None,
    available_gpus: float,
    gpus_per_replica: int,
    max_gpus: float | None,
    expected: tuple[int, int],
) -> None:
    """Shared multi-GPU plans bound vLLM's floor and ceiling without starving upstream stages."""
    assert (
        replica_range(
            concurrency,  # type: ignore[arg-type]
            rows=rows,
            batch_size=32,
            gpus_per_replica=gpus_per_replica,
            available_gpus=available_gpus,
            max_gpus=max_gpus,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("concurrency", "rows", "available_gpus", "gpus_per_replica", "max_gpus", "error", "message"),
    [
        ("auto", None, 8.0, 1, None, ValueError, "rows=None requires an integer concurrency or max_gpus bound"),
        ("auto", 64, 8.0, 2, 1.0, ValueError, "max_gpus .* is smaller than gpus_per_actor"),
        ("auto", 64, -1.0, 1, None, ValueError, "available_gpus must be a non-negative finite number"),
        ("auto", 64, float("inf"), 1, None, ValueError, "available_gpus must be a non-negative finite number"),
        ("auto", 64, float("nan"), 1, None, ValueError, "available_gpus must be a non-negative finite number"),
        ("auto", 64, True, 1, None, TypeError, "available_gpus must be a non-negative finite number"),
    ],
)
def test_replica_range_rejects_invalid_budget_inputs(
    concurrency: object,
    rows: object,
    available_gpus: object,
    gpus_per_replica: int,
    max_gpus: object,
    error: type[Exception],
    message: str,
) -> None:
    """Unbounded unknown fan-out, undersized GPU budgets, and non-finite GPU counts fail fast."""
    with pytest.raises(error, match=message):
        replica_range(
            concurrency,  # type: ignore[arg-type]
            rows=rows,  # type: ignore[arg-type]
            batch_size=32,
            gpus_per_replica=gpus_per_replica,
            available_gpus=available_gpus,  # type: ignore[arg-type]
            max_gpus=max_gpus,  # type: ignore[arg-type]
        )


class _ReplayStage:
    """Stage description shaped like the pinned ``StatefulStage``."""

    def __init__(self, fn: object, **map_batches_kwargs: Any) -> None:  # noqa: ANN401 -- arbitrary stage knobs
        self.fn = fn
        self.map_batches_kwargs = map_batches_kwargs

    def get_dataset_map_batches_kwargs(self, batch_size: int, data_column: str) -> dict[str, Any]:
        """Combine the stage's knobs with the processor's batch size, as the pinned stage does."""
        return {
            **self.map_batches_kwargs,
            "batch_size": batch_size,
            "fn_constructor_kwargs": {"data_column": data_column},
        }


class _ReplayProcessor:
    """Duck-typed processor that both Ray's ``Processor.__call__`` and the replay accept."""

    DATA_COLUMN = "__data"

    def __init__(
        self,
        stages: dict[str, _ReplayStage],
        *,
        batch_size: int,
        preprocess: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        postprocess: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.stages = stages
        self.config = SimpleNamespace(batch_size=batch_size)
        self.preprocess = preprocess
        self.postprocess = postprocess
        self.preprocess_map_kwargs: dict[str, Any] = {"num_cpus": 0.5}
        self.postprocess_map_kwargs: dict[str, Any] = {"num_cpus": 0.25}

    def list_stage_names(self) -> list[str]:
        """Return the stage names in execution order."""
        return list(self.stages)

    def get_stage_by_name(self, name: str) -> _ReplayStage:
        """Return one stage by name."""
        return self.stages[name]


class _RecordingPlan:
    """Dataset stand-in recording every plan-building call, in order."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def __getattr__(self, name: str) -> Callable[..., "_RecordingPlan"]:
        def record(*args: Any, **kwargs: Any) -> "_RecordingPlan":  # noqa: ANN401 -- records any plan call
            self.calls.append((name, args, kwargs))
            return self

        return record


def test_exact_batches_replay_rays_processor_call_with_one_repartition() -> None:
    """The replay must stay the pinned ``Processor.__call__`` plus one strict repartition.

    Compared against Ray's own method rather than a hand-written expectation, so
    a Ray upgrade that changes how the processor builds its plan -- as 2.60 did
    by moving to ``map_batches_internal`` -- fails here instead of leaving the
    exact-batch recipes on a different code path from every other processor. The
    stage kwargs carry remote arguments such as ``max_concurrency``, which the
    public ``map_batches`` would route through its deprecated path.
    """
    engine_fn = object()
    processor = _ReplayProcessor(
        {
            "ChatTemplateStage": _ReplayStage(object(), compute=ActorPoolStrategy(size=1), num_cpus=1),
            "vLLMEngineStage": _ReplayStage(engine_fn, compute=ActorPoolStrategy(size=1), max_concurrency=8),
            "DetokenizeStage": _ReplayStage(object(), compute=ActorPoolStrategy(size=1)),
        },
        batch_size=32,
        preprocess=lambda row: row,
        postprocess=lambda row: row,
    )
    rays_plan = _RecordingPlan()
    Processor.__call__(cast("Any", processor), cast("Any", rays_plan))
    replay_plan = _RecordingPlan()
    engine._ExactVLLMBatchProcessor(processor)(cast("Any", replay_plan))

    engine_call = next(index for index, call in enumerate(rays_plan.calls) if call[1][:1] == (engine_fn,))
    repartition = ("repartition", (), {"target_num_rows_per_block": 32, "strict": True})
    assert replay_plan.calls == [*rays_plan.calls[:engine_call], repartition, *rays_plan.calls[engine_call:]]


def test_exact_batches_require_exactly_one_engine_stage() -> None:
    """A stage layout this replay does not recognize must fail at build, not reorder silently."""
    processor = _ReplayProcessor({"ChatTemplateStage": _ReplayStage(object())}, batch_size=32)

    with pytest.raises(ValueError, match="Expected exactly one vLLMEngineStage"):
        engine._ExactVLLMBatchProcessor(processor)


class _ObserveBatchSize:
    """Engine-stage stand-in that tags each row with the size of the batch it arrived in."""

    def __init__(self, *, data_column: str) -> None:
        del data_column

    def __call__(self, batch: pa.Table) -> pa.Table:
        """Append the observed batch size to every row."""
        return batch.append_column("observed_batch_size", pa.array([batch.num_rows] * batch.num_rows, type=pa.int64()))


@pytest.mark.integration
def test_exact_batches_reach_the_engine_stage_whole_from_uneven_blocks(ray_local: None) -> None:
    """Uneven input blocks reach the engine as exact batches, with only the final one short.

    Without the repartition, Ray's rebundler hands this input to the engine as
    32 + 13 and 32 + 8: it closes a bundle once the blocks reach the batch size,
    and each bundle's tail becomes a short call of its own.
    """
    del ray_local
    processor = _ReplayProcessor(
        {
            "vLLMEngineStage": _ReplayStage(
                _ObserveBatchSize,
                compute=ActorPoolStrategy(size=1),
                batch_format="pyarrow",
                num_cpus=1,
            )
        },
        batch_size=32,
    )
    blocks = [
        pa.table({"row": list(range(start, start + rows))}) for start, rows in ((0, 5), (5, 40), (45, 7), (52, 33))
    ]

    rows = engine._ExactVLLMBatchProcessor(processor)(ray.data.from_arrow(blocks)).take_all()

    assert collections.Counter(row["observed_batch_size"] for row in rows) == {32: 64, 21: 21}
