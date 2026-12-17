# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for what ``build_vllm_transform`` hands the pinned processor builder.

Every mechanism covered here is silent when it breaks: a media-preparation
stage that is off produces text describing nothing, an engine failure that is
swallowed publishes a dead engine's output as ordinary rows, and media
arguments that reach only the engine let the stage decode something else. None
of them raises, so only an assertion on the objects handed to
``ray.data.llm`` can tell a correct wiring from a plausible one.

``build_processor`` calls ``ray.init`` and downloads tokenizer files, so a
real processor cannot be built without a cluster and a network. The seam used
here is the deferred ``from ray.data.llm import ...`` inside the function: a
stub module standing in for it records the config objects it is handed, and
the assertions read what was recorded.
"""

import sys
import types
from collections.abc import Callable
from typing import Any

import attrs
import pytest
import ray
from ray.data import ActorPoolStrategy
from ray.data._internal.execution.operators.map_operator import get_safe_default_logical_memory
from ray.util.placement_group import _valid_resource_shape

from cosmos_curator.next.inference.vllm import (
    VllmProcessorConfig,
    VllmStageMemory,
    build_vllm_transform,
)

# Any valid pair, for tests about something other than the reservation figures.
_MEDIA_STAGE_MEMORY = VllmStageMemory(preparation=8192, forwarding=4096)
# The request Ray Data gives the engine actor on the Ray executor: the processor sets
# no GPU on the actor, and the runtime's default logical memory covers its CPU.
_ENGINE_ACTOR_REQUEST = {"CPU": 1, "GPU": 0, "memory": get_safe_default_logical_memory({"num_cpus": 1})}


@attrs.define
class _StubStage:
    """Stage that accepts a kwargs assignment, like the pinned pydantic stage."""

    map_batches_kwargs: dict[str, Any]


@attrs.define
class _StubProcessor:
    """Minimal stand-in exposing the processor's two stage accessors."""

    stages: dict[str, _StubStage]

    def list_stage_names(self) -> list[str]:
        """Return the stage names in insertion order."""
        return list(self.stages)

    def get_stage_by_name(self, name: str) -> _StubStage:
        """Return one stage by name."""
        return self.stages[name]


@attrs.define
class _RecordedPrepareMultimodalConfig:
    """Stand-in for the pinned media-preparation stage config.

    Mirrors only the fields this layer sets; the real class carries more.
    """

    enabled: bool
    model_config_kwargs: dict[str, Any]
    chat_template_content_format: str
    memory: float | None = None
    concurrency: tuple[int, int] | None = None


@attrs.define
class _RecordedCarryingStageConfig:
    """Stand in for a media-carrying processor stage config.

    The chat-template stage also receives template kwargs; the tokenizer leaves
    them unset.
    """

    enabled: bool
    memory: float | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    concurrency: tuple[int, int] | None = None


@attrs.define
class _RecordedEngineConfig:
    """Stand-in for the pinned engine config, keeping its keyword arguments."""

    kwargs: dict[str, Any]


@attrs.define
class _RecordedBuild:
    """Everything one ``build_vllm_transform`` call handed to the stub module.

    Attributes:
        engine_config: Keyword arguments the engine config was constructed with.
        processor: The stub processor the builder returned, after the function
            finished with it, so its stage kwargs show any changes the builder made.

    """

    engine_config: _RecordedEngineConfig
    processor: _StubProcessor


TransformBuilder = Callable[[VllmProcessorConfig], _RecordedBuild]


def _passthrough(row: dict[str, Any]) -> dict[str, Any]:
    """Return the row unchanged; the hooks' behavior is not under test here."""
    return row


def _actor_backed_stages(runtime_env: dict[str, Any] | None) -> dict[str, _StubStage]:
    """Return two actor-backed stages named after the pinned stage layout.

    Both hold the processor-level runtime environment itself, as the pinned
    builder hands that one mapping to every stage it builds.
    """
    return {
        "PrepareMultimodalStage": _StubStage({"compute": ActorPoolStrategy(size=1), "runtime_env": runtime_env}),
        "vLLMEngineStage": _StubStage({"compute": ActorPoolStrategy(size=1), "runtime_env": runtime_env}),
    }


@pytest.fixture
def build_transform(monkeypatch: pytest.MonkeyPatch) -> TransformBuilder:
    """Return a factory that builds one transform against a stub ``ray.data.llm``.

    The stub is installed in ``sys.modules`` rather than patched onto the real
    module so nothing imports ``transformers`` or attempts ``vllm``, keeping
    the test on ordinary CPU CI. No cluster runs either, so the runtime context
    reports a fixed driver cluster address.
    """
    monkeypatch.setattr(ray, "get_runtime_context", lambda: types.SimpleNamespace(gcs_address="driver:6379"))

    def _build(config: VllmProcessorConfig) -> _RecordedBuild:
        recorded_engine_config: list[_RecordedEngineConfig] = []
        recorded_processor: list[_StubProcessor] = []

        def _engine_config(**kwargs: Any) -> _RecordedEngineConfig:  # noqa: ANN401 -- records whatever it is handed
            engine_config = _RecordedEngineConfig(kwargs=kwargs)
            recorded_engine_config.append(engine_config)
            return engine_config

        def _build_processor(
            engine_config: _RecordedEngineConfig,
            *,
            preprocess: Callable[[dict[str, Any]], dict[str, Any]],
            postprocess: Callable[[dict[str, Any]], dict[str, Any]],
        ) -> _StubProcessor:
            del preprocess, postprocess
            processor = _StubProcessor(_actor_backed_stages(engine_config.kwargs.get("runtime_env")))
            recorded_processor.append(processor)
            return processor

        module = types.ModuleType("ray.data.llm")
        module.PrepareMultimodalStageConfig = _RecordedPrepareMultimodalConfig  # type: ignore[attr-defined]
        module.ChatTemplateStageConfig = _RecordedCarryingStageConfig  # type: ignore[attr-defined]
        module.TokenizerStageConfig = _RecordedCarryingStageConfig  # type: ignore[attr-defined]
        module.vLLMEngineProcessorConfig = _engine_config  # type: ignore[attr-defined]
        module.build_processor = _build_processor  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "ray.data.llm", module)

        build_vllm_transform(config, _passthrough, _passthrough)
        return _RecordedBuild(
            engine_config=recorded_engine_config[0],
            processor=recorded_processor[0],
        )

    return _build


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


def test_transform_enables_the_media_preparation_stage_when_media_is_requested(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """A config asking for media preparation must reach the processor as enabled.

    The pinned processor treats the stage as off by default and nothing else
    populates the media payload, so a request would arrive as text carrying
    vision placeholder tokens and generate text describing nothing.
    """
    recorded = build_transform(make_config(prepare_multimodal=True, stage_memory=_MEDIA_STAGE_MEMORY))

    stage = recorded.engine_config.kwargs["prepare_multimodal_stage"]
    assert isinstance(stage, _RecordedPrepareMultimodalConfig)
    assert stage.enabled is True


def test_engine_tokenization_skips_only_the_tokenizer_stage(
    make_config: Callable[..., VllmProcessorConfig], build_transform: TransformBuilder
) -> None:
    """Pass rendered text and decoded media, not messages or a text-only request, to the engine."""
    config = make_config(prepare_multimodal=True, stage_memory=_MEDIA_STAGE_MEMORY, tokenize_in_engine=True)
    stages = build_transform(config).engine_config.kwargs
    assert stages["prepare_multimodal_stage"].enabled
    assert stages["chat_template_stage"].enabled
    assert stages["tokenize_stage"] is False


def test_transform_leaves_the_media_preparation_stage_off_for_text_only_rows(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """A text-only config must not pay for a media-preparation stage."""
    recorded = build_transform(make_config(prepare_multimodal=False))

    assert recorded.engine_config.kwargs["prepare_multimodal_stage"] is False


def test_transform_copies_media_io_kwargs_into_the_preparation_stage_config(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """The preparation stage must be built from the engine's own media arguments.

    It constructs its own model config, so an uncopied argument lets it decode
    media the engine was not configured for, with neither side wrong alone.

    Asserted as the WHOLE mapping rather than one key, so a stage argument added
    here without a test cannot arrive unnoticed. The context length is the
    other member today, and the test below is the one that pins its value.
    """
    media_io_kwargs = {"video": {"num_frames": 8}}
    recorded = build_transform(
        make_config(
            prepare_multimodal=True,
            stage_memory=_MEDIA_STAGE_MEMORY,
            engine_kwargs={"media_io_kwargs": media_io_kwargs},
        ),
    )

    stage = recorded.engine_config.kwargs["prepare_multimodal_stage"]
    assert stage.model_config_kwargs == {"media_io_kwargs": media_io_kwargs, "max_model_len": 4096}


def test_the_preparation_stage_is_built_with_the_engines_own_context_length(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """The preparation stage must budget against the window the engine admits.

    Left unpassed, the stage builds its ModelConfig on the checkpoint's native
    maximum instead, and the two halves of one request size for different
    windows while only the engine's limit is ever enforced. Nothing raises: the
    disagreement is visible solely as the stage logging a context length the
    engine never uses.

    The configured value is not a power of two and matches no default on the
    path -- neither this fixture's 4096, nor the recipe's shipped 32768, nor the
    262144 a Qwen3-VL checkpoint reports -- so a build that hardcoded any of
    them, or read the checkpoint instead of the config, cannot satisfy it.
    """
    configured_context = 20_481

    recorded = build_transform(
        make_config(
            prepare_multimodal=True,
            max_model_len=configured_context,
            stage_memory=_MEDIA_STAGE_MEMORY,
        ),
    )

    stage = recorded.engine_config.kwargs["prepare_multimodal_stage"]
    assert stage.model_config_kwargs["max_model_len"] == configured_context
    # The engine half of the same number, so the test fails if the two are ever
    # sourced separately -- agreeing is the entire point of passing it.
    assert recorded.engine_config.kwargs["engine_kwargs"]["max_model_len"] == configured_context


def test_transform_pins_an_engine_side_failure_as_fatal_to_the_run(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """Continuing past an engine failure would publish a dead engine's output."""
    recorded = build_transform(make_config())

    assert recorded.engine_config.kwargs["should_continue_on_error"] is False


def test_transform_passes_recipe_chat_template_arguments(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """Model-specific template policy belongs to the caller."""
    recorded = build_transform(make_config(chat_template_kwargs={"enable_thinking": False}))

    stage = recorded.engine_config.kwargs["chat_template_stage"]
    assert stage.chat_template_kwargs == {"enable_thinking": False}


def test_transform_leaves_chat_template_policy_to_the_model_by_default(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """A shared builder must not impose one recipe's thinking policy on another model."""
    recorded = build_transform(make_config())

    assert recorded.engine_config.kwargs["chat_template_stage"].chat_template_kwargs == {}


def test_transform_preserves_model_context_default_when_unset(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """An omitted context limit must reach neither vLLM consumer as a null override."""
    recorded = build_transform(
        make_config(max_model_len=None, prepare_multimodal=True, stage_memory=_MEDIA_STAGE_MEMORY)
    )

    assert "max_model_len" not in recorded.engine_config.kwargs["engine_kwargs"]
    assert "max_model_len" not in recorded.engine_config.kwargs["prepare_multimodal_stage"].model_config_kwargs


def test_transform_copies_model_specific_preparation_and_template_settings(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """Model overrides reach preparation, with no alias back into reusable config."""
    config = make_config(
        prepare_multimodal=True,
        stage_memory=_MEDIA_STAGE_MEMORY,
        prepare_model_config_kwargs={"hf_overrides": {"architectures": ["Cosmos3ForConditionalGeneration"]}},
        chat_template_kwargs={"template_options": {"thinking": False}},
    )
    first = build_transform(config).engine_config.kwargs
    second = build_transform(config).engine_config.kwargs

    first["prepare_multimodal_stage"].model_config_kwargs["hf_overrides"]["architectures"][0] = "mutated"
    first["chat_template_stage"].chat_template_kwargs["template_options"]["thinking"] = True

    assert second["prepare_multimodal_stage"].model_config_kwargs["hf_overrides"] == {
        "architectures": ["Cosmos3ForConditionalGeneration"]
    }
    assert config.prepare_model_config_kwargs["hf_overrides"] == {"architectures": ["Cosmos3ForConditionalGeneration"]}
    assert second["chat_template_stage"].chat_template_kwargs == {"template_options": {"thinking": False}}
    assert config.chat_template_kwargs == {"template_options": {"thinking": False}}


def test_media_reservation_reaches_every_stage_that_carries_the_payload(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """All three stages between decode and the engine must carry the reservation.

    Ray's resolver copies batch_size, concurrency, runtime_env and model_source
    from the processor level but not ``memory``, so a stage this layer forgets
    silently keeps Ray's generic per-actor footprint and is packed as though it
    held a prompt string rather than a batch of decoded video.
    """
    stage_memory = VllmStageMemory(preparation=24 * 1024**3, forwarding=16 * 1024**3)

    kwargs = build_transform(make_config(prepare_multimodal=True, stage_memory=stage_memory)).engine_config.kwargs

    # Asserted per stage rather than against one shared figure: the preparation
    # stage decodes and the other two only carry the result, so a build handing
    # any of them the wrong one of the two is the defect this pins. The carrier
    # guarantees the two figures differ, so a swap cannot pass silently.
    assert kwargs["prepare_multimodal_stage"].memory == 24 * 1024**3
    assert kwargs["chat_template_stage"].memory == 16 * 1024**3
    assert kwargs["tokenize_stage"].memory == 16 * 1024**3


def test_text_only_rows_leave_the_carrying_stages_on_rays_own_footprint(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
) -> None:
    """Without media preparation no stage carries a payload worth reserving for.

    Sits on the other side of the comparison the reservation is keyed on, so an
    implementation that reserved unconditionally would inflate every text-only
    stage and land fewer actors per node for nothing.
    """
    kwargs = build_transform(make_config(prepare_multimodal=False, batch_size=7)).engine_config.kwargs

    assert kwargs["chat_template_stage"].memory is None
    assert kwargs["tokenize_stage"].memory is None


def test_requesting_media_without_stage_memory_is_rejected(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """Media preparation without stage memory would leave the carrying stages unsized.

    The omission has no symptom at build time and no error at runtime; it simply
    packs actors on a text-sized footprint, so construction is the only place it
    can be caught.
    """
    with pytest.raises(ValueError, match="requires stage_memory"):
        make_config(prepare_multimodal=True)


def test_stage_memory_without_media_preparation_is_rejected(
    make_config: Callable[..., VllmProcessorConfig],
) -> None:
    """A reservation no stage can use reads as tuned while reserving nothing."""
    with pytest.raises(ValueError, match="no effect without prepare_multimodal"):
        make_config(prepare_multimodal=False, stage_memory=_MEDIA_STAGE_MEMORY)


def test_a_multi_gpu_replica_group_admits_its_engine_actor(
    make_config: Callable[..., VllmProcessorConfig], build_transform: TransformBuilder
) -> None:
    """Keep one GPU bundle per rank, and fit the engine actor's request into one bundle.

    Above one GPU the default executor starts the engine actor inside the replica's
    placement group, and Ray Core refuses an actor that fits no bundle there, so
    the replica fails before inference.
    """
    config = make_config(tensor_parallel_size=2, pipeline_parallel_size=2)
    group = build_transform(config).engine_config.kwargs.get("placement_group_config")
    # The processor's own per-rank bundles refuse the request, so the fit below
    # is not one that any group of GPU bundles satisfies.
    assert not _valid_resource_shape(_ENGINE_ACTOR_REQUEST, [{"CPU": 1, "GPU": 1}] * 4)
    assert group is not None
    assert [bundle["GPU"] for bundle in group["bundles"]] == [1] * 4
    assert _valid_resource_shape(_ENGINE_ACTOR_REQUEST, group["bundles"])


@pytest.mark.parametrize(
    ("tensor_parallel_size", "engine_kwargs", "expected_fit"),
    [
        (1, {}, None),
        (2, {"distributed_executor_backend": "mp"}, None),
        (1, {"distributed_executor_backend": "ray"}, True),
    ],
    ids=["default-uni", "explicit-mp", "explicit-ray"],
)
def test_a_placement_group_only_for_the_ray_backend(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
    tensor_parallel_size: int,
    engine_kwargs: dict[str, str],
    *,
    expected_fit: bool | None,
) -> None:
    """Supply a group that admits the engine actor only on the Ray executor."""
    config = make_config(tensor_parallel_size=tensor_parallel_size, engine_kwargs=engine_kwargs)
    group = build_transform(config).engine_config.kwargs.get("placement_group_config")
    fit = None if group is None else _valid_resource_shape(_ENGINE_ACTOR_REQUEST, group["bundles"])
    assert fit is expected_fit


def test_the_ray_executor_points_the_engine_core_at_the_drivers_cluster_without_losing_runtime_settings(
    make_config: Callable[..., VllmProcessorConfig], build_transform: TransformBuilder
) -> None:
    """Add the driver's cluster address to the engine stage, keeping the caller's environment and worker executable.

    The engine core joins Ray through this variable; without it the core can start
    its own Ray instance, which does not know the replica's placement group.
    """
    runtime_env = {
        "env_vars": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "MODEL_REVISION": "pinned"},
        "py_executable": "pixi run python",
    }
    config = make_config(engine_kwargs={"distributed_executor_backend": "ray"}, runtime_env=runtime_env)

    engine_stage = build_transform(config).processor.get_stage_by_name("vLLMEngineStage")

    assert engine_stage.map_batches_kwargs["runtime_env"] == {
        "env_vars": {
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "MODEL_REVISION": "pinned",
            "RAY_ADDRESS": ray.get_runtime_context().gcs_address,
        },
        "py_executable": "pixi run python",
    }


def test_the_ray_executor_supplies_only_the_cluster_address_without_a_caller_runtime_env(
    make_config: Callable[..., VllmProcessorConfig], build_transform: TransformBuilder
) -> None:
    """Supply only the address when the engine would otherwise inherit its environment."""
    engine_stage = build_transform(make_config(tensor_parallel_size=2)).processor.get_stage_by_name("vLLMEngineStage")

    assert engine_stage.map_batches_kwargs["runtime_env"] == {
        "env_vars": {"RAY_ADDRESS": ray.get_runtime_context().gcs_address}
    }


def test_the_cluster_address_reaches_only_the_engine_stage(
    make_config: Callable[..., VllmProcessorConfig], build_transform: TransformBuilder
) -> None:
    """Leave the processor-level environment, the CPU stages' copy of it, and the caller's config unchanged.

    The pinned builder hands one runtime environment to every stage, so an edit
    made in place would also reach the CPU stages.
    """
    runtime_env = {"env_vars": {"MODEL_REVISION": "pinned"}}
    config = make_config(tensor_parallel_size=2, runtime_env=runtime_env)

    recorded = build_transform(config)

    assert recorded.engine_config.kwargs["runtime_env"] == runtime_env
    preparation_stage = recorded.processor.get_stage_by_name("PrepareMultimodalStage")
    assert preparation_stage.map_batches_kwargs["runtime_env"] == runtime_env
    assert config.runtime_env == runtime_env


@pytest.mark.parametrize(
    ("tensor_parallel_size", "engine_kwargs"),
    [(1, {}), (2, {"distributed_executor_backend": "mp"})],
    ids=["default-uni", "explicit-mp"],
)
def test_non_ray_executors_keep_the_callers_runtime_env_on_the_engine_stage(
    make_config: Callable[..., VllmProcessorConfig],
    build_transform: TransformBuilder,
    tensor_parallel_size: int,
    engine_kwargs: dict[str, str],
) -> None:
    """Leave the engine stage's environment as given when the engine core does not join the Ray cluster."""
    runtime_env = {"env_vars": {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "MODEL_REVISION": "pinned"}}
    config = make_config(
        tensor_parallel_size=tensor_parallel_size, engine_kwargs=engine_kwargs, runtime_env=runtime_env
    )

    engine_stage = build_transform(config).processor.get_stage_by_name("vLLMEngineStage")

    assert engine_stage.map_batches_kwargs["runtime_env"] == runtime_env
