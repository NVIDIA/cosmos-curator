# Shared vLLM inference

Use `VllmProcessorConfig` and `build_vllm_transform` from
[`vllm.py`](vllm.py) for a recipe's Ray Data vLLM processing step. The builder
owns processor construction, the pinned Ray/vLLM compatibility adapter, the
engine replica range, and optional exact batches at the engine boundary.

Recipes own media fetching, model and prompt semantics, request/result hooks,
checkpoint identity, and publication. The transform is a normal
`Callable[[ray.data.Dataset], ray.data.Dataset]` and returns a lazy processing plan.

## Adoption

Inside a recipe's processing function, configure the transform from its resolved
settings and apply it to the prepared rows:

```python
from cosmos_curator.next.core.ray_autoscaling import configure_model_actor_autoscaling
from cosmos_curator.next.inference.vllm import (
    VllmProcessorConfig,
    VllmStageMemory,
    build_vllm_transform,
    replica_range,
)

configure_model_actor_autoscaling(prepared_rows.context)
processor_config = VllmProcessorConfig(
    model=str(model_dir),
    max_model_len=generation.max_model_len,
    concurrency=replica_range(
        execution.inference_concurrency,
        rows=processing.selected_rows,
        batch_size=execution.inference_batch_size,
        gpus_per_replica=execution.tensor_parallel_size * execution.pipeline_parallel_size,
        available_gpus=float(ray.available_resources().get("GPU", 0.0)),
    ),
    batch_size=execution.inference_batch_size,
    max_concurrent_batches=execution.max_concurrent_batches,
    prepare_multimodal=True,
    stage_memory=VllmStageMemory.for_decoded_media(
        media_bytes_per_row=video.decoded_media_bytes_per_row(source_frame_pixels),
        batch_size=execution.inference_batch_size,
    ),
    chat_template_kwargs=chat_template_kwargs,
    engine_kwargs={"media_io_kwargs": media_io_kwargs},
    runtime_env=runtime_env,
)
infer = build_vllm_transform(
    processor_config,
    preprocess=build_request,
    postprocess=read_generation,
)
generated = infer(prepared_rows)
terminal = generated.map_batches(canonicalize, batch_format="pyarrow")
```

`preprocess` emits Ray LLM request keys such as `messages`, `sampling_params`,
and optional `mm_processor_kwargs`. The successful `postprocess` hook receives
`generated_text`, `num_input_tokens`, and `num_generated_tokens` alongside the
carried input values. Both hooks are ordinary row callables; the builder reports
their cumulative timing periodically.

An upstream item failure can set `__inference_error__` to bypass inference. Ray
also bypasses `postprocess` for those rows, so recipes must preserve their IDs and
produce compatible success/error column sets before final canonicalization.
Engine and preparation failures raise. Processor actor stages keep Ray Data's
unlimited restarts, so replicas come back after worker loss or a fatal engine
error; recipes own the checkpoint boundary that lets a later attempt reuse
completed work.

## Configuration boundaries

- `prepare_multimodal` is required explicitly, including `False` for text-only
  inputs. Media preparation also requires `stage_memory`: a per-actor heap
  reservation for the preparation stage, which decodes the media, and one for
  the chat-template and tokenizer stages, which carry the decoded batch to the
  engine. Derive both from a decoded per-row ceiling with
  `VllmStageMemory.for_decoded_media`, or pass measured figures. Reservations
  guide Ray placement; they are not memory limits.
- `prepare_multimodal_content_format` defaults to `"string"`. Set `"openai"`
  to preserve interleaved content blocks for compatible chat templates;
  this option requires `prepare_multimodal=True`.
- `max_model_len=None` retains the backend's default. A set limit and
  `engine_kwargs.media_io_kwargs` reach both preparation and inference.
  `prepare_model_config_kwargs` supplies additional preparation overrides, such
  as `hf_overrides`. The model, context length, and media IO settings cannot be
  overridden through this second mapping.
- `tokenize_in_engine=True` passes the rendered prompt to vLLM instead of
  forwarding the batch through a separate tokenizer actor. Leave it off unless
  both paths produce equivalent model inputs, including multimodal placeholders.
- `chat_template_kwargs` defaults to an empty mapping. Thinking policy,
  assistant prefills, sampling, and frame policy belong to the recipe/model
  contract. The shared builder imports no recipe defaults.
- Derive `concurrency` as `(floor, ceiling)` with `replica_range`. The ceiling
  takes the tightest bound among batches of `rows`, a configured `concurrency`
  cap, and a `max_gpus` budget. When upstream fan-out makes the row count unknown,
  pass `rows=None` with an integer `concurrency` or a finite `max_gpus` cap.
  The floor starts as many replicas as the stage's `available_gpus` and ceiling
  allow, with a minimum of one. TP and PP determine each replica's GPU count.
  Ray owns replication and the builder rejects engine-side `data_parallel_size`.
- In a shared plan, pass the stage's `GpuStageBudget` from `allocate_gpu_budgets`
  to `caption_rows` as `gpu_budget`. If calling `replica_range` directly, pass both
  `budget.available_gpus` and `budget.max_gpus`. An uncapped stage can receive
  `max_gpus=None` at zero GPUs or with `allow_oversubscribed_max=True`, so it
  still needs an integer `concurrency` when `rows=None`.
- Set `cpu_stage_concurrency` when the media preparation, chat templating,
  and tokenization pools need a different floor or ceiling for placement;
  detokenization keeps `concurrency`.
- On vLLM's Ray executor (Ray Data's default above one GPU, or any width with
  `distributed_executor_backend="ray"` in `engine_kwargs`), the transform
  supplies the replica's placement group (one CPU and one GPU per rank, packed)
  and points the engine core at the driver's Ray cluster; neither is a caller
  setting.
- Call `configure_model_actor_autoscaling` on the plan's dataset context before
  building the transform. It lets the pool claim GPUs as workers join and keeps
  loaded replicas while work is in flight.
- `exact_batches=True` inserts a strict streaming repartition immediately before
  vLLM. All non-final input blocks then contain `batch_size` rows. The default
  uses Ray's ordinary batching. This controls Ray input batches, not vLLM's
  dynamic sequence batching.

See [`video_caption/inference.py`](../recipes/video_caption/inference.py) and
[`robot_action_caption/inference.py`](../recipes/robot_action_caption/inference.py)
for example adoptions.

## Video sampling configuration

Use [`VideoSamplingConfig`](video_sampling.py) when a recipe exposes which
frames and pixel bounds the model sees through configuration. Embed it as a section of the recipe config.
Pass the mappings returned by `media_io_kwargs()` and `mm_processor_kwargs()` to
`VllmProcessorConfig.engine_kwargs` under the corresponding keys. Include those
same mappings in the recipe's result-contract digest.
Send `do_sample_frames: False` in each request's `mm_processor_kwargs` and include it in the digest, as the
robot action caption recipe does. The video loader samples frames even when `media_io_kwargs()` is empty, so
without the flag the processor may sample those frames again.
The config supplies a target frame rate and frame-count bounds to the video loader, and pixel bounds to
the model processor. An omitted group delegates that choice to the backend.
`max_video_tokens` optionally sets a processor-native token budget for the
processor's frame pixel cap and also passes `cap_pixels_per_frame: true`. The
selected processor defines the budget's unit. Pass the mapping where the engine
builds its processor, because the processor reads the budget when it is
constructed. When unset, neither key is passed.

## Typed decisions

For typed questions answered with probabilities (yes/no `noul`, `choice`, and
`score`, as in the System One protocol), use `build_decision_transform` from
[`decisions.py`](decisions.py), not the generation transform. A recipe config
embeds a `QuestionSet` from [`decision_questions.py`](decision_questions.py),
which also derives the Arrow answers struct (`answers_type`) and converts
answers to it (`canonical_answers`).

Each actor owns one vLLM engine on one GPU. It answers every question of the set
for each row through vLLM's read strategy for the model, the code behind vLLM's
own `/v1/systemone`. A whole row goes to the strategy at once, so a strategy that
shares a row's state across its questions, through prefix caching or a shared
media read, can do so. A per-question Ray LLM row could not.

Only strategies in `QUALIFIED_READ_STRATEGIES` run, today Decision 3.0's (d3).
vLLM's other strategies differ in what a contract has to record: Clef's truncates
long states, and chat models read through answer labels allow at most 26 options
per choice and report how much probability landed on a label. Add one by putting
its limits in config validation and its semantics in the result contract.

Rows are repartitioned to `batch_size` per block, so an actor call is one batch:
small calls let late replicas take queued work and bound what an actor's loss
repeats. A dead engine exits its actor, and Ray Data's unlimited restarts bring
it back to retry its calls. Size the pool with `replica_range` and configure the
plan's autoscaling as for the generation transform, with one GPU per replica:

```python
from cosmos_curator.next.core.ray_autoscaling import configure_model_actor_autoscaling
from cosmos_curator.next.inference.decisions import VllmDecisionConfig, build_decision_transform
from cosmos_curator.next.inference.vllm import replica_range

configure_model_actor_autoscaling(rows.context)
decide = build_decision_transform(
    VllmDecisionConfig(
        model=str(model_dir),
        concurrency=replica_range(
            execution.inference_concurrency,
            rows=processing.selected_rows,
            batch_size=execution.inference_batch_size,
            gpus_per_replica=1,
            available_gpus=float(ray.available_resources().get("GPU", 0.0)),
        ),
        batch_size=execution.inference_batch_size,
        max_model_len=32_768,
    ),
    questions,
    state_column="caption",
    answers_column="answers",
    input_tokens_column="input_tokens",
)
decided = decide(rows)  # null states keep null answers
```

See [`video_decide/pipeline.py`](../recipes/video_decide/pipeline.py) for the adoption.
