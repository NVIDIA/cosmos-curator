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
        media_bytes_per_row=decoded_media_bytes_per_row,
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
- `max_model_len=None` retains the backend's default. A set limit and
  `engine_kwargs.media_io_kwargs` reach both preparation and inference.
  `prepare_model_config_kwargs` supplies additional preparation overrides, such
  as `hf_overrides`. The model, context length, and media IO settings cannot be
  overridden through this second mapping.
- `chat_template_kwargs` defaults to an empty mapping. Thinking policy,
  assistant prefills, sampling, and frame policy belong to the recipe/model
  contract. The shared builder imports no recipe defaults.
- `concurrency` is `(floor, ceiling)` for Ray's actor pools. Derive it with
  `replica_range`: the ceiling allows one replica per batch of the plan's rows,
  lowered by a configured cap, and the floor starts every replica the GPUs free
  at build time can hold. TP and PP determine the GPU width of one replica. Ray
  owns replication; engine-side `data_parallel_size` is rejected.
- Call `configure_model_actor_autoscaling` on the plan's dataset context before
  building the transform. It lets the pool claim GPUs as workers join and keeps
  loaded replicas while work is in flight.
- `exact_batches=True` inserts a strict streaming repartition immediately before
  vLLM. All non-final input blocks then contain `batch_size` rows. The default
  uses Ray's ordinary batching. This controls Ray input batches, not vLLM's
  dynamic sequence batching.

See [`video_caption/inference.py`](../recipes/video_caption/inference.py) and
[`robot_action_caption/inference.py`](../recipes/robot_action_caption/inference.py)
for the two adoptions.
