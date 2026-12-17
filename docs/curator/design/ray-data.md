# Ray Data Design

## Summary

This document captures the Ray Data execution architecture used by Cosmos Curator. Curator Next uses Ray Data as its
primary data-parallel execution and composition layer, with new work developed as recipe-owned vertical slices using Ray
Data's native primitives (`with_column`, `map`, `flat_map`, `map_batches`). The deprecated
`cosmos_curator.pipelines.ray_data` package remains available during transition but is not the extension point for new
work. Xenna pipelines continue to run independently until explicitly transitioned.

## Why Ray Data

Cosmos-Xenna implements a custom streaming execution engine — actor pools, queues, auto-scaling, backpressure, work
stealing — on top of Ray Core primitives. This engine works but is proprietary, hard to debug externally, and does not
benefit from upstream Ray improvements.

Ray Data provides the same capabilities (streaming execution, actor pools, backpressure, auto-scaling, fault tolerance)
as a first-party Ray library. Building pipelines on Ray Data offers:

- **Reduced maintenance**: Upstream Ray team maintains the execution engine.
- **Better observability**: Native Ray Dashboard integration for Data pipelines.
- **Arrow-native block format**: Ray Data's internal block format is Arrow. Stages that use
  `map_batches(batch_format="pyarrow")` operate on `pa.Table` directly, enabling columnar ops and zero-copy between
  stages. Intermediate results can be checkpointed to Lance/Parquet with no conversion.
- **Ecosystem compatibility**: Ray Data datasets feed directly into Ray Train, Ray Serve, etc.
- **Operator fusion**: Ray Data automatically fuses adjacent stateless stages into a single task, eliminating plasma
  round-trips where resources align.

---

## Architecture

### Core principle: separate implementations, shared models

Ray Data pipelines are written independently of Xenna pipelines. Each is idiomatic to its own execution engine.
Shared code is limited to model/inference logic, common utilities, and runtime environment support — pipeline
orchestration (data flow, batching, stage wiring) is implemented separately.

```
              ┌───────────────────┐    ┌────────────────────────┐
              │ Xenna pipeline    │    │ Ray Data pipeline      │
              │ CuratorStage +    │    │ map / flat_map /       │
              │ PipelineTask      │    │ map_batches on dicts   │
              └────────┬──────────┘    └───────────┬────────────┘
                       │                           │
                       └──────────┬────────────────┘
                                  │
                       ┌──────────▼─────────┐
                       │  Model / inference │
                       │  code (shared)     │
                       └────────────────────┘
```

- **Lightweight transforms** (text normalization, filters) use column expressions (`ds.with_column`).
- **Per-row transforms** (file I/O, metadata extraction) use `ds.map(fn)` with dict rows.
- **Fan-out / fan-in** (splitting one video into N clips) use `ds.flat_map(fn)`.
- **Stateful stages** (GPU inference) are classes with `__init__` for model loading and `__call__` for inference,
  passed to `ds.map_batches(Class, batch_format="pyarrow")` which manages the actor lifecycle and passes `pa.Table`
  batches.
- **Xenna pipelines** continue to use `CuratorStage`, `PipelineTask`, and `run_pipeline()` unchanged.

### Primitive reference

Ray Data *is* the execution engine. A Ray Data pipeline is a chain of Dataset transforms — use the primitive
that fits each operation:

| Primitive     | Cardinality | Use when                                                             |
|---------------|-------------|----------------------------------------------------------------------|
| `with_column` | 1:1         | Vectorized column transforms (string ops, arithmetic)                |
| `map`         | 1:1         | Per-row transforms with side effects (file I/O, metadata extraction) |
| `flat_map`    | 1:N         | Fan-out (one video row → N clip rows after transcoding)              |
| `map_batches` | N:M         | Batch operations, stateful GPU inference (actor lifecycle)           |

```python
ds = ray.data.from_items([{"prompt": p} for p in prompts])
ds = ds.with_column("prompt", col("prompt").str.lower())
ds = ds.map_batches(GPT2Predictor, batch_size=1, batch_format="pyarrow",
                    num_gpus=0.8, compute=ActorPoolStrategy(size=1),
                    runtime_env=PixiRuntimeEnv("default"))
ds.show()
```

Resource declarations (`num_gpus`, `num_cpus`), batch size, actor pool sizing, and runtime environments are kwargs on
these operations — not stage properties. The processing function doesn't need to know it's running in a pipeline.

### Shape decision: `map` + list columns vs. `flat_map`

When a stage produces N artifacts per input row (e.g. N clips per video), there are two shapes:

1. **`map` + parallel list columns.** Keep one row per source unit (video); emit per-sub-row artifacts as parallel
   list columns (`clip_uuids: list<string>`, `clip_bytes: list<large_binary>`, …). Mirrors how the Xenna pipeline
   stores clips on the `Video` object.
2. **`flat_map`.** Fan out to one row per sub-unit (clip). Downstream stages operate at clip granularity.

**Pick `map` when:**

- Inputs are short and numerous (many YouTube-style videos with moderate clip counts).
- Per-source-unit atomicity matters (commit all clips of a video together).
- Downstream reductions naturally align to the source unit (e.g. per-video summary, per-video manifest).

**Pick `flat_map` when:**

- Inputs are long with many sub-units (multi-camera sessions with thousands of clips per session). A single huge list column
  per row creates memory pressure and blocks Ray Data's streaming block sizing.
- Sub-unit counts vary significantly across rows (heavy skew). Row-level parallelism distributes work more uniformly.
- Downstream stages operate per-sub-unit (per-clip GPU inference). Fan-out once early, reuse the shape throughout.
- Per-source-unit atomicity can be recovered with a terminal `groupby` or side-channel state.

For cosmos-curator, `flat_map` is the safer default because the pipeline must handle multi-camera sessions in addition to
short videos. The current splitting pipeline uses `flat_map` at the transcode stage.

### Arrow as the internal block format

Ray Data's internal block format is Arrow. This means:

- `map_batches(batch_format="pyarrow")` hands the fn a `pa.Table` and expects one back — no Arrow↔dict conversion
  per row. Natural fit for GPU inference (batch a column of prompts through a model) and vectorized compute.
- `ds.map(fn)` / `ds.flat_map(fn)` use dict rows. Ray Data handles the Arrow↔dict materialization internally; when
  two dict-based ops are fused, the dict flows between fns without intermediate Arrow round-trips.
- Any stage boundary can be materialized to Lance or Parquet with zero conversion, enabling checkpointing and
  debugging (inspect the Arrow block between stages).

Stage schema is **documented, not mechanically enforced**. Each stage's input and output columns are described in its
docstring. Construction-time validation of the full pipeline against the initial dataset schema is a latent future
improvement — it would require either a projection-pushdown hook from Ray Data's planner or an application-level
schema-declaration layer. Neither exists today; adding one preemptively would grow API surface without a concrete
optimization to unlock.

### Relationship to existing components

| Component                   | Role                                                               |
|-----------------------------|--------------------------------------------------------------------|
| `CuratorStage` interface    | Used by Xenna pipelines only. Not used by Ray Data pipelines.      |
| `CuratorStageSpec`          | Used by Xenna pipelines only.                                      |
| `PipelineTask` / data model | Used by Xenna pipelines only. Ray Data pipelines use dicts.        |
| `run_pipeline()`            | Xenna entry point. Ray Data pipelines have their own entry points. |
| `PixiRuntimeEnv`            | Shared. Passed as `runtime_env` kwarg to `map_batches`.            |
| Model download              | Shared. `download_models()` is backend-independent.                |
| Model / inference classes   | Shared. The main code reused across both engines.                  |

---

## Building Ray Data Pipelines

Start new Ray Data workflows in [Curator Next](curator-next.md), building small working recipes before scaling them.
Existing Xenna implementations can serve as comparison references during explicit transition work. The goal is to
converge on Next recipes and shared components, then retire Xenna and the legacy `pipelines.ray_data` implementations.

### Large source downloads and `curator_io`

[`MediaFetch`](../../../cosmos_curator/next/media/fetch.py) hands complete encoded objects to the next Ray Data
operator. Video-transcode fetches one object per group of spans.

```python
from cosmos_curator.next.media.fetch import MediaFetch

downloaded = MediaFetch(
    uri_column="source_uri",
    expected_size_column="source_size_bytes",
    storage_profile=execution.storage_profile,
    max_attempts=execution.storage_attempts,
    concurrency=execution.media_concurrency,
).apply(sources)
```

The input columns travel with two new columns, `media_bytes` and `media_error`. A success carries bytes and a null
error. Supply `max_bytes` when size is unknown. When both bounds are available, the smaller one limits the read.
An optional `expected_sha256_column` enables checksum verification. The default propagates failures. With
`on_object_error="record"`, an unusable object carries null bytes and an error with `type`, `message`, and a
nullable integrity `code`. The recipe maps that error into its own result. Exceeding the execution byte limit raises
when increasing it could admit the object. Exhausted transport retries and systemic faults also raise.
Ray retries interrupted actor tasks through worker loss. A finite
task retry budget can expire while Ray is still detecting a lost node. Replacement actors reopen their storage clients.

Video-transcode, the TransNetV2 path in video-cut, and video-task-annotate each have one fetch pool. `--set execution.media_concurrency=N`
caps its concurrent reads across all nodes. The default `auto` lets the pool grow as workers join. Multiple fetch
operators have independent pool limits and share each node's `curator_io` slots. Compare fresh runs on the same
sources using processed items or rows per processing second. The `Map(FetchMediaBytes)` entry in `processing_stats`
reports concurrency, backpressure, and peak task memory.

Large downloads use little CPU but can hold substantial memory, so fractional CPU reservations can admit excessive
concurrency. Reserve one `curator_io` slot per concurrent source download (default: 16 per node), including retries,
and keep CPU/GPU processing in a separate stage. Ray's backpressure regulates queued payloads; bounded downstream
uploads normally rely on production rate and backpressure without reserving download slots.

[Video-cut's fixed-stride plan](curator-next-video-cut.md#execution-and-recovery) normally needs only a remote probe.
Its rare fallback downloads stream to a temporary file inside the same task, with concurrency bounded by the task's
CPU reservation. Source bytes never enter Ray, so this path does not need a separate download pool or `curator_io`.

Custom resources bound execution in Ray Core, but Ray 2.58's Data task-pool admission accounting only tracks built-in
resources. An uncapped task pool can therefore consume its CPU/memory budget with submitted downloads waiting for IO
slots. For this workload, [video-transcode](curator-next-video-transcode.md) uses an autoscaling actor pool: each actor
owns an IO slot, accepts one in-flight task, and can be replaced when a worker disappears. Use a reachable actor scaling
threshold (1.0 for one in-flight task and concurrency one), and do not derive a permanent pool maximum from a startup
resource snapshot. Actors hold slots while idle or backpressured too; task admission and payload memory budgets remain
separate concerns.

Ray 2.60's backlog-aware autoscaler can request multiple actors in one decision, while its resource budget still
does not account for `curator_io`. The shared download configuration limits each scale-up decision to one actor,
preserving bounded pending actor requests when IO slots are full. Pending actors count toward utilization and stop
further scale-up until capacity becomes available. Actor pools and branches derived from the same source dataset
share these scaling settings. Separately read datasets, such as the publication plan, keep their own context.

Ray also suppresses utilization-based scale-down while the backlog justifies a pending actor. If idle actors hold
all IO slots, an extra pending actor can therefore prevent the pool from shrinking. `MediaFetch.apply` calls
`configure_download_actor_autoscaling` on the media dataset's context. Its callback cancels a surplus pending IO
actor when ready actors have spare capacity and utilization falls to or below the download threshold.
Download-only plans respect Ray's configured threshold (0.5 by default), including an explicit 0.0. Calling
`configure_model_actor_autoscaling` sets a separate 0.5 threshold for downloads and lets the callback retire idle
running IO actors in `(0.0, 0.5]`. The callback requests retirement only when a live actor can accept work and
the live count exceeds the pool minimum. Ray chooses the idle actor and handles the cooldown and future scale-up.
Revisit this workaround when upgrading the pinned Ray executor or evaluating the actor-only backend.

### Actor pools

Every actor pool keeps Ray Data's default restart policy: unlimited actor restarts and task retries. Recipes leave
`max_restarts` and `max_task_retries` unset. Unit tests fail if a Ray upgrade changes those defaults, if Ray LLM's
batch stages start setting their own, or if a Curator Next module or licensed recipe overrides them. Unlimited is what
lets a pool wait out worker loss and periods with no workers. A finite task retry budget can expire while Ray is still
detecting a lost node, as a local run that removed every I/O worker showed. Ray LLM's engine stage also exits its actor
on a fatal engine error and relies on a restart to retry the request on a healthy replica. A gap with no workers still
fails the run once it outlasts Ray Data's no-progress guard, 30 minutes by default; recipes that expect longer gaps
raise it through `configure_ray_data_stability(no_progress_timeout_s=...)`.

Measured on Ray 2.60 with these defaults:

- A constructor that raises fails the run on the first death, because `max_consecutive_actor_init_deaths` defaults
  to 0.
- An exception raised by a task fails the run without restarting the actor. Only the transient errors that
  `configure_ray_data_stability` lists get a few in-task retries first.
- An item that kills its actor process every time, or a constructor that kills its own process, such as a segfault or
  the OOM killer during a model load, retries until nothing else moves. Ray Data's no-progress guard then fails the
  run. The guard waits 30 minutes by default and is off in plans with an all-to-all operator.

Model pools are sized from selected work and optional GPU budgets. `next.core.ray_autoscaling.actor_pool_ceiling`
sets a ceiling of one actor per batch (at least one actor), using counts such as
`enrichment.ProcessingScope.selected_rows` or `append.ProcessingScope.selected_items`. With `auto`, queued work and
available resources drive scaling up to that ceiling; a configured actor count or `max_gpus` cap (with
`gpus_per_actor`) can lower it. When an upstream 1-to-N fan-out makes the downstream row count unknown at plan build,
pass `rows=None` together with an integer `concurrency` or `max_gpus`. The ceiling is fixed at plan build so a large
cluster does not load more model actors than a small run can use. Video-cut's TransNetV2 planner and each configured
GPU-filter pool use the append selection's source count. On resume, checkpoint filtering can skip completed work, so the
selection count remains an upper bound on pending work. vLLM recipes use `next.inference.vllm.replica_range`, which
adds a floor: the replicas that the GPUs available to the stage at build time can hold start at once, because engines
take minutes to load and Ray adds actors only as utilization rises. The embeddings fill sizes its pool from the
resources the cluster shows at startup.

When multiple GPU pools share one plan, call `next.core.ray_autoscaling.allocate_gpu_budgets`. Each actor can request
a GPU share in `[0.0001, 1]` or a whole number of GPUs. For captioning, set `gpus_per_actor` to the tensor-parallel
size times the pipeline-parallel size and pass `gpu_budget=budgets["caption"]` to `caption_rows` for a stage named
`caption`. Direct callers of `replica_range` pass both the stage's startup `available_gpus` and its `max_gpus`
(including `None` when uncapped).

Set `max_gpus` on a stage's `GpuStageRequest` when you know it can use only a few actors. The allocator cannot
redistribute GPUs after `actor_pool_ceiling` applies row or concurrency limits. For example, with eight idle GPUs,
uncapped TransNetV2 and caption pools of equal weight get four GPUs each. A single source uses just one 0.25-GPU
TransNetV2 actor. Setting `max_gpus=0.25` for TransNetV2 leaves seven whole GPUs for captioning.

For `total_gpus`, count idle GPUs plus any free fraction on **one** additional device. Summing free fractions across
devices can overstate capacity. For example, two half-free devices cannot host a whole-GPU actor. Best-Fit Decreasing
packs single or divisible fractional sizes exactly and can reject tight mixes of other sizes. Ray chooses placement
online, so actor startup order can still leave unusable gaps on each GPU.

On managed Ray, set `allow_oversubscribed_max=True` to keep configured caps as workers join. Until all stage minimums
fit, each stage receives the same zero startup budget as when no GPU workers have registered. Ray can still request
the pools' minimum actors and wait for capacity. In this mode (and at zero GPUs) uncapped stages receive
`max_gpus=None`: `weight` only shapes startup `available_gpus` rather than late-worker growth among uncapped stages,
and any downstream stage with `rows=None` and `concurrency="auto"` still needs an explicit `max_gpus` or integer
`concurrency`. By default, a positive GPU count that cannot fit the minimums or explicit caps raises an error.

Ray never scales a pool below its minimum size until the plan's inputs run out. Above it, Ray removes an idle actor
whenever pool utilization falls to the downscaling threshold, 0.5 by default, so replicas added for workers that joined
after startup can be dropped in a lull and loaded again later. `configure_model_actor_autoscaling(dataset.context)`
sets that threshold to 0.0, which keeps every actor while any task is in flight, and lowers the upscaling threshold
to 1.0 so the pool claims GPUs as soon as it has queued work. A pool with nothing in flight still sheds idle actors
toward its minimum, one per scheduling step, so a full stall upstream can drop replicas added after startup. The
settings reach every actor pool in the plan, including vLLM's CPU stages and a recipe's own fetch actors.
`configure_model_actor_autoscaling` and `configure_download_actor_autoscaling` compose in either order on one
`DataContext`: a combined plan keeps the `0.0` threshold for active model pools and the 1-actor scale-up delta for
`curator_io` stability, while the execution callback scales down underutilized `curator_io` pools (both surplus pending
and idle running actors) at the `0.5` download threshold.

### Operator resource reservations

Ray Data reserves `DataContext.op_resource_reservation_ratio` (0.5 by default) of the cluster's CPUs, GPUs, and memory,
split evenly across a plan's operators, and lets an operator use only its own slice plus a share of the rest. The
checkpoint writer's repartition and write steps are operators too, so a plan whose work sits in one CPU-heavy stage
keeps CPUs idle in slices that those light steps never use. Video-cut's TransNetV2 decoding stayed near 60% of the
cluster this way. Its plan sets the ratio to zero on the plan's context, so each operator reserves only one task's
resources and the busy stage can use the rest; downstream operators still receive budget first. To check a plan, read
the `alloc=` and `budget=` fields that Ray Data's topology dumps in `ray-data.log` print for each operator every five
seconds. On managed Slurm, follow `<run_dir>/logs/ray-data/ray-data.log` during the run. For storage requirements,
see [managed Slurm log retention](curator-next-slurm-ray.md#submission-and-lifecycle).

### Performance tuning protocol

Time a representative workload from recipe launch through publication.

- Repeat a fresh baseline to gauge run-to-run variation. For fixed-size Slurm runs, prefer
  `cosmos-curator slurm submit --nodes N` so all nodes are ready at launch. For managed Ray, note when workers
  join or leave. See [fresh-run setup](curator-next-checkpoint-recovery.md#run-summaries).
- Decide which output differences are acceptable. Diff each run's published results against the original baseline by
  stable ID, including empty results and errors. Matching span counts hid moved boundaries in the
  [TransNetV2 replay](curator-next-video-cut.md#transnetv2-execution).
- Test one bottleneck hypothesis. Start with `phase_seconds`. For processing, `processing_stats` reports operator
  concurrency and backpressure. If worker CPU profiles cover the phase, dividing their total CPU-seconds by available
  cores gives a lower bound for the same work. See [Reading execution statistics](#reading-execution-statistics).
- Compare the candidate with the last accepted revision on the same inputs and resources, with the same logging.
  Repeat close comparisons before claiming a gain. Agree on scope before tuning shared code and give a second reviewer
  the paired timings and output diff.

### Reading execution statistics

Curator Next recipes report `processing_stats` in their run summary: Ray Data's statistics for the main plan the
invocation executed, condensed by [`execution_stats`](../../../cosmos_curator/next/core/ray_stats.py). For checkpointed
recipes that is the processing plan, as their [run summary](curator-next-checkpoint-recovery.md#run-summaries)
describes; video-dedup reports its deduplication plan. The statistics cover only that plan; the summary's
`phase_seconds` times the other phases, such as publication. They give the plan's `elapsed_s`, measured on the driver,
its `spilled_bytes`, and `operators`, one entry per physical operator, upstream first:

| Field | Meaning |
| --- | --- |
| `operator` | Ray Data's name for the operator: the function or class a step runs, joined with `->` when Ray fused adjacent steps into one task. |
| `tasks` | Tasks, or actor calls, that the operator finished, including any that produced no rows. |
| `rows_in`, `rows_out`, `bytes_out` | What the operator received from upstream operators and produced. A read reports no input rows, and a write outputs one write result per task, so use a write's `rows_in` or the summary's processed count. |
| `task_time_s` | Total wall time of its tasks, as the workers measured them, which can include waiting for downstream to take their output. Where workers report none, as on a shuffle's map side, the blocks' timings stand in. |
| `transform_time_s` | The part of task time spent in the operator's transform chain, the step's functions plus Ray Data's batching. The rest goes to fetching inputs and storing outputs. Null where Ray does not time the chain, as in a shuffle. |
| `mean_concurrency` | Task time over the plan's `elapsed_s`: the number of tasks or actor calls the operator kept running on average over the whole execution. An operator that has work for only part of the plan reads lower. |
| `submission_backpressure_s` | Time Ray Data's backpressure policies, such as the resource budget or downstream queue limits, would have refused the operator a new task. It accrues over the whole execution, including while the operator has no input waiting. |
| `output_backpressure_s` | Time Ray stopped taking the operator's outputs because downstream queues or the operator's object store budget were full, as behind a slower step. |
| `mean_scheduling_s` | Mean time from submission until a task ran, including waiting for resources and fetching inputs. |
| `peak_task_memory_bytes` | The largest unique set size a task reached. Null where Ray does not sample it, as in a shuffle. |
| `spilled_bytes` | Object store bytes the operator spilled. |

To find a bottleneck, first check `phase_seconds`; if another phase dominates, these statistics won't explain the run.
Within the plan, compare each operator's `mean_concurrency` with its limit: the IO slots, GPUs, actor pool size, or CPU
reservation that bounds how many of its tasks run at once. Task time alone grows with that width, so video-embed's
downloads, with 16 IO slots per node, can log more task time than inference on four GPUs and still have capacity to
spare. Tasks waiting for downstream to take their output also stay running, so a step behind a saturated one looks busy,
but its `output_backpressure_s` shows the wait. In a local test, a step with 0.03 s of work logged 42.5 s of task time
behind a single actor that worked for 10 s. The operator that limits the plan runs near its limit with little
`output_backpressure_s`. Low concurrency with high `submission_backpressure_s` points at a reservation or a downstream
step holding the operator back, but only if it had input waiting. If its upstream operator is the busy one, the operator
is starved instead. A `transform_time_s` well below `task_time_s` points at input fetches, output handling, or waiting
for downstream rather than the step's function. Compare `peak_task_memory_bytes` with the step's memory reservation.

Read some fields with care:

- Ray times blocks with each worker's monotonic clock, which differs between nodes, so the report has no per-operator
  time windows.
- A sort or shuffle reports according to the dataset's shuffle strategy. Ray's default, `SHUFFLE_V2`, runs map and
  reduce operators. When their resources match, it fuses the next step, such as `map_groups`' function, into the
  reduce, whose task time then includes that function; a step with other resources, such as a GPU step, reports as its
  own operator. The older `HASH_SHUFFLE` and `SORT_SHUFFLE_PULL_BASED`, which multimodal-split and video-transcode
  select, run one operator with sub-stages whose tasks Ray does not count, so its `tasks` is null, and the next step
  reports as its own operator.
- On a resume, Ray adds a `CheckpointFilter` operator whose output rows are the work the checkpoint left. It does not
  fuse with the read, so a resumed plan's operators differ from a fresh run's. Tune from fresh bounded runs.
- The figures are end-of-run totals that include warm-up and the tail, and they hold no queue depth, which Ray
  publishes only as a live metric.

The summarizer reads Ray's developer stats API and attributes of Ray's internal summary types, which change between
releases: Ray 2.60 replaced 2.59's `udf_time` with a transform-time breakdown. Unreadable statistics never fail a run;
the summary reports null and the driver logs a warning. Revisit the summarizer when upgrading Ray. Integration tests
assert every field on real plans, so an incompatible upgrade fails CI instead of silently dropping the statistics.

### S3-compatible object storage (GCS)

An `s3://` location may resolve through a storage profile to Google Cloud
Storage's S3/XML endpoint, `storage.googleapis.com`. PyArrow's embedded AWS
client enables optional response-checksum validation that this endpoint does not
implement compatibly. Curator therefore selects
`AWS_RESPONSE_CHECKSUM_VALIDATION=when_required` for that exact endpoint before
constructing the driver filesystem and propagates the same value through the Ray
job runtime environment before workers reconstruct the filesystem.

The policy is endpoint-scoped: AWS S3 and other compatible endpoints retain
their SDK defaults. A recipe that needs this policy must initialize the Ray job
through `ensure_ray_initialized` before submitting work; an already initialized
job cannot have its runtime environment changed.

### Code sharing

Model/inference code (tokenizers, GPU kernels, model weight loading) and common utilities (runtime environments,
storage I/O) are shared between both engines. Pipeline orchestration (how data is read, batched, passed between stages,
and written) is implemented separately — the orchestration is what differs between Xenna and Ray Data, and forcing it
through a shared interface constrains both sides without meaningful benefit.

### Example: column expression

```python
ds = ds.with_column("prompt", col("prompt").str.lower())
```

### Example: per-row transform (`map`)

For 1:1 transforms that need Python logic (file I/O, metadata extraction):

```python
def read_video(row: dict) -> dict:
    video_bytes = storage_utils.read_bytes(row["video_path"])
    metadata = extract_video_metadata(video_bytes)
    return {**row, "video_bytes": video_bytes, "duration_s": metadata.video_duration}


ds = ds.map(read_video)
```

### Example: fan-out (`flat_map`)

For 1:N transforms where one input row produces multiple output rows:

```python
def transcode(row: dict) -> list[dict]:
    # Write video to temp file, run FFmpeg for each clip, return N clip rows
    ...
    return [
        {"video_path": row["video_path"], "clip_uuid": uid, "clip_bytes": data}
        for uid, data in clips
    ]


ds = ds.flat_map(transcode, num_cpus=4)
```

### Example: stateful stage (`map_batches` — GPU inference)

For stages that need model lifecycle management, a class with `__init__` (model loading) and `__call__` (inference) is
passed to `map_batches`:

```python
class GPT2Predictor:
    def __init__(self):
        self._model = GPT2()
        self._model.setup()

    def __call__(self, batch: pa.Table) -> pa.Table:
        outputs = [self._model.generate(p) for p in batch["prompt"].to_pylist()]
        return with_column(batch, "output", pa.array(outputs))


ds = ds.map_batches(GPT2Predictor, batch_size=1, batch_format="pyarrow", num_gpus=0.8,
                    compute=ActorPoolStrategy(size=1))
```

### vLLM captioning via Ray Data LLM

The first Ray Data captioning path uses `ray.data.llm` to own the vLLM engine actors, GPU scheduling, and continuous
batching. The pipeline still reuses the existing Xenna/Qwen frame preparation and adapts the resulting vLLM inputs into
Ray Data rows.

See [Ray Data Captioning Design](ray-data-captioning.md) for the detailed architecture, tradeoffs, and known technical
debt.

### Curator Next direction

[Curator Next](curator-next.md) uses Ray Data as its primary data-parallel execution layer. New work develops as
recipe-owned vertical slices rather than as a feature-for-feature migration of Xenna pipelines or continued expansion of
`cosmos_curator.pipelines.ray_data`. Existing pipelines move into the Curator Next incubation namespace only through
explicit transition work.

---

## Pixi Multi-Environment Support

Stages that require specific Pixi environments (e.g. `default`, `legacy-transformers`) pass `runtime_env=PixiRuntimeEnv(name)`
as a `map_batches` kwarg. This is the same `PixiRuntimeEnv` already used by the Xenna path — it is a
`ray.runtime_env.RuntimeEnv` subclass that configures `pixi run` as the Python executable.

---

## Open Questions

- **Multi-node model download**: The Xenna path uses `_prepare_to_run_pipeline()` / `download_models()` to distribute
  model weights across nodes before pipeline execution. Ray Data pipelines need an equivalent pre-step. For
  single-node, model download happens in the actor `__init__`. Multi-node download coordination is deferred.
- **Multi-node data locality**: Xenna tracks which node produced each ObjectRef and tries to co-locate downstream
  work. Ray Data has its own locality-aware scheduling but the heuristics differ. Performance comparison for large
  payloads (encoded video bytes) is needed.
- **Projection pushdown / column-dep hints**: Ray Data currently has no planner hook for user operators to declare
  which columns they read. Absent this, stages always see the full block; a stage that ignores a large `video_bytes`
  column still pays for it to cross any non-fused operator boundary in its input. Worth filing an upstream feature
  request once the use case is well-exercised.
