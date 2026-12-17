# Curator Next — Agent Guidelines

## Direction and Scope

Curator Next is the starting point for new curation workflows: maintained reference recipes backed by a shared toolkit.
The goal is to replace Xenna and the legacy Ray Data pipelines through explicit workflow migrations.

Implementation and mirrored tests live in `cosmos_curator/next` and `tests/cosmos_curator/next`. During incubation,
schemas, identities, config shapes, and import paths have no backward-compatibility guarantee. Prefer rerunning to
building migrations for superseded development formats; reject or isolate incompatible durable state explicitly.

Change project constraints only with the workflow owner. Current defaults may change with evidence and a documented reason.
Qualification requirements apply when claiming a capability such as managed Ray compatibility or cross-run recovery;
an incremental recipe may land before it meets those requirements if its documentation states the limits.

## Project Constraints

- Use Ray Data as the primary data-parallel execution and composition layer.
- Store canonical derived tabular datasets in Lance; reference media and bulk sensor payloads in user-selected storage.
- Treat execution as at least once. Durable side effects and visible results must tolerate replay.
- Keep pipeline intent separate from deployment topology.
- Do not add dependencies on `cosmos_curator.pipelines.ray_data`; it is deprecated and scheduled for deletion.
- Keep Ray Data visible rather than introducing a Curator runtime, Xenna-style stage hierarchy, or generic DAG language.

## Workstreams and Shared Toolkit

Current workstreams include video, robot action, and AV/multimodal. They developed independently, with intentional
duplication while their contracts took shape. These groupings can change as recipes and requirements evolve.
Common components are now being extracted and accidental implementation differences reconciled. Existing duplication
alone is not a reason to broaden an unrelated change.

Inspect shared components and relevant recipes before implementing common concerns. Reuse components where contracts fit;
keep domain behavior local where reuse is uncertain. Shared APIs should preserve differences justified by data contracts
or measured performance, rather than every historical implementation choice.

Scope extractions and adoptions to the task. Document shared assumptions and guarantees; extend the contract explicitly
when semantics change, with tests for new and existing consumers.

For vLLM inference, use the [shared transform](inference/README.md) rather than constructing a recipe-local Ray LLM
processor. Keep model semantics, media fetching, result conversion, and publication in the recipe. For typed decisions
(System One `noul`, `choice`, and `score` questions answered with probabilities), use the
[shared decision transform](inference/README.md#typed-decisions).

For media access, reuse [`MediaObjectReader`](utils/media_reader.py). `read` handles capped byte reads and optional
size/checksum validation; `local_path` borrows a local file or stages a remote source for one worker-local context.
Only `MediaTransportError` is retried inside the reader. Recipes map `MediaObjectError` to their terminal outcomes
and propagate `MediaSystemicError`; propagate `MediaSizeLimitError` too when the cap is execution tuning that can
be raised on resume. Specialized probes use `classify_media_error` rather than maintaining provider error-code lists.

For large whole-source reads that pass bytes to another Ray operator, use [`MediaFetch`](media/fetch.py).
Bind the URI and byte limit or recorded size, apply it to the dataset, and consume `media_bytes` in the next
operator. Use `on_object_error="record"` when the recipe turns an unusable object into a terminal outcome.
Expose `execution.media_concurrency` to cap the fetch pool across all nodes and default it to `auto` so late workers can
contribute. See the [example and tuning guidance](../../docs/curator/design/ray-data.md#large-source-downloads-and-curator_io).

For checkpointing and recovery, `video_transcode` and `video_embed` (enrichment), `video_cut` (append), and their shared
components are the canonical reference. Migrate other recipes and older recovery helpers toward that pattern, but check
the [extensions it lacks](../../docs/curator/design/curator-next-checkpoint-recovery.md#expansion-across-curator-next)
first: row-level selection (embeddings, robot-action-caption) and several field sets in one commit
(multimodal-embedding) each need an explicit extension, not a force-fit. `robot_action_split` also uses append, with
one work item expanding to many rows. `lance_fragment_recovery` is deprecated; its remaining producers (mp4-index,
multimodal-split) migrate to shared append publication explicitly. Likewise,
`legacy/caption_fragment_recovery`, video-caption's former two-phase engine, is deprecated;
multimodal-embedding still needs an explicit migration to shared enrichment.

## Recipe Contracts

Recipes normally live at `cosmos_curator/next/recipes/<recipe_name>/`. Keep recipe-specific configuration, schemas, discovery,
processing, publication, and recovery there, with mirrored tests. Follow the closest useful recipe without copying its
layout mechanically; start with a small working path through a readable Lance result.

Before scaling or declaring a recipe complete, record its contract in module documentation or a README:

- input discovery, snapshot, content identity, and immutability assumptions;
- logical work item, stable identity, and retry boundary;
- canonical Lance outputs, schema versions, and external payload naming/collision behavior;
- publication and reader-visibility boundary;
- recovery boundary and compatibility inputs, when supported;
- failure and quarantine behavior.

Use the recipe's current design notes when changing publication or recovery. To adopt shared recovery:

1. Read the [shared model](../../docs/curator/design/curator-next-checkpoint-recovery.md#the-shared-model), then your kind's
   section: [enrichment](../../docs/curator/design/curator-next-checkpoint-recovery.md#enrichment-publication) or
   [append](../../docs/curator/design/curator-next-checkpoint-recovery.md#append-publication). For append migrations, record the
   [migration decisions](../../docs/curator/design/curator-next-checkpoint-recovery.md#append-migration-decisions) before copying video-cut.
2. Document how the recipe and deployment meet the
   [shared assumptions](../../docs/curator/design/curator-next-checkpoint-recovery.md#assumptions-and-guarantees).
3. Start from the adoption example for
   [enrichment](../../docs/curator/design/curator-next-checkpoint-recovery.md#adopting-enrichment-publication) or
   [append](../../docs/curator/design/curator-next-checkpoint-recovery.md#adopting-append-publication): `bindings.py` defines
   `resolve_bindings(config)`, and `run_config` calls `run_enrichment` or `run_append`. Pass append discovery as a callback
   so saved selections resume without listing source storage. The
   [`enrichment`](enrichment/__init__.py) and [`append`](append/__init__.py) package docstrings list the recipe-facing
   API.
4. Emit canonical results in `ProcessingScope.result_schema`; the shared writer stages them unchanged. Keep model
   prerequisites inside `process`. Recipes declare terminal errors with `AppendSpec.error_column` or
   `EnrichmentSpec.error_column`, and shared publication counts them in the run summary. Expansion must preserve every
   item's completion and error details in Lance rows, including an outcome row when an item has no derived records.
5. Subclass the matching conformance suite ([enrichment](../../tests/cosmos_curator/next/enrichment/conformance.py),
   [append](../../tests/cosmos_curator/next/append/conformance.py)), and run the matching fresh-cluster scenario
   ([enrichment](../../tests/cosmos_curator/next/enrichment/fresh_cluster.py),
   [append](../../tests/cosmos_curator/next/append/fresh_cluster.py)) from an integration test for each processing plan.

Keep discovery, processing graphs, payload durability, and terminal-error policy recipe-owned.

## Configuration and CLI

Runnable reference recipes accept versioned YAML or JSON backed by a strict Pydantic v2 model. The top-level model
subclasses [`RecipeConfig`](core/config.py), and each nested section subclasses `ConfigSection`.

- Require `schema_version` and an exact recipe `kind` discriminator, both single-value `Literal` fields with no default.
- Organize fields around workflow concepts; reject unknown fields and invalid combinations with useful typed errors.
- Enforce every rule a runnable config must meet in the model, so the schema, `validate`, `render`, and a run agree.
  When two executors read the same files with different requirements, give each its own model, as the data-integrity
  pipeline and its `di` tool do.
- Document each setting with `Field(description=...)`. Authors see its meaning, constraints, and choices in
  `cosmos-curator pipeline schema <kind>`. Use the shared `Concurrency` type for settings that accept a positive
  worker count or `auto`.
- Separate result-defining settings from execution tuning. Resources, batching, retries, timeouts, and progress reporting
  normally should not affect output identities or recovery compatibility.
- Keep secrets out of rendered configs and durable metadata; reference credential profiles or runtime credentials.
- Load configs with `Model.resolve(path, overrides=...)`, or `Model.resolve_data(mapping)` in tests; do not add
  per-recipe resolve, render, schema, or template helpers.
- Prefer a config path plus small `--set` overrides over a second long-form CLI for the same settings.

Define `PIPELINE_KIND` in `recipes/<recipe>/pipeline_kind.py` with [ConfigPipelineKind](core/config_kind.py).
Give it the model, a `ConfigTemplate`, and a run function that imports the runtime lazily.
Put the inputs someone would edit for a first run in `ConfigTemplate.example`.
The CLI validates and prints that example as YAML. It adds `schema_version` and `kind` itself. For a short
implementation, see [video-cut](recipes/video_cut/pipeline_kind.py).

`template --json` derives required inputs from the model. An optional setting can appear in the example to show a
useful choice. Add `ConfigTemplate.required` hints only for requirements field types cannot express, such as
`input.uris|input.root_uri` for alternative inputs or a required checkpoint location whose default is a placeholder.
Use `+` for inputs supplied together. The example supplies the first alternative.

Register the recipe once in [BUILTIN_PIPELINE_KINDS](../pipelines/builtin_pipeline_kinds.py). The registry tests
discover recipe exports and exercise their config operations with the host CLI's dependencies. Keep config imports
free of Ray, Lance, model runtimes, and runtime-only storage dependencies such as `smart_open`.

When migrating a callback-based `PipelineKind`, preserve the existing config fields, defaults, and types. Check the
new `template --json` against the inputs callers had to supply. Move rules from `validate` and `prepare_run` into
the model and move field guidance from template text into field descriptions.

Managed Ray composes deployment and recipe configs. A first run starts from the template and passes the same `--set`
overrides to `render`, which previews the resolved config, and to the run:

```bash
cosmos-curator pipeline template video-cut > video-cut.yaml  # then edit input and output
cosmos-curator pipeline render video-cut.yaml --set execution.max_items=1
cosmos-curator slurm ray submit CLUSTER_CONFIG -- \
  pixi run --as-is run-pipeline video-cut.yaml --set execution.max_items=1
```

Recipe paths must be meaningful inside the runtime environment.

## Ray Data Execution

Use standard reads and transformations (`map`, `flat_map`, `map_batches`), actor pools for reusable model state and GPU
inference, and Arrow-native tabular batches where practical. Let Ray Data handle streaming, backpressure, scheduling,
and worker retries. Driver-side setup and small metadata operations are fine; keep direct-task/actor exceptions for
coordinated global algorithms or managed replicas visible.

Managed Ray recipes must accept late workers, tolerate worker loss, and stall through temporary periods with no workers.
Do not permanently size work from a startup resource snapshot or keep required progress only in worker-local files,
actor memory, or Ray objects. Initialize model and process state for every worker or actor incarnation.
For large downloads, follow the
[`curator_io` concurrency guidance](../../docs/curator/design/ray-data.md#large-source-downloads-and-curator_io).

Shared execution code hands a recipe values for its own Ray Data calls, such as a pool size, a context setting, or a
runtime environment. It never wraps those calls or takes the recipe's function, so the plan stays readable in the
recipe. Leave `max_restarts` and `max_task_retries` unset: Ray Data's unlimited defaults are the restart policy for
every actor pool. Size a model pool with
[`actor_pool_ceiling`](core/ray_autoscaling.py) (or `replica_range` for vLLM), budget shared multi-GPU plans with
`allocate_gpu_budgets`, and call `configure_model_actor_autoscaling` on the plan's context (it composes with
`MediaFetch`'s download-pool autoscaling in either order). See
[actor pools](../../docs/curator/design/ray-data.md#actor-pools) for the reasons.

For serial per-row media work, size tasks with a recipe-owned `execution.rows_per_media_task`, not the [scanner batch](../../docs/curator/design/curator-next-checkpoint-recovery.md#enrichment-contract) `lance_read_batch_size`, so the slowest task and its retry finish well inside Ray Data's no-progress timeout.

To tune a checkpointed recipe, bound new work with `--set execution.max_fragments=K` or `execution.max_items=K`, run
with `--json`, and read `phase_seconds`, the processed count, `errors`, and `processing_stats` in the
[run summary](../../docs/curator/design/curator-next-checkpoint-recovery.md#run-summaries). Each rerun takes the next
pending work, so compare settings on the same work, such as shallow clones of one pending enrichment table, as the run
summary section shows; see
[reading execution statistics](../../docs/curator/design/ray-data.md#reading-execution-statistics). A recipe that
cannot use the shared runners, such as video-dedup's global pass, reports the same `phase_seconds` from a
[`RunTimer`](core/run_report.py) over its own phases and `processing_stats` from `execution_stats` on its main plan.

## Testing and Qualification

Test in proportion to maturity and risk: config resolution, CLI registration/dispatch, identities/schemas, pure processing,
publication, item failures, retry/recovery decisions, and a small Ray Data run that writes and reads Lance output.
Keep a cheap smoke config or equivalent first successful run. Follow the [root testing guidance](../../AGENTS.md#development)
for suite and marker selection.

Before claiming cross-run recovery, exercise:

1. a fresh cluster and driver recovering after durable work has completed;
2. failures around payload, checkpoint, Lance-commit, and final-status boundaries;
3. comparison with a clean reference run by logical identity and schema.

Clean and resumed runs must produce the same visible records and payload references, with no missing or duplicate logical
outputs. Managed Ray qualification additionally requires testing workers joining, leaving, or being requeued, including a
temporary period with no workers. Shared helper adoption alone does not establish qualification; test the recipe's complete
path before claiming it.

## Design References

- [Cosmos Curator Next](../../docs/curator/design/curator-next.md)
- [Managed Ray Clusters for Curator Pipelines on Slurm](../../docs/curator/design/curator-next-slurm-ray.md)
- [Schema-Validated Pipeline Configs](../../docs/curator/design/pipeline-configs.md)
- [Ray Data Design](../../docs/curator/design/ray-data.md)
