# Curator Next Checkpointing and Recovery

Curator Next separates **saving computation** from **publishing results**. Ray checkpoints track which logical IDs have
durable staged results; a Lance commit makes those results visible to readers. Keeping both the results and checkpoint
index until publication is verified lets a fresh driver or Ray cluster finish the run without repeating checkpointed
work.

The shared implementation covers two kinds of publication. **Enrichment** fills a recipe's owned columns on existing
Lance rows, one whole fragment at a time; `clip-scores`, `multimodal-alpamayo-coc`, `multimodal-caption`,
`video-caption`, `video-decide`, `video-embed`, `video-task-annotate`, and `video-transcode` use it.
**Append** adds a producer's rows to a Lance table it owns; `mcap-index`, `multimodal-split`, `robot-action-split`,
and `video-cut` use it. [The shared
model](#the-shared-model) describes what both kinds share: assumptions, run sequence, workspaces, failure handling, and
summaries. [Enrichment
publication](#enrichment-publication) and [append publication](#append-publication) each describe only what their kind
adds, including an adoption example. Other recipes migrate explicitly; see
[Expansion across Curator Next](#expansion-across-curator-next).

## Assumptions and guarantees

These are the defaults for shared recovery. [Video-transcode](curator-next-video-transcode.md),
[video-embed](curator-next-video-embed.md), [video-cut](curator-next-video-cut.md), and the shared components below
define the canonical recovery pattern. Other recipes and older recovery helpers are migration candidates and retain
their existing behavior until migrated. Migrations must meet these assumptions or explicitly extend the shared contract.

- **Separate processing and publication.** Processing produces durable staged results. Publication consumes those
  results, so retrying a commit does not repeat downloads, encoding, or inference.
- **One atomic result commit.** All selected results become visible in one Lance transaction.
  Registering nullable output fields, or creating an appended table, is a separate schema commit; readers may see those
  fields or the empty table before results are ready.
- **One writer per output field group.** The caller ensures one active writer owns each field group, or each appended
  table, and its contract's fixed workspace; its Ray workers may run in parallel. The helpers provide no writer leases.
- **Serial plans within a driver.** Construct and execute plans serially when they share a Ray `DataContext`. Only one
  checkpointed plan may be active per driver; a second checkpoint scope is rejected. Separate driver processes have
  independent contexts; the field-group ownership rule still applies.
- **Independent enrichments may overlap.** Writers to separate output columns may enrich the same fragments, and
  producers may append new complete fragments. Publication preserves their changes and leaves new fragments for a
  later invocation. Dependencies must already be ready in the selected input.
- **Recover the saved selection first.** Each invocation opens the latest Lance table and looks for an unfinished
  workspace for the same dataset and result contract before selecting new work. Recovery retains that workspace's
  selection of fragments or work items, even when new fragments have arrived or discovery finds other items. Lance
  version, execution tuning, and runtime credentials do not define compatibility.
- **Stable identities and immutable inputs.** Work IDs are globally unique, non-null, and stable across attempts.
  Existing input values, physical row layouts, data files, discovered sources, and referenced media remain immutable.
  Source storage is stable too: objects do not appear, disappear, or change permissions or storage class between
  attempts, so a source that is unreadable as stored stays unreadable.
  Compaction, row deletion, and data-file rewrites are unsupported throughout the dataset's lifetime, including between
  attempts and after cleanup. Producers may append complete fragments, and enrichments may add column files while
  preserving existing file layouts.
- **Replay is expected.** Execution is at least once. Payload writes and other external side effects must tolerate
  replay, and required payloads must be durable before their result IDs are checkpointed.
- **Recovery state survives the cluster.** Results and checkpoint IDs stay together in intact shared storage.
  Enrichment retains the Lance transaction history needed for strict ambiguous-commit reconciliation. Recovery and
  cleanup read current rows and values, so pruned history never blocks them. Recipes that
  [check clip readiness](#expansion-across-curator-next) read their input schema and values directly.
  Old driver memory and Ray lineage are never required.
- **Verify before accepting or cleaning up.** Require exact staged coverage and valid terminal results. A processing
  marker is only an optimization. Before cleanup, enrichment verifies that every selected fragment is terminal and its
  input file layout unchanged; append verifies that every selected item is present in the current table.

## The shared model

### Shared components

Both kinds build on these recipe-agnostic pieces in `cosmos_curator.next.core`:

| Component | Responsibility |
| --- | --- |
| [`RecoveryWorkspace`, `RecoveryStateError`, `checkpoint_writer`](../../../cosmos_curator/next/core/recovery_workspace.py) | Durable recovery state: the manifest, staged results, native checkpoints, and processing marker of one selection; `load_or_clear`, which loads the saved manifest or removes files no manifest owns; `resume_or_clear`, which resumes the saved selection or clears it once fully published; best-effort cleanup. `checkpoint_writer` installs one plan's Ray checkpoint and yields the writer that validates, stages, and checkpoints its results, then records the marker. |
| [`installed_checkpoint`, `FileCheckpointManager`, `StagedResultsDatasink`, `read_staged_results`, `VALIDATION_BATCH_SIZE`](../../../cosmos_curator/next/core/ray_checkpoints.py) | Own Ray Data's checkpoint configuration for one plan, reconcile interrupted writes, stage only canonical result columns in Arrow IPC, read them with Ray Data or plain Arrow, and bound terminal-validation batches. |
| [`FanOutCheckpointManager`, `FanOutCheckpointFilter`, `filter_uncheckpointed_subitems`](../../../cosmos_curator/next/core/fanout_checkpoints.py) | Reusable 1-to-N fan-out checkpoint compaction, completed-item filtering, partial-item resume annotation, and downstream subitem-drift detection on Ray Data's two-phase file-sink checkpoints. |
| [`find_transaction`, `iter_transactions`, `KIND_KEY`, `CONTRACT_DIGEST_KEY`](../../../cosmos_curator/next/core/lance_transactions.py) | Find publication evidence in the retained history of a pinned Lance snapshot; name the provenance every shared publication records. |
| [`RecoveryBindings`](../../../cosmos_curator/next/core/recovery_bindings.py) | Resolve a binding's storage credentials and Ray worker storage environment at runtime. |
| [`CheckpointedExecutionConfig`](../../../cosmos_curator/next/core/config.py) | Execution settings both kinds share: storage profile, checkpoint group size (`rows_per_checkpoint`), commit attempts, and progress reporting. |
| [`RunTimer`, `ProcessingReport`](../../../cosmos_curator/next/core/run_report.py), [`execution_stats`](../../../cosmos_curator/next/core/ray_stats.py) | Time each run phase, count the results an executed plan staged, and condense Ray Data's per-operator statistics for the [run summary](#run-summaries). |

Recipes use the API of their kind's package, [`enrichment`](../../../cosmos_curator/next/enrichment/__init__.py) or
[`append`](../../../cosmos_curator/next/append/__init__.py), whose docstring lists it. Each package has the same
shape: `contracts` (the spec and bindings), `config` (the execution base), `inputs` (opening the table, pending work,
and recovery identity), `attempts` (reconciling workspaces and selecting work), `execution` (the run sequence,
processing scope, and publisher), and `commit` (the Lance protocol).

### Specs, bindings, and the run sequence

A recipe describes what it produces in a spec, `EnrichmentSpec` or `AppendSpec`: the logical ID column, the result
contract, and `validate_batch` for terminal results. The result contract holds only result-defining settings; the
spec snapshots it as JSON, and it scopes recovery compatibility and publication provenance. Validators, and append's
expansion, must depend only on the result contract: tables and workspaces are keyed by it, not by code, so a recipe
that changes what they accept or produce must change its result contract.

Bindings, `EnrichmentBindings` or `AppendBindings`, bind the spec to one invocation's table URI, staging root, and
`execution` settings. Each reference recipe's `bindings.py` defines `resolve_bindings(config)`, which constructs one
frozen bindings value per invocation; tests use the same factories as production. Storage credentials are resolved at
runtime from `execution.storage_profile`, and execution tuning never enters recovery identity.

`run_enrichment` and `run_append` run the same sequence:

1. Open the table, reconcile saved workspaces, and resume or select an attempt. Append recipes call their discovery
   callback only when selecting new work; a saved selection already contains its items.
2. When work is selected, call the recipe's `start_ray(bindings)`. It runs even when a valid processing marker skips
   processing, because publication prepares results with Ray Data and refuses to start a default Ray runtime itself.
   `bindings.storage_env_vars(...)` covers the table and staging root; recipes pass their other locations.
3. Unless the marker is valid, open `checkpointed_processing(attempt)` and call the recipe's `process(scope)`, which
   builds and executes one plan from `scope.read` to `scope.write`. Put model preflight and other processing
   prerequisites inside `process`.
4. Publish atomically, verify, and remove the workspace. An attempt with nothing selected
   starts no Ray and publishes nothing; its outcome still reports cleanup status.

The `ProcessingScope` reads the frozen selection at Ray's native checkpoint-filter boundary, so checkpointed IDs are
skipped before expensive work. Recipes keep the ID through the plan and emit canonical results in
`scope.result_schema`. `scope.write` delegates to the core checkpoint writer, which repartitions results into strict
groups of `execution.rows_per_checkpoint` rows, validates every row as publication would, writes each group as one
staged file through the checkpoint's filesystem, and records the processing marker. Validation runs after the
repartition with default remote args, so Ray fuses it into each group's write task rather than adding a task per plan
block. A row that publication would reject fails processing before Ray checkpoints its ID. The default key is the
spec's ID column; [fan-out append](#1-to-n-fan-out-checkpointing-and-flat-staging) uses a composite key instead.
The scope retains checkpoints and clears the ambient configuration on every exit. Publication runs outside this
scope so it can read all staged results.

Staged files are zstd-compressed Arrow IPC files. IPC is Arrow's own serialization, so staged rows keep their canonical
schema exactly: nested and fixed-size lists with null rows or elements, list child names, `date64`, and all metadata
read back unchanged, and publication needs no storage conversion. Ray writes a pending Parquet checkpoint before
each staged file and commits it afterward. A retried task reuses its filename, so an interruption can leave both a
pending and a committed checkpoint for the same file. Ray removes staged files by pending task prefix, which can
match more than one task. `FileCheckpointManager` invalidates all matching commits before Ray removes any data or
pending markers, so every affected group can replay even if cleanup is interrupted.

`validate_batch` always receives the ID and result columns in their canonical types, in batches of at most
`VALIDATION_BATCH_SIZE` (1,024) rows that claim to be terminal. Processing applies it to every staged row before Ray
checkpoints the row's ID, and publication applies it again, so a checkpointed result is always publishable.

Checkpoint groups control how soon processing becomes durable; publication fragments control storage layout. These
are independent sizes, and a checkpoint group size does not bound all in-flight work that may replay after failure.
Processing, resource scheduling, and configuration otherwise remain ordinary Ray Data recipe code.

### Recovery workspaces and receipts

A contract namespace binds the table identity, the spec's schemas and result contract, and the workspace format
version; each kind adds its own input identity. Both kinds reuse one fixed workspace at
`<staging-prefix>/<contract-namespace>/`. Persisted manifests retain unfinished selections after the table changes. The
manifest digest identifies the selection in its processing marker and, for enrichment, the publication receipt. Both
kinds record the owner as `kind` and result contract digest as `contract_digest`; append carries completion and errors
in current rows.

| Artifact | Meaning and lifetime |
| --- | --- |
| `workspace.json` | Contract and selection manifest, atomically created or compared as equivalent JSON. Append manifests record the selection snapshot's SHA-256 digest. A mismatch fails without changing the workspace. |
| `selection.arrow` | Append work items in their canonical Arrow schema, including nested values and metadata. Written durably before the manifest, verified before resume, and retained until publication is verified. |
| `results/` | Staged Arrow IPC results needed for publication. |
| `checkpoints/` | Ray's index of safely written result IDs. Retain it with the corresponding results. |
| `processing-complete.json` | Optional marker naming the manifest digest, written after processing succeeds, allowing publication retries to skip processing setup. |

`reconcile_and_select_attempt` reads the one saved manifest directly, validates it, and resumes an intact unfinished
selection before admitting a new one. A published selection is verified against current rows or values, and its
workspace must be cleaned before a new selection can reuse the path. Cleanup removes the manifest first, so an
interrupted cleanup leaves only files that no manifest owns; an invocation that finds no manifest removes them before
selecting work, even when nothing is pending. A workspace is created only for a nonempty selection, and its manifest is
durable before processing starts. A partly published selection, an invalid manifest, or changed selected input
remains an error.

Selection limits, `execution.max_fragments` for enrichment and `execution.max_items` for append, bound only a new
selection, in ID order, and never change a saved selection's membership. Both default to `None`, which selects all
pending work. Set a limit to make results visible sooner through smaller selections. For append, a limit also bounds
the selection snapshot and the driver's memory. Each per-item read task holds its item as Arrow IPC bytes: about
1.3 KB per video-cut item, mostly fixed per-task overhead, so a million items take about 1.3 GB, and about 0.6 KB per
span of a robot-action-split chunk. With a limit, or after resuming a saved selection, rerun while the summary reports
remaining or unknown work.

These formats assume fresh datasets and workspaces; earlier development formats have no migration path. Future format
changes must make compatibility explicit. Shared receipt values are digests whose payloads carry their format version,
such as `workspace_version` in the manifest. Property keys are never versioned.

### Failure and recovery boundaries

| Interruption or invalid state | Recovery behavior |
| --- | --- |
| Processing or a staged-file write is interrupted | Ray reconciles pending/committed writes and replays uncheckpointed work. |
| Results are checkpointed but Lance has not committed | Rebuild publication from staged results; prepared or staged Lance files can be regenerated. |
| Processing marker is missing, unreadable, malformed, or incompatible | Resume through native checkpoints. Marker write failure is only a warning. |
| Staged results are missing, duplicated, or invalid | Processing rejects invalid values before checkpointing their IDs. Publication fails validation and retains recovery state, even if a completion marker exists. |
| Lance committed but its response was lost | Verify the canonical files, plus the receipt for enrichment, before accepting success; results are not published twice. |
| Driver exits after commit or cleanup fails | A fresh invocation verifies the saved selection against current rows (append) or terminal values and unchanged inputs (enrichment), then retries cleanup. |
| Workspace cleanup still fails on the next invocation | Raise an error and defer new work until cleanup succeeds. Published results remain valid. |
| History pruning removed a publication receipt | Current rows and values still prove completion; enrichment validates those fragments' values instead of skipping the scan. |
| Saved inputs changed, or only part of a saved selection is published | Fail and retain recovery state; these mismatches are not cleanup warnings. |
| New input arrives between attempts | Recover the prior unfinished selection; do not fold its staged results into a new selection. |

Conflicting recovery state raises `RecoveryStateError`, a `ValueError` naming the workspace involved and how to resolve
it. Cleanup after publication is best effort and reported as `cleanup_complete`; failure does not invalidate published
results, but the next selection waits until cleanup succeeds. An incompatible workspace is retained. Other contract
namespaces and uncommitted Lance files need separate cleanup.

### Run summaries

`run_enrichment` and `run_append` return an outcome whose `summary()` reports the shared vocabulary; `summary_message`
in each kind's `execution` module renders the one-line CLI result, including the terminal error count. Recipes add
their own fields, such as the published table as `<table>_lance_uri` and `<table>_lance_version`.

| Field | Kind | Meaning |
| --- | --- | --- |
| `cleanup_complete` | Both | Whether this invocation cleaned its workspace. |
| `contract_digest` | Both | Digest of the result contract, also recorded as the publication's `contract_digest`. |
| `errors` | Both | Selected rows (enrichment) or items (append) whose declared `error_column` holds a terminal error; diagnostics remain in the table. Zero when the recipe declares no error column. |
| `phase_seconds` | Both | Wall seconds this invocation spent in each run phase, in order: `selection` (opening the table, discovering append items, reconciling saved work, and choosing new work), `ray_start`, `processing` (the checkpointed plan), and `publication` (preparing, committing, verifying, and cleaning up). A phase that did not run is null. |
| `processing_stats` | Both | Ray Data's per-operator statistics for the plan this invocation executed; see [reading execution statistics](ray-data.md#reading-execution-statistics). Null when processing did not run here or Ray's statistics were unavailable. |
| `input_rows` | Enrichment | All rows in the invocation's pinned input. |
| `selected_rows`, `selected_fragments` | Enrichment | Rows and fragments in the frozen selection this invocation published, including results recovered from checkpoints. |
| `processed_rows` | Enrichment, Fan-out Append | Results this invocation's plan staged. Results recovered from checkpoints, and a run whose processing an earlier invocation completed, count zero. |
| `remaining_rows`, `remaining_fragments` | Enrichment | Rows and fragments still pending from the pinned input after publication. |
| `field_set` | Enrichment | The output field set, also recorded as the publication's `field`. |
| `input_items` | Append | The work items this invocation discovered, or null when resuming without discovery. |
| `selected_items` | Append | Items in the frozen selection this invocation published, including recovered results, empty outcomes, and terminal errors. |
| `processed_items` | Append (1-to-1) | Item results this invocation's plan staged, counted like `processed_rows`. Fan-out append reports `processed_rows` instead. |
| `remaining_items` | Append | Discovered items still pending, or null when resuming without discovery. Rerun to discover new work. |
| `appended_rows` | Append | Rows the selection appended, including empty/error outcomes. |

Enrichment counts describe physical rows in fragments, including any null-ID outcome rows skipped by processing.
Counts exclude later appends. A completed rerun selects nothing. Selected counts include declared terminal errors
where the recipe allows them; they do not claim fresh inference or successful media processing for every selected row
or item, so read them with `errors`. Logs include the complete structured summary.

The timings and statistics turn a bounded run into a tuning measurement. Bound new work with
`--set execution.max_fragments=K` for enrichment or `--set execution.max_items=K` for append, run with `--json`, and
read `phase_seconds`, the processed count, `errors`, and `processing_stats`. Execution settings never change recovery
compatibility, so an interrupted run resumes under new settings, and its processed count shows only the work its
checkpoints left. A resumed plan's operators differ from a fresh run's, so tune from fresh bounded runs.

A run publishes what it processes, so rerunning selects the next pending work, which can differ in media size, codec,
and source. To compare settings, process the same work under each. For enrichment, give each run a Lance shallow clone
of the same pending table version: a clone copies only metadata and reads the source's data files. Selection takes the
lowest pending fragment IDs, so the same bound selects the same fragments in every clone, and workspaces are keyed by
input URI, so clones can share a staging root. For example, to compare video-embed's inference batch sizes:

```bash
pixi run --as-is python -c 'import lance
table = lance.dataset("/data/videos/lance")
for name in ("batch16", "batch32"):
    table.shallow_clone(f"/data/tuning/{name}.lance", table.version)'
pixi run --as-is run-pipeline embed.yaml --json --set input.clips_lance_uri=/data/tuning/batch16.lance \
  --set execution.max_fragments=64 --set execution.inference_batch_size=16
pixi run --as-is run-pipeline embed.yaml --json --set input.clips_lance_uri=/data/tuning/batch32.lance \
  --set execution.max_fragments=64 --set execution.inference_batch_size=32
```

Compare `processed_rows` per `processing` second, and `errors`, between the summaries, and repeat a comparison before
trusting a small difference. For a table on object storage, pass its storage options to `lance.dataset`. Remove the
clones when done, and before cleaning up the source's old versions, which can delete files a clone reads. For append,
run each setting into its own new output table: selection takes pending items in ID order, so the same bound selects
the same items.

## Enrichment publication

Enrichment fills a recipe's owned nullable columns on existing rows of one Lance table, one whole fragment at a time.
Recipes use `owned_fields`, `EnrichmentSpec`, and `EnrichmentBindings` from
[`contracts`](../../../cosmos_curator/next/enrichment/contracts.py); `run_enrichment`, `ProcessingScope`, and
`summary_message` from [`execution`](../../../cosmos_curator/next/enrichment/execution.py);
[`EnrichmentExecutionConfig`](../../../cosmos_curator/next/enrichment/config.py), which adds the selection limit
(`max_fragments`), read batches (`lance_read_batch_size`), and publication memory to the shared settings; and
[`ROW_ADDRESS_FIELDS`](../../../cosmos_curator/next/core/lance_datasource.py) for work schemas that carry row
addresses. `run_enrichment` runs the remaining steps, which recipes do not call directly, though tests may:

| Component | Responsibility |
| --- | --- |
| [`open_enrichment_input`](../../../cosmos_curator/next/enrichment/inputs.py) | Register fields, pin the input, and validate it or reuse earlier proof. The `inputs` module also defines recovery identity, what a publication receipt proves, and pending selection. |
| [`reconcile_and_select_attempt`](../../../cosmos_curator/next/enrichment/attempts.py) | Resume saved work, or clean a published selection's workspace and select pending fragments. Returns an `EnrichmentAttempt` with a durable workspace and the run counts. |
| [`checkpointed_processing`](../../../cosmos_curator/next/enrichment/execution.py) | Create the `ProcessingScope`, which reads the attempt's selection with IDs and row addresses and writes through the core checkpoint writer. |
| [`publish_enrichment`](../../../cosmos_curator/next/enrichment/execution.py) | Prepare staged results with Ray Data, commit them atomically with shared provenance and recovery and validation evidence, verify, and remove the workspace. |
| [`commit`](../../../cosmos_curator/next/enrichment/commit.py) | Validate coverage, reconcile concurrent writes, and commit. |
| [`LanceFragmentDatasource`](../../../cosmos_curator/next/core/lance_datasource.py) | Read selected fragments at a pinned version with original row addresses. |

The current publisher requires **whole, undeleted physical fragments** in one Lance table. Reference recipes require
every fragment in the table to be wholly pending or wholly terminal for their owned fields; selection rejects mixed
fragments anywhere in the pinned snapshot. The shared publisher accepts an explicit subset, and the reference recipes
select all pending fragments when starting new work unless `execution.max_fragments` bounds it. Recovery resumes a
saved selection as a unit; it does not repartition staged results among newly chosen selections. Cleanup of a
recovered workspace additionally requires an unchanged input file layout and terminal output in every selected
fragment.

### Enrichment contract

`EnrichmentSpec` names the logical `id_column`, the `input_fields` the recipe requires, the nullable `output_fields` it
owns, the `result_contract`, `validate_batch`, and an optional `validate_input` for domain readiness. Bind both
validators to the result contract's values rather than to the whole config, as transcode's bindings do.
`input_fields` is the upstream schema: registration validates it, recovery protects the file layout of every listed
field, and processing reads a subset. Declare the output fields with `owned_fields(fields, owner=..., field_set=...)`.
It makes them nullable while pending and stamps `cosmos_curator.owner` and `cosmos_curator.field_set` metadata, which
registration compares exactly, so another recipe or field set cannot claim the same columns. The owner is the recipe
kind; the field set names the column group, such as an embedding variant's vector field. The spec rejects a missing
ID, duplicate names, non-nullable or overlapping output fields, names that collide with row addresses, and outputs
without one owner and field set at construction.

The spec derives `result_schema` for canonical processing results: the non-null `int64` `fragment_id` and
`row_offset` fields in `ROW_ADDRESS_FIELDS`, the non-null ID field, and the owned output fields.
`ProcessingScope.read(columns)` returns the selection's logical IDs, the named input columns, and the original row
addresses; it reads only declared `input_fields`, so recovery protects every value the plan reads. The recipe keeps the
ID and row addresses through to `write`.
`ProcessingScope.selected_rows` counts the selection's physical rows, an
upper bound on the work that checkpoint filtering and null IDs only lower; video-caption bounds its vLLM replica pool by
it rather than by a startup snapshot of cluster resources. `validate_batch` receives the ID and output columns, whether
it is checking existing fragments or staged results. Transcode accepts successful clips and
[terminal transcode errors](curator-next-video-transcode.md#failure-policy-and-validation);
embedding and captioning also accept declared terminal media errors.
A recipe that accepts terminal errors names the field marking them with the spec's optional `error_column`:
a nullable string output field, or a field nested in an output struct, such as
embedding's `<vector>_metadata.error_type`. Preparation counts each fragment's errors in the validated values it
publishes, and the outcome reports their sum as `errors` without reading the table again. The column only describes
results, so it stays out of recovery identity, and declaring it does not invalidate saved work. Append, by contrast,
binds its `error_column` into the workspace namespace.

`run_enrichment` opens the input with `open_enrichment_input(bindings)`, which returns an `EnrichmentInput`: the pinned
dataset, its bindings, and its validation fingerprint. Shared validation requires globally unique work IDs across
the pinned table, because checkpoints key on them and a fragment-local count cannot establish uniqueness. A null ID
marks a row outside the work set, such as a source outcome in video-cut's span table. Validation then runs the spec's
optional `validate_input`: embedding requires clip URIs and positive sizes. Transcode's terminal-value validator checks
the encoding contract and media destination of completed clips when classifying fragments.

`publish_enrichment` records the shared `kind` and `contract_digest` provenance plus the spec's field set as `field`.
It also owns the recovery receipt, `cosmos_curator.enrichment.publication`, and input-validation evidence. Consumers
determine upstream readiness from the current schema and values; recipes need no separate completion records.

The shared Lance reader splits or combines fragment row ranges into the requested number of balanced read tasks, capped
by the number of selected rows. It preserves the pinned version and physical row addresses, and workers resolve
credentials from the storage profile. `execution.lance_read_batch_size` sets the rows per scanner batch. Read
parallelism is independent of publication fragments and checkpoint groups, and does not rely on Ray splitting
whole-fragment tasks. Ray merges each read task's scanner batches into one block and, without `override_num_blocks`,
sizes read tasks from the CPUs present when the plan starts. Video-embed, video-caption, clip-scores, and
video-task-annotate therefore repartition after the read so each media task gets a fixed number of rows, except for
a final partial block. Clip-scores and video-task-annotate set that number with `execution.rows_per_media_task`;
video-embed and video-caption use `lance_read_batch_size` for both the scanner batch and the media task size.
A media task may emit nothing until it
finishes, so size it for the slowest task and its retry to finish well inside Ray Data's
[no-progress guard](ray-data.md#actor-pools).

```mermaid
flowchart TD
    input["Open latest input and register fields"] --> recovery["Load the saved selection for this contract"]
    recovery --> workspace["Resume unfinished selection or select pending fragments"]
    recovery -. "Published selection" .-> cleanup
    workspace --> processing["Process missing IDs into checkpointed staged results"]
    processing --> prepare["Validate results and prepare column files"]
    workspace -. "Valid processing marker" .-> prepare
    prepare --> commit["Commit one Lance update with a receipt"]
    commit -. "Disjoint commit conflict" .-> prepare
    commit --> verify["Verify canonical output"]
    verify --> cleanup["Clean the recovery workspace"]
```

### Enrichment recovery identity

The contract namespace binds the dataset URI, declared input field IDs, result-defining settings, result schema, and
workspace format version. Workspace format 6 isolates earlier layouts, including Parquet staging. The fixed workspace's manifest records the
selection's explicit fragment IDs and the file layout of **those selected fragments**: their physical rows and the files
and column positions holding input fields. File layouts do not hash external media. Unselected fragments and unrelated
columns do not participate in selection compatibility.

Before pinning the input, register the complete nullable output field set or validate existing fields against their
types, nullability, and ownership. If only some requested output fields exist, registration names the present and
missing fields and rejects the overlap; run newly added fields as their own set. If every requested field exists but
was registered as part of another set, registration names the fields registered together, or each set and its fields
when the requested fields span several sets. Then enforce the table-wide pending-or-terminal invariant. The helper
derives `pending`, every fragment whose output fields are pending, from the pinned input's values and retained receipts.
Processing and publication use the frozen `selected` fragments.

| Change | Current recovery behavior |
| --- | --- |
| Execution tuning or unrelated schema/column writes | Resume the saved selection with its intact results and checkpoints. |
| Result contract, input field identities, or result schema changes | Use a different contract namespace; canonical schema and input validation still apply. |
| Fragments appended before a new invocation | Resume an unfinished saved selection first. New fragments remain eligible for a later selection. |
| Fragments appended during an attempt | Finish the pinned selection and leave new fragments for a later run. |
| Existing rows compacted, replaced, deleted, or rebound | Unsupported by the immutable-dataset contract; a changed selected file layout fails recovery or publication and retains state. |
| This selection has already published | Require the unchanged input file layout and terminal output in every selected fragment, from a matching receipt or validated values, then remove the workspace before selecting new work. |

### Canonical publication and concurrent writers

Workers group staged rows by original fragment and validate the schema, row count, every offset exactly once, ordered
logical IDs, terminal values, and provenance. Terminal-value validation consumes Arrow record batches of at most 1,024
rows, including vectorized embedding validation, rather than expanding entire fragments into Python row objects.
Workers prepare the owned column files and return compact descriptors to the driver; staged result batches and media
stay on workers. The driver decodes each descriptor into a `PreparedFragment` once when collecting worker output.
`publish_enrichment` supplies `commit_fragments` with a preparation callback, invoked for the pinned selection initially
and only for stale fragments on refresh. Prepared candidates survive commit retries, and receipt reconciliation precedes
refresh. Recipe authors use this shared adapter; direct callers of the lower-level commit primitive must meet the same
worker-validation contract before returning descriptors.

The driver requires exactly one descriptor per selected pending fragment and exactly the owned field IDs. Against the
latest table, it verifies the selected input field identities and file layout and requires descriptors to preserve
rows and all other columns. Unselected fragments remain outside that publication's coverage and completion checks.
All selected results become visible in one Lance `Update`; prepared files alone expose no partial results.

If a concurrent update to other columns makes descriptors stale, rebuild only those fragments from staged results
against the latest version and retry. The preparation callback receives that version and the stale fragment IDs.
Unchanged descriptors remain reusable. Changed selected inputs or competing writes to the owned fields are rejected.

Publication proves success by checking unchanged inputs and the exact owned-column files validated during preparation.
The driver does not rescan all result values after the commit. An ambiguous response additionally requires the receipt
in a subsequent transaction; a receipt followed by a competing overwrite does not prove success. After a driver exits,
the next invocation recognizes the publication from current output, as pending selection does, without the original
in-memory descriptors.

### Reusing validation on later runs

Startup recognizes previously validated results from retained publication receipts. A receipt must describe the same
result contract and selected input file layout, update exactly the owned fields, and reference the current owned-column
files. Matching fragments need no row scan or terminal-value validation. Separate selections can supply separate
receipts; appends and unrelated column writes preserve proof for unchanged fragments. Fragments without matching
evidence, including after history pruning, fall back to scanning and validating their values.

The shared publisher records `cosmos_curator.enrichment.validated_input` from the `EnrichmentInput` returned by
`open_enrichment_input`. This fingerprint covers the entire validated input snapshot, including fragments outside the
frozen selection. An unchanged input can reuse the shared ID check and the spec's `validate_input`. Appends or a changed
input file layout require those checks again across the complete table, so duplicates between old and new fragments
remain detectable. Appends arriving during publication are excluded from the fingerprint, which describes the original
validated snapshot. Neither the fingerprint nor publication receipts cover validator code: a recipe that changes what
`validate_input` or `validate_batch` accepts must change its result contract so earlier evidence is not reused.

An unchanged rerun with retained evidence reads metadata and transaction history rather than table rows. Startup cost
still depends on fragment and retained-history counts. Workers validate staged values before first publication; exact
file-layout checks then prove that the canonical output uses those validated files. Missing publication evidence still
requires scanning terminal values. None of these checks requires an upstream producer's receipt.

### Publication sizing

`execution.publication_memory_gib` reserves memory for each recipe's fragment preparation task. This is scheduling
accounting, not a process memory limit. Fragment grouping and sorting still materialize a whole fragment, and Lance
column preparation retains fragment-sized data. Bounded validation batches do not make the complete publisher streaming.
Select fragment sizes that fit worker memory; this implementation does not establish million-row-fragment or
billion-row-table qualification. Logical checkpoint IDs remain strings, and native Ray checkpoint loading still depends
on the size of the entire selected run's checkpoint index.

### Adopting enrichment publication

Use `video_embed` as the example for independent row processing and terminal media errors; use `video_transcode` for
source grouping and payload writes that must finish before checkpointing. `video_caption` adds a model actor pool sized
by the selection. Both follow this sequence, sketched here for
an item-scoring recipe: the item schema, `validate_items`, `validate_scores`, and the Ray Data plan are recipe-owned.
Put `resolve_bindings` in the recipe's `bindings.py` and base its `execution` config on `EnrichmentExecutionConfig`.

```python
from functools import partial

import pyarrow as pa

from cosmos_curator.next.enrichment.contracts import EnrichmentBindings, EnrichmentSpec, owned_fields
from cosmos_curator.next.enrichment.execution import ProcessingScope, run_enrichment

SCORE_FIELDS = owned_fields(pa.schema([("score", pa.float32())]), owner="item-score", field_set="score_v1")
READ_COLUMNS = ("uri",)  # Read besides item_id and row addresses.


def resolve_bindings(config: ResolvedConfig) -> EnrichmentBindings:
    revision = config.model.revision
    return EnrichmentBindings(
        uri=config.input.items_lance_uri,
        spec=EnrichmentSpec(
            id_column="item_id",
            input_fields=ITEM_SCHEMA,  # The upstream schema this recipe requires.
            output_fields=SCORE_FIELDS,
            result_contract={"scorer_revision": revision},  # Result-defining settings only.
            validate_batch=partial(validate_scores, revision=revision),  # Reject any row that is not terminal.
            validate_input=validate_items,  # Optional readiness of the whole pinned table.
        ),
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
    )


def start_ray(bindings: EnrichmentBindings, config: ResolvedConfig) -> None:
    # The bindings add the table and staging root; list the recipe's other locations.
    ensure_ray_initialized(runtime_env_vars=bindings.storage_env_vars(config.input.media_root), ...)


def process(processing: ProcessingScope, config: ResolvedConfig) -> None:
    rows = processing.read(READ_COLUMNS)
    results = rows.map(...).map_batches(score_items, fn_kwargs={"result_schema": processing.result_schema})
    processing.write(results)


def run_config(config: ResolvedConfig) -> dict[str, object]:
    outcome = run_enrichment(
        resolve_bindings(config),
        start_ray=partial(start_ray, config=config),
        process=partial(process, config=config),
    )
    return {
        **outcome.summary(),
        "items_lance_uri": config.input.items_lance_uri,
        "items_lance_version": int(outcome.dataset.version),
    }
```

The shared publisher owns result grouping, preparation retries, receipts, proof verification, error counting, and
workspace cleanup. Preserve deliberate differences: transcode's actors bound admission of large source downloads, while
embed uses tasks for clips. Transcode permits [terminal errors](curator-next-video-transcode.md#failure-policy-and-validation)
without payloads; embed permits terminal media errors.
Both declare their error field through `error_column`. Caption and embedding check clip
readiness from the canonical schema and values, excluding transcode's terminal-error spans. Empty tables and tables
containing only source outcomes require no processing or completion commit once the clip fields are registered.

## Append publication

Append publication adds rows to a producer-owned Lance table. The producer discovers work items, checkpoints
terminal results, and publishes the whole selection in one atomic append. Every item contributes at least
one canonical row: derived records for a successful result, or a placeholder outcome for an empty result, rejection,
or terminal error. Current row presence is the completion record, so pruning history cannot make finished items pending
again. [Video-cut](curator-next-video-cut.md) is the reference: successful sources produce flat span rows; empty,
rejected, and failed sources produce one row with a null `span_id`. Rejected rows retain probed media fields and record
`rejection_reason`; failed rows record `error_stage` and `error_message`.

Recipes use `AppendSpec` and `AppendBindings` from [`contracts`](../../../cosmos_curator/next/append/contracts.py),
`run_append`, `ProcessingScope`, and `summary_message` from
[`execution`](../../../cosmos_curator/next/append/execution.py), and
[`AppendExecutionConfig`](../../../cosmos_curator/next/append/config.py). The shared code owns selection, checkpoint
scope, expansion, packed fragment writes, atomic publication, and cleanup.

### Derived catalogs

`multimodal-split` composes three standard append passes. The first publishes one complete canonical session result.
Two metadata-only passes select nonempty parents and expand their episodes and terminal errors into separate catalogs.
All three use the session's `source_id` as their work-item identity, and every selected item contributes rows.
Session completion belongs to the parent table; run success additionally requires both catalogs to catch up to the
pinned parent snapshot. The recipe drains catalog backlog before admitting new media work. Each table's selection,
checkpoint, atomic append, and cleanup remain owned by `run_append`; see the
[recipe contract](multimodal-av-episode-publication.md#publication-and-recovery).

### Append contract

- `id_column` names one work item and is the same non-null string field in all three schemas.
- `input_fields` describes discovered items, including floating-point fields and nested lists/structs. Shared recovery
  saves them in an immutable Arrow IPC snapshot, preserving their values under the declared schema and its metadata.
  Discovery may read items from a table, such as another append's output, whose metadata is not compared. Required
  fields, including nested struct fields and list elements, must be non-null wherever their parent is present.
- `result_fields` describes the terminal rows exposed as `ProcessingScope.result_schema`.
- `output_fields` describes the producer's canonical rows, which lead the table. Enrichments may add nullable fields.
- `owner` names the recipe. `result_contract` holds result-defining settings, excluding execution tuning.
- `validate_batch` validates terminal results. By default, each item stages one complete result. `expand` turns it
  into at least one row at publication, including for empty results, rejections, and errors. It may yield several
  Arrow tables to bound expansion memory. Use `fan_out` instead for independently checkpointed flat rows.
- Optional `error_column` is a nullable string field in both results and output. Publication counts items whose
  result has a non-null error; the recipe's expansion preserves the error and diagnostic fields in the canonical
  table, on one outcome row or on each of several rows a failed item expands to.

`ProcessingScope.read()` produces one block per item, allowing workers that arrive later to contribute. If the first
task stage sets only `num_cpus`, pass the same value to `read` so Ray can fuse the read and processing task. Packing
remains independent of media processing and checkpoint groups.

When the first stage cannot fuse, such as a download actor pool, every item's read is its own small task. Pass
`concurrency` to bound how many run at once; unbounded, they claim every free CPU at startup, ahead of the stages that
do the plan's work. Ray Data starts items in read order, so a recipe whose items vary widely in cost can pass
`largest_first`, a numeric input field that estimates each item's work, to start the largest first and keep long items
from trailing at the end of a run. Items without an estimate start last. Selection, `max_items`, and recovery keep
item-ID order.

### 1-to-N fan-out checkpointing and flat staging

Single-pass streaming recipes (such as cutting, transcoding, embedding, and captioning in one Ray Data plan) fan out
one discovered work item (`id_column`, e.g., `source_id`) into many subitem rows (`subitem_id_column`, e.g., `span_id`
or `episode_id`) that flow independently through downstream GPU stages. Opt into fan-out mode by passing
`fan_out=FanOutSpec(subitem_id_column=..., subitem_count_column=...)` on `AppendSpec` and omitting `expand`, removing
the need for an end-of-plan `groupby(id_column)` barrier.

- **Staged schema and per-row invariants.** `result_fields` holds already-flat rows matching `output_fields` exactly,
  plus a non-null `int64` `subitem_count_column` (dropped at publication unless it also belongs to `output_fields`).
  `subitem_id_column` is a nullable string shared by `result_fields` and `output_fields`. Before Ray checkpoints any
  staged file, `canonical_results` requires `subitem_count >= 0`, `subitem_id IS NULL` when `subitem_count == 0`
  (empty, rejected, or terminal-error item outcomes), and `subitem_id IS NOT NULL` when `subitem_count > 0`.
  It checks all required payload fields, including children of present structs and lists, before running `validate_batch`.
- **Two-phase checkpoint key.** Before `StagedResultsDatasink` writes a staged file, the writer appends an internal
  Arrow struct column (`__curator_fanout_checkpoint_id__<id_column>`) with fields
  `(item_id, subitem_id, subitem_count)`. Ray's file-sink two-phase commit writes that struct into
  `.pending.parquet` / `.parquet` checkpoints. The sink then writes only `result_fields`, in schema order, to
  Arrow IPC. A struct avoids delimiter collisions on arbitrary string IDs and preserves nullable `subitem_id` and
  `int64` `subitem_count`. The column name carries `<id_column>` without repeating it on every checkpoint row.
- **Resume at `Read`.** `FanOutCheckpointManager` runs Ray's pending-checkpoint cleanup, compacts committed rows per
  item in distributed Ray tasks (retaining only item IDs for completed items and failing fast on contradictory
  checkpoints), and passes the compact summary to `FanOutCheckpointFilter`. Completed items (`subitem_count == 0`, or
  all `subitem_count` unique subitems committed) are dropped before media download. `ProcessingScope.read()` adds
  one reserved column, `fanout_resume`, even when Ray omits the filter on a fresh run. It is null for untouched
  items. For a partial item it is a struct containing `expected_subitem_count` and `completed_subitem_ids`.
- **Downstream subitem skipping and determinism.** Call
  [`filter_uncheckpointed_subitems`](../../../cosmos_curator/next/core/fanout_checkpoints.py) for every surviving
  item with `resume=row["fanout_resume"]` from an Arrow row or `resume=batch["fanout_resume"][i]` from a NumPy
  batch. Pass `subitem_ids=()` for empty, rejected, or error outcomes. Process only the returned indices, but keep
  the full planned count on each result. The helper rejects changes in count or missing **checkpointed** IDs.
  It cannot detect changes to IDs that were never checkpointed, so plan subitems deterministically across retries.
- **Publication coverage and flat packing.** `_require_coverage` reads `id_column`, `subitem_id_column`,
  `subitem_count_column`, and any `error_column` concurrently across staged files and requires every selected item to
  have either `subitem_count == 0` with one null-subitem outcome row, or an exact set of `subitem_count` distinct
  non-null subitem rows agreeing on `subitem_count`. `errors` counts distinct selected items with a non-null
  `error_column`, and `summary()` reports `processed_rows` rather than `processed_items`. Resume and publication
  apply the same completeness rules independently to checkpoints and staged files. The driver retains subitem IDs
  only for partial items; after completion any further row fails. Many items can be partial at once, so bound large
  selections with `execution.max_items`. Workers re-validate each staged block, drop a staging-only count, and pack
  rows directly into Lance fragments. Workspace namespaces include `fan_out` settings so 1-to-1 and fan-out workspaces
  never collide.

### Table binding and pending items

`open_target` creates or validates the table before source discovery. Schema metadata under
`cosmos_curator.append.contract` binds format version 2, owner, item ID column, and result contract. Producer fields
must remain first and unchanged; extensions must be nullable. Earlier formats need a new output location.

A new selection validates discovery, then looks up candidate IDs in current rows. The query projects only the ID,
streams batches, and can use a Lance scalar index if present. It does not read payloads or transaction history.
Without an index, this is an ID-column scan; `max_items` does not bound discovery or that scan. A single predicate
avoids repeatedly scanning the table for chunks of candidate IDs.

For wide inputs, discovery can return `DeferredItems` with a one-column table of IDs and a `load` callback.
Pin the input datasets during discovery. The callback reads only the selected IDs from those snapshots, after
excluding published IDs and applying `max_items`. Append validates the full input schema and exact ID coverage
before saving the normal selection snapshot. An empty selection skips loading. A resume skips both callbacks.

An unfinished selection resumes its saved items without discovery. Input and remaining counts are unknown until a
later invocation discovers new work. A new selection contains every pending item unless `execution.max_items` caps
it, in item-ID order. Rerun while `remaining_items` is nonzero or null.

### Append selection and recovery identity

The namespace binds the table URI, owner, result contract, ID and error columns, fan-out settings, and all three schemas.
Workspace format 6 isolates earlier layouts, including selections embedded in JSON manifests; no conversion of
unfinished older workspaces is supported. One fixed workspace at `<staging-prefix>/<contract-namespace>/` stores the
selected items in `selection.arrow`. Its small JSON manifest records the namespace, including the serialized schemas,
and the snapshot's SHA-256 digest. Nested schema changes therefore change recovery compatibility. Subsequent
selections reuse that path only after verified publication and successful cleanup. Changes to processing, validation,
or expansion semantics require a result-contract change.

A new selection atomically writes the snapshot before its manifest, so an interruption between them leaves only files
that no manifest owns. Once the manifest exists, recovery verifies the snapshot against its digest and revalidates the
items before processing; it never substitutes a new discovery for a missing or corrupt snapshot.

Recovery reads and validates the fixed manifest and snapshot directly, without listing selection directories:

| Saved selection | Recovery behavior |
| --- | --- |
| No selected item is present in current rows | Resume its recorded items without discovery. |
| Every selected item is present | The selection is complete; remove its workspace before discovering new work. If cleanup fails, raise an error and retry on a later invocation. |
| Only some selected items are present | Reject overlapping writers or invalid state; a selection publishes atomically. |
| An invalid manifest or missing/corrupt snapshot | Fail with `RecoveryStateError` and retain recovery state. |
| No manifest | Remove any files left by interrupted setup or cleanup, then discover pending items. |

This proof depends on one producer, complete atomic selections, and immutable canonical rows. Source outcomes must
not be deleted. Quiescent history pruning preserves completion, diagnostics, and workspace cleanup. Enrichment retains
its own history requirements for commit reconciliation.

After verified publication, cleanup removes the manifest before deleting its snapshot, results, and checkpoints, so an
interrupted cleanup never leaves a manifest whose snapshot is gone. Cleanup failure after publication reports
`cleanup_complete=false`; the successful append remains visible, and the next invocation removes what is left.

### Append commits and concurrent writers

The driver fetches staged files concurrently, each whole in one request, and decodes only the columns needed for
coverage and error counting. This avoids extra object-storage round trips and decompressing unrelated payloads.
Workers validate the full results, expand or project them, pack rows across items with strict `rows_per_fragment`
repartitioning, and write uncommitted Lance fragments. Only descriptors reach the driver; media processing, expansion,
and writes remain distributed.

The driver appends all fragments in one transaction. The transaction carries `kind` and `contract_digest` provenance;
completion and diagnostics are in the rows. Each attempt reopens the current table and validates the binding. After
an ambiguous response, the exact staged file paths, field bindings, and physical row counts prove success. New
fragments containing selected IDs but different files indicate an overlapping producer and reject the retry.
Enrichments may add column files without changing producer files. Verification precedes best-effort workspace cleanup.

### Terminal errors

The recipe decides which failures are terminal. With immutable inputs, missing or archived objects and unusable
content may be terminal. Environment failures, permissions, credentials, missing buckets, throttling, tools, and
unclassified failures propagate without a result, leaving work recoverable. Retrying a published terminal error needs
a contract extension or a fresh output. The run summary's `errors`, also in the one-line result, is therefore the first
place a misclassified failure shows: check it on a bounded first run before publishing more.

Diagnostics remain queryable after cleanup, reruns, and history pruning:

```python
import lance

dataset = lance.dataset("/shared/curated/video-cut/lance")
errors = dataset.scanner(
    filter="error_stage IS NOT NULL",
    columns=["source_id", "source_uri", "error_stage", "error_message"],
)
for batch in errors.to_batches():
    print(batch)
```

Downstream recipes process only rows with a real derived ID. Enrichment excludes null IDs from processing and
completion checks while retaining physical offsets and requiring exact coverage of eligible rows in each selected
fragment. Fragments containing only outcome rows are already complete. `execution.max_fragments` still bounds each new
processing/publication selection; pending discovery and whole-input validation remain table-wide.

### Adopting append publication

Follow video-cut's sequence. This word-index example shows the complete read/transform/write path: each item names a
text file, checkpoints one list of words, then expands into one row per word. Empty text still checkpoints a complete
result and produces one outcome row; a missing file is a terminal error. Configuration and discovery remain
recipe-owned; base the resolved config's `execution` section on `AppendExecutionConfig` and have
`discover_items(config)` return `ITEM_SCHEMA` rows.

```python
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from cosmos_curator.next.append.contracts import AppendBindings, AppendSpec
from cosmos_curator.next.append.execution import ProcessingScope, run_append
from cosmos_curator.next.core.ray_runtime import ensure_ray_initialized

ITEM_ID = pa.field("item_id", pa.string(), nullable=False)
ITEM_SCHEMA = pa.schema([ITEM_ID, pa.field("path", pa.string(), nullable=False)])
RESULT_SCHEMA = pa.schema([
    ITEM_ID,
    pa.field("words", pa.list_(pa.string()), nullable=False),
    pa.field("error", pa.string()),  # Non-null marks a terminal error.
])
ROW_SCHEMA = pa.schema([
    ITEM_ID,
    pa.field("word_index", pa.int64()),
    pa.field("word", pa.string()),
    pa.field("error", pa.string()),
])


def validate_results(batch: pa.RecordBatch) -> None:
    words = batch.column("words")
    failed_with_words = pc.and_(pc.is_valid(batch.column("error")), pc.greater(pc.list_value_length(words), 0))
    if pc.list_flatten(words).null_count or pc.any(failed_with_words).as_py():
        raise ValueError("A terminal result is a complete word list or an error without words")


def expand_results(results: pa.Table) -> Iterator[pa.Table]:
    for item in results.to_pylist():
        rows = [
            {"item_id": item["item_id"], "word_index": i, "word": word, "error": None}
            for i, word in enumerate(item["words"])
        ]
        if not rows:
            rows = [{"item_id": item["item_id"], "word_index": None, "word": None, "error": item["error"]}]
        yield pa.Table.from_pylist(rows, schema=ROW_SCHEMA)


def index_item(item: dict[str, str]) -> dict[str, object]:
    try:
        return {"item_id": item["item_id"], "words": Path(item["path"]).read_text().split(), "error": None}
    except FileNotFoundError:
        return {"item_id": item["item_id"], "words": [], "error": "missing text"}


def process(scope: ProcessingScope) -> None:
    items = scope.read()
    results = items.map_batches(
        lambda batch: pa.Table.from_pylist([index_item(item) for item in batch.to_pylist()], schema=RESULT_SCHEMA),
        batch_format="pyarrow",
        batch_size=None,
    )
    scope.write(results)  # Executes the plan and checkpoints one complete result per item.


def start_ray(bindings: AppendBindings) -> None:
    ensure_ray_initialized(runtime_env_vars=bindings.storage_env_vars())


def resolve_bindings(config: ResolvedConfig) -> AppendBindings:
    return AppendBindings(
        uri=config.output.items_lance_uri,
        spec=AppendSpec(
            owner="word-index",
            id_column="item_id",
            input_fields=ITEM_SCHEMA,  # Discovered work items.
            result_fields=RESULT_SCHEMA,  # One complete, terminal result per item.
            output_fields=ROW_SCHEMA,  # Appended rows; each carries item_id.
            result_contract={"tokenizer_version": 1},  # Bump if tokenization semantics change.
            validate_batch=validate_results,
            expand=expand_results,
            error_column="error",
        ),
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
    )


def run_config(config: ResolvedConfig) -> dict[str, object]:
    outcome = run_append(
        resolve_bindings(config),
        lambda: discover_items(config),  # Called only for new work; returns items in ITEM_SCHEMA without starting Ray.
        start_ray=start_ray,
        process=process,
    )
    return {**outcome.summary(), "items_lance_version": int(outcome.dataset.version)}
```

For a discovery of three items and `execution.max_items: 2`, the first invocation selects two and reports
`remaining_items: 1`. The next invocation selects the remaining item. If the first invocation is interrupted, it
resumes those same two items even if the limit is changed to one, skips discovery, and reports `input_items: null`
and `remaining_items: null`. Rerun afterward to discover any pending items. `rows_per_checkpoint` and
`rows_per_fragment` control checkpoint and output packing independently of that selection.

### Append migration decisions

Record these decisions in the recipe's contract before replacing its existing recovery path:

| Decision | What the shared mechanism requires |
| --- | --- |
| Work item and identity | One stable item ID exists at the read boundary and in every staged and published row. For [fan-out](#1-to-n-fan-out-checkpointing-and-flat-staging), also define deterministic subitem IDs and counts. |
| Durable result and payloads | Emit one complete result per item or flat fan-out rows in `scope.result_schema`; the shared writer stages them unchanged. Large payloads belong in durable, replay-safe external storage before checkpointing; return their references. Discovery records must conform to the declared Arrow input schema; shared recovery persists their complete nested values in the selection snapshot. |
| Publication and visibility | One frozen selection becomes visible atomically. By default it holds every pending item, so nothing is visible until the run publishes; set `execution.max_items` to publish in smaller selections, and arrange later invocations for `remaining_items`. Migrating incremental producers changes when downstream consumers can see results. |
| Failure policy | Every item has a canonical row, including empty outcomes, rejected results, and terminal errors with diagnostic fields. Retryable failures must propagate without a terminal result. Retrying a published rejection or terminal failure needs a deliberate contract extension or a fresh output, not deletion of checkpoints. |
| Compatibility and ownership | One producer and result contract own the table. Version changes to validation, expansion, or processing semantics; keep execution tuning outside the contract. Preserve immutable source content and table files, and retain required history. |

By default, a migration adopts the shared policy: terminal errors become canonical rows, retryable failures raise,
and each selection publishes atomically. The remaining producers' current failure handling and visibility are
behaviors to evaluate on their merits, not requirements; some may be incidental. Extend the shared contract only where
a recipe's data contract justifies it. Their current behaviors:

- Mp4-index records classified failures in a queryable `errors.lance` table and skips them on later runs, except
  `FileNotFoundError` or with `execution.skip_known_failures=false`.
- Multimodal-split records item failures, publishes the rest, and retries failures on the next run.
- Mp4-index makes rows visible as work completes, not once per selection.

These structural differences need a decision before copying video-cut:

- **Work item.** Multimodal-split discovers sessions but publishes and retries episodes, which exist only after
  planning. With sessions as work items, episodes dropped while splitting a published session are not retried in that
  output.
- **Result size.** Mp4-index rows can be very large, since the per-frame list grows with duration, while fragment and
  validation sizes count rows, not bytes.

[Robot-action-split](curator-next-robot-action-split.md) has migrated. Its work item is one source chunk, so each chunk
downloads once; the chunk's discovered spans travel as a typed list of structs, including floating-point geometry
and camera intrinsics. Shared Arrow snapshots preserve them without recipe-owned serialization. A chunk stages one
result listing its clips, and expansion writes one row per clip, successful or failed. A chunk that fails as a whole
sets `error_column` on its result and on every clip row, so `errors` counts failed chunks.

## Expansion across Curator Next

Migration should remove accidental differences, not turn them into recipe-specific switches. Compare compatibility
scope, work selection, and publication granularity, then choose shared behavior deliberately. Keep differences justified
by data contracts or measured performance, and document any changed guarantees for existing consumers.

The enrichment publisher supports selections of whole fragments and recovery of their unchanged inputs; the append
publisher supports selections of discovered items appended to a table one producer owns. Both bound new selections
through their execution settings. Upstream readiness checks per fragment remain follow-up work. Video-caption,
video-embed, clip-scores, and video-task-annotate validate clip readiness across the entire pinned table using schema
and data checks, without an upstream publication receipt.
Updating selected rows within a fragment, publishing multiple datasets or several field sets in one commit,
coordinating writers to the same fields or table, or regrouping unfinished work across selections require explicit
extensions.

Check these before migrating a recipe. Embeddings and robot-action-caption select rows within fragments and checkpoint
on row addresses, and multimodal-embedding publishes per-camera field sets in one commit; each needs an extension first.
Video-caption and multimodal-caption have adopted shared enrichment. Caption's source-binding checks and
[writer cutover](multimodal-av-captioning.md#result-contract) preserve published identities while
unpublished legacy work restarts in the shared namespace. Multimodal-embedding still uses the deprecated
two-phase engine that video-caption owned before its migration,
[`caption_fragment_recovery`](../../../cosmos_curator/next/legacy/caption_fragment_recovery/__init__.py), which stages
Parquet. Multimodal-embedding uses its own atomic publisher. Retiring the package requires migrating that execution.
Mp4-index still appends through the deprecated
[`lance_fragment_recovery`](../../../cosmos_curator/next/utils/lance_fragment_recovery.py), which retires once its producers
migrate to append publication. It appends rows in bounded fragments as work completes and treats row presence in the
table as its progress record. Migrating means checkpointing one result per work item, representing empty outcomes and
terminal errors as canonical rows, and publishing each selection atomically, with
`execution.max_items` set where results should become visible sooner; see
[append migration decisions](#append-migration-decisions). Shared APIs and package paths remain provisional during
incubation.

## Validation and adoption criteria

Shared tests cover [checkpoint isolation](../../../tests/cosmos_curator/next/core/test_ray_checkpoints.py),
[fan-out checkpoints](../../../tests/cosmos_curator/next/core/test_fanout_checkpoints.py),
[workspaces](../../../tests/cosmos_curator/next/core/test_recovery_workspace.py),
[receipt lookup](../../../tests/cosmos_curator/next/core/test_lance_transactions.py), enrichment's
[pending selection and publication evidence](../../../tests/cosmos_curator/next/enrichment/test_inputs.py),
[attempt selection](../../../tests/cosmos_curator/next/enrichment/test_attempts.py), and
[publication invariants](../../../tests/cosmos_curator/next/enrichment/test_commit.py), and append's
[table binding and published items](../../../tests/cosmos_curator/next/append/test_inputs.py),
[attempt selection](../../../tests/cosmos_curator/next/append/test_attempts.py),
[commits](../../../tests/cosmos_curator/next/append/test_commit.py),
[outcome publication](../../../tests/cosmos_curator/next/append/test_execution.py), and
[fresh-cluster fan-out recovery](../../../tests/cosmos_curator/next/append/test_ray_fanout_recovery.py).

Each adopting recipe runs its kind's conformance suite against its own data,
[enrichment](../../../tests/cosmos_curator/next/enrichment/conformance.py) or
[append](../../../tests/cosmos_curator/next/append/conformance.py); each suite's module docstring lists the fixtures a
recipe supplies. Result fixtures use the same canonical types as processing, and shared test helpers stage them as
the writer does. The suites drive the recipe's `run_config` without Ray and exercise publication, missing and invalid
results, lost commit responses, workspace identity, reruns, processing markers, incompatible workspaces, and cleanup
failures. The enrichment suite adds misaligned results, concurrent writers, and appended fragments; the append suite
adds empty/error outcomes, newly discovered items, resumed selections, the table's contract
binding, and recovery after history pruning. Recipe tests then cover only recipe-specific behavior.

Each adopting recipe also runs the matching fresh-cluster scenario, for
[enrichment](../../../tests/cosmos_curator/next/enrichment/fresh_cluster.py) or
[append](../../../tests/cosmos_curator/next/append/fresh_cluster.py), from an integration test, supplying stand-ins for
its expensive stages that record the IDs they process. A recipe with several processing plans, such as video-cut's two
cutting methods, runs it for each. On real Ray, the scenario interrupts processing after the first selected fragment or
item, then resumes on a fresh cluster after a disjoint column write and execution retuning, and requires each expensive
step to run exactly once per ID. Fan-out recipes can pass `expected_work` to `assert_fresh_cluster_resume` to specify
the expected item or subitem IDs for each step. Finally, the scenario runs the recipe's own `run_config`, which must
reprocess nothing, publish once, and remove the workspace. The
[transcode](../../../tests/cosmos_curator/next/recipes/video_transcode/test_ray_checkpoint.py),
[embedding](../../../tests/cosmos_curator/next/recipes/video_embed/test_ray_pipeline.py),
[caption](../../../tests/cosmos_curator/next/recipes/video_caption/test_ray_pipeline.py), cut
([fixed-stride](../../../tests/cosmos_curator/next/recipes/video_cut/test_ray_recovery.py),
[TransNetV2](../../../tests/cosmos_curator/next/recipes/video_cut/test_ray_transnetv2.py)), and
[robot-action-split](../../../tests/cosmos_curator/next/recipes/robot_action_split/test_ray_recovery.py) tests show the
stand-ins.

Each migration must document how it satisfies the [assumptions above](#assumptions-and-guarantees) and demonstrate that
clean and resumed runs produce the same visible logical records and payload references. Exercise the failure boundaries,
compatible and incompatible workspace changes, and concurrent disjoint writes. Changes to the shared contract must be
documented and tested for both new and existing consumers.

The scenario verifies native checkpointing against the supported Ray version and the recipe's complete plan; the helper
alone cannot establish that the plan is checkpointable. Real Ray execution belongs in integration tests, with GPU/model
tests as needed.

Managed Ray qualification additionally requires late workers, worker loss including a period with no workers, and a
fresh head and driver. The [transcode](curator-next-video-transcode.md#failure-policy-and-validation) and
[embedding](curator-next-video-embed.md#configuration-and-validation) designs record their coverage; using the shared
helpers does not confer that qualification.
