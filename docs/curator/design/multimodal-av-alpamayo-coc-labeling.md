# Multimodal AV Alpamayo CoC Labeling

This document proposes how Curator Next integrates Alpamayo Chain-of-Causation (CoC) labeling through its
[adopted component API](alpamayo-coc-integration-api.md).

## Background and motivation

Alpamayo's CoC workflow uses motion-derived driving actions and surrounding video to generate
explanations of the driving context. Its model-free planning component identifies ego longitudinal and lateral
actions, selects event anchors and context windows, and constructs requests for a video-language model.

Alpamayo maintains the motion rules, event planning, prompts and output schema; Curator supplies source
preparation, media, inference, response acceptance and publication.

Curator already manages multimodal episodes and their canonical results. Consuming the component API keeps that
workflow intact while reusing Alpamayo's maintained implementation. It avoids converting episodes into the
standalone workflow's dataset layout, caching and intermediate-file handoffs, or maintaining a separate port.
The API contract owns the detailed component and packaging requirements.

## Goal and scope

Define the proposed `multimodal-alpamayo-coc` Curator Next recipe to turn qualified episode motion and camera
video into traceable, event-associated explanations stored on the original Lance episode rows.

The initial design covers one explicitly selected forward-facing camera and ego longitudinal/lateral actions.
Inputs must be qualified aligned snapshots from a pinned earlier producer revision.

### Why a separate recipe

[`multimodal-caption`](multimodal-av-captioning.md) context variants change the context representation and prompt
while retaining one caption request and result per episode; Ego context is optional. CoC requires dense ego
motion and uses component planning to produce zero or more event requests, prepare media around their anchors,
and assemble per-event outcomes and exclusions into an episode result.

Folding CoC into caption would add event fan-out, an optional external dependency and a second result schema to
caption's configuration and contracts. A separate `multimodal-alpamayo-coc` recipe keeps these behaviors explicit
and isolates the Alpamayo component dependency and its versioned planning/prompt identity.

Reuse compatible sensor decoding and pose-selection primitives, media handling, shared inference construction,
and enrichment publication/recovery. CoC retains its dense sampling, motion derivation and component-defined
messages rather than adopting caption's sparse context representation, rounding or prompt treatment. Shared
functionality belongs behind common interfaces rather than private caption helpers.

## Workflow

1. **Read the vehicle's motion** from the episode.
2. **Find driving events** such as braking or turning using Alpamayo's planning component.
3. **Gather video around each event** from the selected forward-facing camera. Count events skipped for
   insufficient video coverage.
4. **Generate and check explanations.** Accept responses that follow the required format and contain a nonblank
   explanation. Retain the original responses and record rejected responses as invalid.
5. **Save the results on the original episode row.** Record the event outcomes, the overall episode outcome,
   and enough information to trace how the explanations were produced.

If the episode set fails its input checks, the run stops before episode processing. If no episodes are selected,
the run reports that there's no work to do. If an individual episode fails preparation, record the error without
calling the model. If one event fails, successful explanations from the same episode remain available. Results
are published together. If interrupted before regrouping, the run may repeat all model calls for episodes without
compatible checkpoints.

## Design specification

### Configure and run the recipe

Use the [versioned pipeline config](pipeline-configs.md) conventions. This example configures one 10 s aligned
source and a bounded initial fragment selection. Shared execution settings use their standard defaults except
for the fragment limit.

```yaml
schema_version: 1
kind: multimodal-alpamayo-coc
input:
  episodes_lance_uri: s3://example-bucket/curated/multimodal-split-aligned/episodes.lance
context:
  camera_key: front_wide
  ego:
    sensor_key: ego
    topic: /ego/pose
    frame: world_enu
    pose_convention: rfu_body_local_enu_v1
selection:
  selected_actions: null
  min_duration_ticks: 10
  min_start_tick: 0
  max_start_tick: null
model:
  variant: qwen3_8_27b_fp8
output:
  result_key: baseline
  tag_camera_key: false
  staging_root_uri: s3://example-bucket/curated/multimodal-split-aligned/staging/multimodal-alpamayo-coc
execution:
  max_fragments: 1
```

The selection block shows the defaults. `null` actions select all 14 currently supported ego actions and
`[]` selects none. Require `min_duration_ticks >= 1` and `min_start_tick >= 0`; reject explicitly reversed bounds.
A null upper bound resolves to `max(min_start_tick, num_ticks - 1)` per episode.
A minimum past the final tick selects nothing.
Rendering exposes these defaults and the resolution rule. Selection occurs before coverage accounting.

Output defaults are `result_key: default`, `tag_camera_key: false`, and a staging root at
`<episodes.lance parent>/staging/multimodal-alpamayo-coc`. The example's `baseline` key and explicit staging URI
are illustrative overrides. Reuse the [caption result-key rules](multimodal-av-captioning.md#public-configuration).
The effective key is `output.result_key`, with `_<camera_key>` appended verbatim when tagging is enabled.
Validate the effective key with the shared pattern. With tagging enabled it would be `baseline_front_wide`. A different
camera or contract requires a distinct effective key once the fields are bound. Reprocessing terminal errors also
requires a fresh key and recomputes the selection, including previously successful episodes.

Provision aligned inputs from the producer revision selected during qualification and use paths visible to the
runtime. Once registered, `cosmos-curator pipeline validate` and `pipeline render` in `tools` check config
structure, numeric bounds and result-key rules, and render defaults without importing `coc_labeling`.
Runtime preflight in the qualified environment requires the installed component and validates action names
against its `EGO_META_ACTIONS`; do not maintain a second action list in Curator's config model.
Implementation must publish the qualified Pixi environment and launch command, including the optional, pinned
component dependency per the [package contract](alpamayo-coc-integration-api.md#packaging-and-adoption).
The command template is `pixi run --as-is -e <qualified-env> run-pipeline multimodal-alpamayo-coc.yaml --json`;
replace `<qualified-env>` with that environment and stage its pinned model assets. Missing `coc_labeling` fails
runtime preflight with a clear missing-component error; structural CLI operations and other kinds remain available.
Keep credentials out of config. The `--json` output exposes the structured run result described below.

Rerun the same configuration and staging root to resume an interrupted attempt. Changed result-defining settings
require a new result key. The run summary extends shared enrichment reporting with episodes and events by status,
events by invalid reason and error type, and exclusion counts.

### Episodes and ego motion

Read qualified, pinned [aligned episode snapshots](multimodal-av-episode-publication.md#episode-clock-and-grid)
in `episodes.lance`. The v1 candidate is `aligned_records.RECORD_SCHEMA_VERSION=3` and
`MEDIA_CONTRACT_VERSION=6` on main, pending frame-mapping qualification of the supported producer/adapter pairing.
Current source-window outputs fail readiness; they require a separate matching, clock and clip-boundary contract.

The operator selects a forward-facing view with `context.camera_key` and confirms its orientation from rig
configuration or trusted metadata. Readiness validates the qualified input versions and requires exactly one
configured camera and one ego descriptor per work row. The pinned inputs must be covered by a qualified producer
or source clock contract placing camera timing and ego `log_time` in the declared common episode clock.
`timestamp_source=sensor` alone does not establish that relationship. Readiness validates the full pinned snapshot
before fragment selection; even with `max_fragments: 1`, a malformed work row elsewhere can fail the run.
A failed readiness check can leave empty nullable output columns.

1. **Read and verify the poses.** Reuse composable `cosmos_curator.sensors` interfaces for Sensor Library
   `EgoTrajectory` and the `foxglove.PoseInFrame` decoder.
   Verify the MCAP hash and declared size against its descriptor. Use only poses present in the verified clip.
   Check `pose_valid` on every decoded row, including any retained predecessor before `start_ns`.
2. **Sample the episode grid.** Use
   `make_ts_grid(start_ns, exclusive_end_ns=exclusive_end_ns, sample_rate_hz=10.0)` for the half-open interval.
   For each tick choose the nearest recorded pose by MCAP envelope `log_time`, within an inclusive 20 ms,
   breaking ties toward the earlier pose. A predecessor, when present and within tolerance, can supply tick zero.
   Require full-grid coverage using in-clip observations and any retained predecessor, without clock conversion,
   fallback or interpolation.
3. **Derive motion at the reported point.** The `rfu_body_local_enu_v1` convention uses right/forward/up body
   axes with +Y forward, local east/north/up world coordinates, and the producer-reported physical point. The
   `EgoTrajectory.frame` label identifies the world frame. Compute heading from the horizontal projection of
   the pose attitude's +Y axis, counterclockwise from world +X. Use those same poses to compute XY velocity
   with `np.gradient(selected_xy, selected_times_s, axis=0)`, using relative seconds
   from their embedded sensor timestamps. Interior derivatives are central and endpoints are one-sided.
   Reject non-increasing selected times. Pass finite `xy`, `heading` and `velocity_xy` arrays on the grid as
   specified by the [component timing contract](alpamayo-coc-integration-api.md#inputs-and-timing).
   Bind the horizontal-forward degeneracy threshold in the motion policy and result contract.

Use the producer-reported point without automatic reference-point correction; qualify it with the source owner,
as a different physical point can change motion-derived event selection.

Start with 10 s episodes; v1 imposes no 10 s cap and allows longer qualified episodes. Otherwise-valid inputs
with `2 <= N < 81` motion ticks yield `no_eligible_events`.

The 20 ms bound spans two nominal sample periods at the ~100 Hz cadence observed in bounded native data and
must be qualified per source.

### Event planning, media and inference

Component planning on prepared motion selects events; camera coverage and request-budget checks determine
which become model requests.

Use one logical `prepare_coc_events()` plan per episode. Use the selected spans, frame ticks and
`excluded_candidates` it returns. [Default timing](alpamayo-coc-integration-api.md#inputs-and-timing) gives each
anchor 2 s of history and 6 s of future context. The final speed sample at +6 s makes 81 ticks the minimum for a
complete window. At 100 ticks, full motion windows fit anchors 20–39 inclusive. At 190 ticks they fit 20–129.
These are coverage opportunities before action selection and camera checks.

Match frames on the qualified aligned producer's presentation-order grid. Every 10 Hz anchor phase must have a
nearest-frame distance within the inclusive provisional 17 ms bound. For each event frame tick, match
`start_ns + tick * tick_period_ns` to the nearest point on the actual clip grid within that bound, breaking ties
toward the earlier frame. Check every requested frame at the clip boundaries. The tolerance bounds grid distance only.
The original source observations can have different timestamps or repeat across aligned frames. A coverage miss
excludes the event.

Run per-event camera-coverage checks only when planning returns events, before opening media. An external index
is read only if the decode adapter consumes it, and is verified against its producer-defined integrity metadata.
Open the MP4 only if events remain after coverage checks, verify its hash and declared size, and check
frame-count agreement and requested frame bounds. Decode each unique selected position once per episode in
bounded chunks, then encode each event's MP4 while preserving ordered frame associations.

The default payload is 16 frames at 2 fps, with the event anchor at video time 2 s. Preserve the component's
ordered messages and grouped ordered user content when filling the video slot and adapting the chat template.
Complete all episode-scoped checks, required frame decoding and event MP4 encoding before any of that episode's
requests enter the processor, so preparation-error episodes make no inference calls. Event MP4s are transient
in-row payloads, dropped before regroup and never published.

Use the `qwen3_8_27b_fp8` binding. Curator versions the generation profile, including structured generation
using `OutputSchema.model_json_schema()`, `fps=2`, `do_sample_frames=False`, `enable_thinking=False` and
`max_tokens=4096`. The [tested Qwen profile](alpamayo-coc-integration-api.md#tested-qwenvllm-configuration)
describes the other decoding settings. The initial versioned model profile fixes `max_model_len=32768`;
there is no independent recipe override. Pin the model and effective processor/chat-template settings and qualify
pixel and context limits for that binding. Before entering the processor, or in its `preprocess` hook, check
that prompt tokens plus the output allowance fit the context. Use the effective processor/tokenizer or a qualified
conservative bound that does not underestimate the request. `build_vllm_transform` has no post-tokenization,
pre-engine hook; with `should_continue_on_error=False`, engine request errors propagate instead of becoming
item outcomes. Bind the budgeting method in the result contract. A fixed over-budget request yields event
`error_type=over_budget` with no engine call. Recognized preseeded failures retain their IDs and diagnostics;
these event-scoped failures preserve successful siblings.

Keep the adopted
[prompt identity and sign convention](alpamayo-coc-integration-api.md#versioned-compatibility-and-prompt-policy).
The computed lateral projection is left-positive and the prompt describes positive as rightward. A wording
correction follows the component's versioned prompt policy.

### Results, acceptance and identity

Enrich the original episode rows, preserving their columns and row count. Own
`alpamayo_coc_{effective_result_key}_{model_key}_v1`, a nullable
`large_list<struct>`, and its `_metadata` companion, a nullable struct. Both fields are null while pending.
Every terminal row has metadata. The example's result field is `alpamayo_coc_baseline_qwen3_8_27b_fp8_v1`.

| Event fields | Type and presence |
| --- | --- |
| `event_id`, `action`, `status` | Required string |
| `start_tick`, `end_tick` | Required int32 |
| `anchor_timestamp_ns` | Required int64, `start_ns + start_tick * tick_period_ns` |
| `explanation`, `generated_text`, `error_message` | Nullable large string |
| `generated_token_count` | Nullable int32 |
| `invalid_reason`, `error_type` | Nullable string |

`action` is the selected span key. For v1, derive `event_id` with `canonical_digest` of the named fields
`episode_id`, `ego_media_sha256` (the selected ego descriptor's `media_sha256`), `tick_origin_ns=start_ns`,
`tick_period_ns=100_000_000`, `action`, `start_tick`, `end_tick`, `kind="multimodal-alpamayo-coc-event"`,
and `event_id_version=1`. Pair the event ID with the result contract digest for result identity.

| Event status | Rule and populated outcome fields |
| --- | --- |
| `success` | Direct JSON parse and `OutputSchema` validation succeed and `ego_behavior_schema.effect_on_ego_behavior` is nonblank. Store it as `explanation`, regardless of generated token count. |
| `invalid` | The generated response fails acceptance. Set `invalid_reason` using the precedence below. |
| `error` | A recognized event-scoped failure prevents usable generation. Set typed `error_type` and nonblank `error_message`. |

Keep the original `generated_text`, non-null for success and invalid outcomes, including an empty generated
string. It is null for event errors, which occur before generation.
Record a nonnegative int32 `generated_token_count` when available; otherwise leave it null.
Other outcome fields are null except as specified for that status.
For rejected output only, a known count at or above `max_tokens` takes precedence as `token_limit`. Otherwise
use `blank` for empty or whitespace-only text or a schema-valid blank explanation, `unparseable` for nonblank
text that fails JSON parsing, and `schema` for parsed JSON that fails `OutputSchema`. The ceiling diagnostic
does not establish the stop reason. There is no repair parser or per-event retry. For labels, flatten the event
list and retain `status == "success"`, preserving `episode_id` and `event_id`.

| Episode status | Rule | Event list |
| --- | --- | --- |
| `success` | All retained events succeeded, with at least one event | Complete |
| `partial` | At least one success and at least one invalid/error | Complete |
| `no_eligible_events` | Planning and applicable coverage checks retain zero events | `[]` |
| `error` | All retained events failed, with metadata error type `AllEventsFailed` | Complete |
| `error` | An episode-scoped preparation failure prevents complete accounting | Null |

The nullable `_metadata` struct has the following children; required means non-null within terminal metadata.

| Metadata field | Arrow type | Nullability / rule |
| --- | --- | --- |
| `schema_version` | int32 | Required; initially 1 |
| `model_id` | string | Required; pinned model identity |
| `model_revision` | string | Required; pinned revision |
| `contract_digest` | string | Required; shared result contract digest |
| `status` | string | Required; episode status above |
| `excluded_motion_count` | int32 | Null iff `events` is null; otherwise nonnegative |
| `excluded_camera_count` | int32 | Null iff `events` is null; otherwise nonnegative |
| `error_type` | string | Nonblank exactly for error episodes; otherwise null |
| `error_message` | large_string | Nonblank exactly for error episodes; otherwise null |

Episode error types use PascalCase condition/exception names such as `AllEventsFailed`; recipe-defined event
codes such as `over_budget` and invalid reasons use snake_case. Preserve shared exception names when reporting them.

The motion count is `len(plan.excluded_candidates)`. The camera count is the number of motion-eligible events
removed by frame coverage (zero if planning returns no events). With complete accounting, retained events plus
the two exclusions equal selected candidates.

Determine the retained event set after camera coverage checks. Preserve camera exclusions and recognized
episode-preparation failures even when no inference requests remain. When accounting is complete, require exactly
one observed outcome per retained planned ID and reject missing, extra or duplicate IDs before checkpointing.
Assemble in plan order. While episode inputs and the component plan are available, check anchor timestamps,
full motion-window bounds, the per-episode resolved upper selection bound and exact candidate/exclusion accounting.
Event status totals equal retained events when accounting is complete. No-work attempts have zero outcome counts.
Null-list preparation failures do not imply zero planned work.

Use shared owned-field metadata and the result contract for identity. Bind the actual component
build (`coc_labeling.__version__` and `coc_labeling.component_source_sha256`), source, motion/clock policy,
selection semantics, camera matching/coverage, timing, prompt/schema identity,
model/tokenizer/processor revisions, media and generation profile, and outcome-changing acceptance limits.
Bind event MP4 codec, pixel format, quality/rate control and PTS cadence plus effective vLLM media-IO settings
in the result contract. Supported runs use a pinned release; follow the
[API's checkout-provenance requirements](alpamayo-coc-integration-api.md#curator-inference-acceptance-and-provenance)
for source builds. Take prompt version and hash from the installed component's `prompt_identity()` at binding time.
Verify each plan, including empty plans, against that identity and abort on mismatch. Validate the shared contract
digest in persisted row metadata when scanning rows for reuse. Shared publication records it in provenance.
Stable event IDs alone do not permit reuse after input or contract changes.

### Failure boundaries

The table classifies readiness, episode-preparation and attempt failures. Event-level request-budget and response
outcomes follow the preceding result rules.

| Failure boundary | Conditions |
| --- | --- |
| Readiness: fail the run through `EnrichmentSpec.validate_input` | Unqualified record/media versions or clock contract; missing/ambiguous configured descriptors; `timestamp_source != "sensor"`; incompatible camera rate/anchor phase; malformed row bounds (`exclusive_end_ns <= start_ns`), fewer than two 10 Hz ticks, or invalid `sampling_fps`/`row_count` and their derived-grid consistency. Evaluate row-grid checks from metadata without opening media artifacts. These fail the whole run, not individual episodes. |
| Episode preparation: terminal `status="error"`, `events=null` | Confirmed missing/corrupt consumed artifacts, invalid MCAP/MP4 decoding, frame-count or grid-to-artifact mismatch, `pose_valid=False`, missing motion-grid boundary/tolerance coverage, non-increasing selected embedded timestamps, or degenerate horizontal forward projection. |
| Attempt failure: raise and retain compatible recovery state | Exhausted media transport retries, systemic media failures, tunable execution-limit violations, and unrecovered engine, credential or storage failures. Exceeding an immutable descriptor size is an artifact error, not a tunable-limit violation. |

### Checkpoint, replay and publication

The regroup is an observable barrier after the selection's inference. Complete episode results checkpoint only
after inference has passed that barrier and episode assembly has completed. An interruption before the barrier
replays the selection's uncheckpointed event inference on resume. No-event and preparation-error episodes also
wait for regroup and have no early checkpoint guarantee; they make no inference calls. Checkpoint groups
committed after assembly can be reused on resume. Real model replay can produce different text.

Follow the [shared enrichment recovery contract](curator-next-checkpoint-recovery.md#enrichment-publication)
for frozen inputs, compatible checkpoints and atomic publication of the selected fragments. Keep configurable
execution guards for per-episode event/payload work, preparation and regroup memory; these are not semantic caps
and must not silently truncate events.
Apply the failure boundaries above. `execution.max_fragments` bounds only new fragment selection; resumes keep the
frozen selection size. Size the uninterrupted run window for startup, preparation, inference and checkpointing.
Fragment count alone cannot bound bytes, events or runtime.

## Implementation shape

Keep CoC-specific adaptation in the recipe and reuse shared construction, storage and recovery contracts.
The responsibility map is a guide to boundaries, not a required file layout.

| Responsibility | Recipe-owned work | Shared seam |
| --- | --- | --- |
| Configuration and registration | CoC selection, model/profile binding and output keys; lazy optional component imports | Strict pipeline config models and config-derived kind registration |
| Input and motion adaptation | Version/readiness checks, dense motion derivation and declared source conventions | Qualified aligned episode schema and composable `cosmos_curator.sensors` decoding and nearest-pose primitives |
| Event media preparation | Component planning, coverage exclusions, unique frame selection and event MP4 encoding | Existing MP4 index/decode primitives and storage integrity checks |
| Inference binding | Ordered message/media binding, response acceptance and item-error canonicalization | [`build_vllm_transform`](../../../cosmos_curator/next/inference/README.md) with request/response hooks |
| Episode assembly and validation | Expected-event accounting, result schema, rollup and persisted-row validation | Arrow result schemas and shared enrichment validation callbacks |
| Run integration and reporting | Bind identity, ownership, error selector and CoC outcome summaries | `run_enrichment`, checkpoint writer, atomic publisher and shared run reports |

### Input adaptation and shared refactoring

Bind `id_column="episode_id"` and `input_fields` to the qualified aligned episode schema; record the supported
record/media-version and adapter pairing in the result contract.

During implementation, reconcile source, configuration, processor and enrichment APIs with then-current main.
Derive the aligned producer grid with `make_ts_grid` from row `start_ns`, `exclusive_end_ns` and `sampling_fps`;
require strictly increasing entries, agreement with `row_count`, bounds and rate, and qualified frame-by-frame
equivalence to the producer's presentation-order mapping, not merely matching counts. Check all 10 Hz anchor
phases on an extended grid before processing; qualified grid derivation allows coverage checks without media
decoding. Use integrity checks for the qualified producer version and artifacts actually consumed. Whole-MP4 or
selective decoding may be used when it preserves the mapping and bounds; restoring the removed reader is not required.

Use `MediaObjectReader` for compatible bounded reads. Confirmed deterministic `MediaObjectError` failures become
episode preparation errors. Intercept its `MediaSizeLimitError` subtype first: exceeding a tunable execution cap
fails the attempt, while exceeding an immutable descriptor size establishes an artifact error. Exhausted
`MediaTransportError` retries and `MediaSystemicError` fail the attempt; they do not become terminal label rows.

Configure driver access and worker `storage_env_vars` for every consumed media/index location, including remote
media with local table and staging roots, independently of `validate_input` because durable proof may skip that
callback on resume or later selections.

Reuse compatible primitives and make focused shared refactors where they remove actual duplication. Concrete
helper layout and adapter mechanics are implementation choices. Changes to supported input semantics, timing,
acceptance, result identity or replay guarantees require an explicit revision of this specification.

### Processing and result binding

Publication has exactly one terminal result per selected episode: either a newly produced row or a compatible
checkpointed result. Only episodes without compatible checkpoints need processing, including those that make no
inference calls. Only retained events reach the shared processor. Keep checkpoint filtering ahead of expensive work by
rooting each processing path at `ProcessingScope.read()`. The integration prototype used a second read-rooted
branch of per-episode markers, unioned with event outcomes before regroup. Drop media and request payloads before
regroup. Any graph that meets these properties, the post-coverage accounting rules and the specified replay
guarantee is acceptable. Repeated computation of a logical episode plan must agree.

Regroup must receive one logical authoritative accounting record per episode, including `fragment_id`,
`row_offset`, `episode_id`, and either the post-coverage retained event IDs in plan order plus both exclusion
counts, or the preparation failure. Preserve this record even when no requests reach inference. A separate
marker branch may avoid decoding media, but media-branch failures must still reach assembly as episode preparation
errors; provisional markers must not turn those failures or legitimate coverage exclusions into missing-event errors.
The reconciliation and graph topology remain implementation choices.

Size `replica_range` from a justified event-work bound, not directly from `ProcessingScope.selected_rows`, which
counts episodes. Do not call `Dataset.materialize()` to count events inside the checkpointed processing path;
that terminal breaks native job checkpointing. Reuse shared actor-scaling and stage-memory contracts; Ray batching
alone does not bound per-episode preparation or shuffle memory.
For `selected_actions: []`, skip processor construction and model loading while retaining readiness, motion
preparation and accounting, so valid episodes publish `no_eligible_events` and preparation failures remain errors.

Canonicalize recognized preseeded event failures that bypass the response hook. For a `__inference_error__` bypass,
`postprocess` does not run: upstream preparation or `preprocess` must drop `video_data_url` and other transient
media/request payloads while preserving episode/event IDs, physical row addresses and typed diagnostics through
canonicalization. An over-budget bypass retains `error_type="over_budget"` and a nonblank `error_message`.
Apply shared worker/actor recovery; engine failures it cannot recover propagate rather than becoming ordinary
item outcomes.
Build a result dataset whose rows match `ProcessingScope.result_schema`, preserve physical row addresses and
pass it to `scope.write(results)`. Bind `EnrichmentSpec.result_contract` to the specified identity inputs.
`validate_batch` receives only `episode_id` and owned outputs. It checks persisted schema/model/contract identity,
status and field consistency including episode error-field nullability,
unique nonempty event IDs, `(start_tick, end_tick, action)` ordering and configured selection. For each event,
check status/outcome-field nullability, `0 <= start_tick < end_tick`,
`start_tick >= max(min_start_tick, timing.history_ticks)`, `end_tick - start_tick >= min_duration_ticks`,
and `start_tick <= max_start_tick` when explicitly configured. Enforce exclusion-count nullability/nonnegativity
and persisted episode-status rollup consistency with the event list; plan-side accounting belongs to assembly.
Bind `error_column` to the actual metadata field's `error_type` child, following the shared caption recipes.
Its non-null error marker makes shared error counts include `AllEventsFailed` and exclude partial episodes.
Derive episode and event status totals, invalid reasons, error types and exclusions from every terminal work row
in the attempt's selected fragments, including recovered results and excluding unrelated fragments. One option
is a post-publication scan of those fragments on the returned dataset. The shared pending count has snapshot scope.
Return the resolved config, full `result_contract` and CoC breakdown in `PipelineRunOutput.json_payload`,
independently of recovery cleanup. The runtime's `--json` output exposes it for launcher capture; durable retention
beyond stdout belongs to the launcher or orchestrator.

## Integration prototype evidence

Bounded native motion checks covered one source session; shared-builder CPU request and fixed-response replay
checks used prepared inputs outside the supported sensor-clock contract, while earlier GPU inference used
prototype processor construction. These observations informed the integration shape, but do not qualify the
supported input adapter, selected result rollups, pinned runtime or semantic label quality.

## Qualification and limitations

The following gates qualify the implementation; the prototype evidence above does not close them.

| Qualification gate | Required evidence |
| --- | --- |
| Source and motion | Qualify the producer-reported point, `rfu_body_local_enu_v1`, common clock and `log_time` versus capture latency, embedded-time spacing and validity behavior on supported `timestamp_source=sensor` data; assess the 20 ms pose and 17 ms camera bounds. |
| Aligned input adapter | Select the supported producer/version/adapter pairing and establish derived-grid equivalence to its frame-by-frame presentation mapping, including integrity, phase and boundary behavior. |
| Shared inference runtime | Qualify `qwen3_8_27b_fp8` through `build_vllm_transform` on pinned vLLM 0.34.0. Verify the component environment on the driver and every importing planning/acceptance worker, including actor `runtime_env` boundaries; preserve all 16 ordered frames at 2 Hz without temporal resampling. Test a deliberate over-budget request with zero engine calls and successful siblings, event-based replica sizing, bounded preparation/regroup memory, static-empty model bypass and data-dependent zero-event actor startup/GPU cost. |
| Results and recovery | Shared enrichment conformance for success, partial, no-event, preparation-error and all-events-failed rows; verify accounting records and checkpoint filtering on every processing input read path, including unioned branches. Qualify fresh-cluster pre-/post-regroup and worker/engine faults with workload/replay limits, plus local-table/S3-media resume or later selection when durable validation proof skips `validate_input`. |

V1 excludes source-window `multimodal-split` inputs (media contract 10), per-event checkpointing, checkpointing
before the regroup and assembly boundary, multi-camera labeling, lane/map actions, repair prompts and semantic
label acceptance. Domain review and semantic acceptance criteria belong to a separate event-label evaluation,
outside this delivery.

Source media, prompts and responses can contain sensitive location, trajectory or scene information and retain
their original content. Apply the
[caption privacy guidance](multimodal-av-captioning.md#extension-privacy-and-unsupported-behavior).
The recipe performs no anonymization or redaction.
