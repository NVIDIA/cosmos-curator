# Multimodal AV Alpamayo CoC Labeling

This document describes how Curator Next integrates Alpamayo Chain-of-Causation (CoC) labeling through its
[adopted component API](alpamayo-coc-integration-api.md).

## Background and motivation

Alpamayo's CoC workflow uses motion-derived driving actions and surrounding video to generate
explanations of the driving context. Its model-free planning component identifies ego longitudinal and lateral
actions, selects event anchors and context windows, and constructs requests for a video-language model.

Alpamayo maintains the motion rules, event planning, component prompt and response schema; Curator supplies source
preparation, media, inference, response acceptance and publication. Upstream mode uses the Alpamayo prompt and
schema; custom mode reuses the planner/events and supplies Curator-defined instructions and annotation schema.

Curator already manages multimodal episodes and their canonical results. Consuming the component API keeps that
workflow intact while reusing Alpamayo's maintained implementation. It avoids converting episodes into the
standalone workflow's dataset layout, caching and intermediate-file handoffs, or maintaining a separate port.
The API contract owns the detailed component and packaging requirements.

## Goal and scope

The `multimodal-alpamayo-coc` Curator Next recipe turns qualified episode motion and camera
video into traceable, event-associated annotations stored on the original Lance episode rows.

V1 supports one explicitly selected forward-facing camera and ego longitudinal/lateral actions.
Inputs must be qualified, immutable aligned 3/6 snapshots.
Labeling and event execution are independent of the selected model profile. Qwen FP8 is the illustrative
configuration and default; the same pipeline also supports Qwen BF16 and Cosmos3-Nano BF16 profiles.
Additional open models require an explicit adapter profile and their own qualification.

### Why a separate recipe

CoC plans zero or more motion-derived event requests per episode and publishes their individual outcomes.
A separate recipe keeps event selection, labeling and result contracts distinct from
[`multimodal-caption`](multimodal-av-captioning.md), which produces one caption per episode.

The design reuses caption's aligned-input checks and ego reader, sensor sampling and media access,
shared vLLM stages, and enrichment publication/recovery. Event planning, media windows, prompts and
acceptance remain CoC-owned.

## Workflow

1. **Read the vehicle's motion** from the episode.
2. **Find driving events** such as braking or turning using Alpamayo's planning component.
3. **Gather video around each event** from the selected forward-facing camera. Count events skipped for
   insufficient video coverage.
4. **Generate and check annotations.** Upstream mode accepts the adopted nonblank explanation;
   custom mode accepts four strict nullable analyses. Retain each response unchanged as `generated_text`
   and record rejected responses as `invalid`.
5. **Save the results on the original episode row.** Record the event outcomes, the overall episode outcome,
   and enough information to trace how the explanations were produced.

If the episode set fails its input checks, the run stops before episode processing. If no episodes are selected,
the run reports that there's no work to do. Invalid episode media or motion is recorded as an episode error
without calling the model. If an event exceeds the token budget or its response is rejected, successful
explanations from the same episode remain available. Engine failures and exceeded execution limits abort the
attempt. Results are published together. If interrupted before event outcomes are grouped back into episodes,
the run may repeat model calls for episodes without compatible checkpoints.

## Design specification

### Configure and run the recipe

Use the [versioned pipeline config](pipeline-configs.md) conventions and the
[recipe README](../../../cosmos_curator/next/recipes/multimodal_alpamayo_coc_labeling/README.md)
for template generation, runnable examples, model selection and resource controls.

`selection.selected_actions: null` selects all ego actions supported by the pinned component; `[]` selects none.
Require `min_duration_ticks >= 1` and `min_start_tick >= 0`; reject explicitly reversed bounds.
Non-null `selected_actions` lists are deduplicated and sorted for rendered configuration and result identity.
A null upper bound resolves to `max(min_start_tick, num_ticks - 1)` per episode.
A minimum past the final tick selects nothing. Selection occurs before coverage accounting.

Output defaults are `result_key: default` and `tag_camera_key: false`.
Reuse the [caption result-key rules](multimodal-av-captioning.md#public-configuration).
The effective key is `output.result_key`, with `_<camera_key>` appended verbatim when tagging is enabled.
For example, tagging camera `front_wide` with result key `baseline` produces `baseline_front_wide`.
A different camera or contract requires a distinct effective key once the fields are bound. Reprocessing terminal errors also
requires a fresh key and recomputes the selection, including previously successful episodes.

Rerun the same configuration and staging root to resume an interrupted attempt. Changed result-defining settings
require a new result key. The run summary extends shared enrichment reporting with episodes and events by status,
events by invalid reason and error type, and exclusion counts. `alpamayo_coc.error_types`
combines episode and event error occurrences (for example, `AllEventsFailed` and
`over_budget` for the same episode); its sum is not the failed-episode count.

### Episodes and ego motion

Read pinned [aligned episode snapshots](multimodal-av-episode-publication.md#episode-clock-and-grid)
in `episodes.lance`, with `aligned_records.RECORD_SCHEMA_VERSION=3` and `MEDIA_CONTRACT_VERSION=6`.
This is the supported input format, not proof of source qualification; source-owner responsibilities are
described under [V1 limitations](#v1-limitations).
Obtain a qualified 3/6 snapshot from the source owner. `multimodal-split` emits source-window 6/10 inputs,
which fail readiness and require a separate matching, clock and clip-boundary contract.

The operator selects a forward-facing view with `context.camera_key` and confirms its orientation from rig
configuration or trusted metadata. Readiness checks metadata: versions, the `timestamp_source=sensor` marker,
configured descriptors, and grid/rate/phase consistency. It requires exactly one selected camera and
`egotrajectory` descriptor per work row. It does not establish the physical reference point or a common
camera/ego clock; those require source-owner qualification, including the 20/17 ms bounds. Readiness scans the
full pinned snapshot before fragment selection; even with `max_fragments: 1`, a malformed work row elsewhere can fail the run.
A failed readiness check can leave empty nullable output columns.

1. **Read and verify the poses.** Reuse composable `cosmos_curator.sensors` interfaces for Sensor Library
   `EgoTrajectory` and the `foxglove.PoseInFrame` decoder.
   Verify the MCAP hash and declared size against its descriptor. Use only poses present in the verified clip.
   Check `pose_valid` on every decoded row, including any retained predecessor before `start_ns`.
   Require strictly increasing full-clip `align_timestamps_ns` and nondecreasing full-clip
   `sensor_timestamps_ns`. Repeated embedded sensor times may remain in unselected rows; clock resets are unsupported.
2. **Sample the episode grid.** Sample the half-open interval `[start_ns, exclusive_end_ns)` at 10 Hz.
   For each tick choose the nearest recorded pose by MCAP envelope `log_time`, within an inclusive 20 ms,
   breaking ties toward the earlier pose. A predecessor, when present and within tolerance, can supply tick zero.
   Require full-grid coverage using in-clip observations and any retained predecessor, without clock conversion,
   fallback or interpolation.
3. **Derive motion at the reported point.** The `rfu_body_local_enu_v1` convention uses right/forward/up body
   axes with +Y forward, local east/north/up world coordinates, and the producer-reported physical point. The
   `EgoTrajectory.frame` label identifies the world frame. Compute heading from the horizontal projection of
   the pose attitude's +Y axis, counterclockwise from world +X. Use those same poses to compute XY velocity
   using their embedded sensor timestamps. Interior derivatives are central and endpoints are one-sided.
   Reject non-increasing selected times. Pass finite `xy`, `heading` and `velocity_xy` arrays on the grid as
   specified by the [component timing contract](alpamayo-coc-integration-api.md#inputs-and-timing).
   Bind the horizontal-forward degeneracy threshold in the motion policy and result contract.

Use the producer-reported point without automatic reference-point correction; qualify it with the source owner,
as a different physical point can change motion-derived event selection.

Start with 10 s episodes; v1 imposes no 10 s cap and allows longer qualified episodes. Otherwise-valid inputs
with `2 <= N < 81` motion ticks yield `no_eligible_events`.

### Event planning, media and inference

Component planning on prepared motion selects events; camera coverage and request-budget checks determine
which become model requests.

Use one logical `prepare_coc_events()` plan per episode. Use the selected spans, frame ticks and
`excluded_candidates` it returns. [Default timing](alpamayo-coc-integration-api.md#inputs-and-timing) gives each
anchor 2 s of history and 6 s of future context. The final speed sample at +6 s makes 81 ticks the minimum for a
complete window.

Match frames on the qualified aligned producer's presentation-order grid. Every 10 Hz anchor phase must have a
nearest-frame distance within the inclusive provisional 17 ms bound. For each event frame tick, match
`start_ns + tick * tick_period_ns` to the nearest point on the clip's presentation-time grid within that bound, breaking ties
toward the earlier frame. Check every requested frame at the clip boundaries. The tolerance bounds grid distance only.
The original source observations can have different timestamps or repeat across aligned frames. A coverage miss
excludes the event.
For validated aligned 3/6 inputs under `DEFAULT_EVENT_TIMING`, complete motion windows and the grid checks
imply camera coverage, so `excluded_camera_count` is zero.

V1 derives the presentation grid from episode metadata and checks per-event coverage before opening media.
If events remain, verify the MP4's hash and declared size, then decode sequentially to check the complete frame
count. Apply the profile's `video_frame_policy` during decode, shrinking only above-cap frames, and retain each
requested position once per episode under `execution.max_decoded_bytes`. Count each event's effective input,
then encode admitted events' MP4s while preserving ordered frame associations. The external index is qualification
evidence for the producer's grid-to-playback mapping; this consumer does not read it.
The 3/6 descriptors do not certify constant decoded geometry. Require uniform prepared dimensions across
retained frames; a mismatch during decode is an episode-level `EpisodePreparationError` before counting or encoding.

The default payload is 16 frames at 2 fps, with the event anchor at video time 2 s. Preserve the selected mode's
ordered messages and grouped ordered user content when filling the video slot and adapting the chat template.
Complete all episode-scoped checks, required frame decoding and event MP4 encoding before any of that episode's
requests enter the shared vLLM stages, so preparation-error episodes make no inference calls.
Event MP4s are transient and never published.

Resolve an explicit model profile. The labeling mode supplies the
decoding schema: upstream `OutputSchema.model_json_schema()` or custom `StructuredAnnotation.model_json_schema()`.
The model profile supplies processor/chat/media/engine settings, `video_frame_policy` and context/output limits.
All profiles apply CoC's shrink-only frame policy: a 1,572,864-pixel cap, grid 32 and PyAV bicubic interpolation.
The selected model processor applies its own limits during token counting and inference. This spatial policy follows the
[integration API](alpamayo-coc-integration-api.md#outputs).
The resize backend and shrink/floor rule are bound in result identity.
Upstream mode adopts Alpamayo's prompts/schema, not its `qwen_vl_utils` media processing.
Resizing before H.264 encoding can change pixels; PyAV and HF bicubic are not necessarily identical.

All profiles use a 32,768-token context and a 4,096-token output allowance.
Token admission checks that each event's prompt tokens plus output allowance fit the context, using the model
processor on capped decoded frames before encoding. An over-budget event keeps its ID and diagnostic as
`error_type=over_budget`, with no video encoding or engine call; successful sibling events remain available.
The budgeting method is bound in the result contract.

Upstream mode keeps the adopted
[prompt identity and sign convention](alpamayo-coc-integration-api.md#versioned-compatibility-and-prompt-policy).
Its sign limitation is listed under [V1 limitations](#v1-limitations); custom mode uses the signed context below.

### Results, acceptance and identity

`labeling.mode` resolves to `upstream` when the block or mode is omitted.
It controls the task prompt, response schema, acceptance and persisted annotation;
`selection` still controls component-planned events, `model.variant` selects an
explicit runtime profile, and `execution` controls resources/recovery tuning.
Both modes use the same preparation, selection, coverage, media, admission,
shared vLLM, bypass, regroup and enrichment graph, with one generation per event.

Enrich the original episode rows, preserving their columns and row count. Own
`alpamayo_coc_{mode}_{effective_result_key}_{model_key}_v1`, a nullable
`large_list<struct>`, and its `_metadata` companion, a nullable struct. Both fields are null while pending.
Every terminal row has metadata. Upstream example: `alpamayo_coc_upstream_baseline_qwen3_8_27b_fp8_v1`.

| Event fields | Type and presence |
| --- | --- |
| `event_id`, `action`, `status` | Required string |
| `start_tick`, `end_tick` | Required int32 |
| `anchor_timestamp_ns` | Required int64, `start_ns + start_tick * tick_period_ns` |
| `explanation` (upstream only), `generated_text`, `error_message` | Nullable large string |
| `annotation` (custom only) | Nullable struct with four nullable large-string children |
| `generated_token_count`, `prompt_token_count` | Nullable int32 |
| `invalid_reason`, `error_type` | Nullable string |

`action` is the selected span key. For v1, derive `event_id` with `canonical_digest` of the named fields
`episode_id`, `ego_media_sha256` (the selected ego descriptor's `media_sha256`), `tick_origin_ns=start_ns`,
`tick_period_ns=100_000_000`, `action`, `start_tick`, `end_tick`, `kind="multimodal-alpamayo-coc-event"`,
and `event_id_version=1`. Pair the event ID with the result contract digest for result identity.
The event-identity version is also bound in the result contract so derivation changes invalidate recovery compatibility.

| Event status | Rule and populated outcome fields |
| --- | --- |
| `success` | Mode-specific direct JSON acceptance succeeds, regardless of generated token count. Upstream: `OutputSchema` with nonblank `ego_behavior_schema.effect_on_ego_behavior`, stored as `explanation`. Custom: the four-key annotation below. |
| `invalid` | The generated response fails acceptance. Set `invalid_reason` using the precedence below. |
| `error` | A recognized event-scoped failure prevents usable generation. Set typed `error_type` and nonblank `error_message`. |

Keep the original `generated_text`, non-null for success and invalid outcomes, including an empty generated
string. It is null for event errors, which occur before generation.
Record nonnegative int32 `generated_token_count` and engine `prompt_token_count` when available; otherwise
leave them null. Both are null on event errors. The preparation count is transient; over-budget diagnostics
retain it as text, and assembly warns only when both preparation and engine counts exist and differ.
Other outcome fields are null except as specified for that status.
For rejected output only, a known count at or above `max_tokens` takes precedence as `token_limit`. Otherwise
use `blank` for empty or whitespace-only text or a schema-valid blank explanation, `unparseable` for nonblank
text that fails JSON parsing, and `schema` for parsed JSON that fails `OutputSchema`. The ceiling diagnostic
does not establish the stop reason. There is no repair parser or per-event retry. For labels, flatten the event
list and retain `status == "success"`, preserving `episode_id` and `event_id`.
Context exhaustion below the requested output-token limit is not classified separately.

Structural/type errors take `schema` precedence over blank fields; otherwise-valid
objects containing blank strings use `blank`. Rejected-output `token_limit`
precedence remains unchanged.

Custom mode uses the strict Pydantic `StructuredAnnotation` schema with
`extra="forbid"`. All keys are required: `critical_components_analysis`,
`ego_vehicle_motion_analysis`, `trajectory_analysis`, `chain_of_causation`.
Each value is a strict nonblank string or null. Missing/extra keys, non-string
values, non-JSON constants and blanks are rejected; no repair or blank-to-null
coercion occurs. All-null is structurally accepted: success means accepted,
not explained. `annotation` is non-null exactly on successful custom events;
invalid/error events have null annotation. No custom `explanation` is stored.
Persisted validation replays this acceptance and compares the typed annotation.
For causal explanations additionally require non-null `annotation.chain_of_causation`.

Custom mode accepts an optional `labeling.system_prompt` string replacing only the system
message. It must be nonblank and requires a base `output.result_key` not starting with
`default`; upstream mode rejects it. Context, four-field schema, acceptance and persisted
type remain code-owned. The driver resolves the effective text and SHA-256 once for both
request and identity. Packaged instructions bind `prompt_version: structured_v1`; inline
instructions bind `prompt_version: inline`. Only the run summary adds `prompt_source`
(`upstream`, `packaged` or `inline`), alongside the prompt hash.
The `--json` output's `resolved_config` retains inline instructions; the summary exposes
their SHA-256, while Lance rows record the contract digest.

When no override is supplied, `prompts/structured_v1.txt` supplies the prompt bytes. Requests identify the selected
action, its half-open interval in ticks/episode-relative seconds and its anchor. They distinguish supplied observations
from inferred causes, allow unsupported analyses to be null and avoid repeating
computed motion numbers. Field order organizes output; it is not an internal
reasoning trace. Upstream messages and their documented sign limitation remain intact.

The fixed Custom context derives video frame count/rate and relative video/motion endpoints
from public timing/event fields, for packaged and inline instructions alike.
`structured_motion_v1` renders 12 transient scalars from prepared `xy`, attitude
`heading` and `velocity_xy`: longitudinal/lateral velocities at public speed
ticks −2, 0, +6 seconds in each sample's instantaneous heading frame; history
past-to-anchor and future anchor-to-end net XY displacements projected into the
fixed anchor-heading frame; and consecutive wrap-safe heading increments summed
over each interval. Forward/left/left-turn are positive; reverse stays negative,
and stationary heading comes from attitude. No component ego/meta-action text
is parsed as motion evidence. Camera samples end at +5.5 seconds, before the last
motion endpoint. Rendering uses fixed decimals, ties-to-even rounding and normalized negative zero;
these transient motion diagnostics are not published as numeric columns.

Both contracts bind explicit mode/profile, resolved prompt version/SHA-256, response schema and acceptance,
plus the structured motion rendering version where applicable. Changes to the effective schema, prompt or
motion-rendering policy require a new result identity and fresh key. Event IDs remain independent of labeling
mode; component artifact/prompt identity records planner provenance separately from the labeling prompt.
Shared enrichment isolates owned fields/schema/contracts and checkpoints under
the same staging root, allowing both modes to coexist on a table.
Modes can use the same result key; within each mode, prompt or contract changes require a fresh key.

Model profiles bind the registered assets and processor, template, media and engine settings used by preparation,
admission and inference. Additional models need an explicit recipe profile; registration alone does not enable them.
CoC owns its media policy and greedy decoding settings independently of captioning.
Custom summaries count each nullable field over successful events, including
recovered results. Use `events.get("success", 0)` as their denominator; there is no separate
successful-event count. Counts are
presence diagnostics, not semantic-quality measurements.
Literal `"null"` strings remain nonblank strings under acceptance and count as
non-null presence. Structural acceptance and presence do not establish semantic
correctness, and outputs are not silently repaired.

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

Use shared owned-field metadata and the result contract for identity. Bind the installed component
version and source digest, source, motion/clock policy,
selection semantics, camera matching/coverage, timing, prompt/schema identity,
model/tokenizer/processor revisions, media and generation profile, and outcome-changing acceptance limits.
Bind event MP4 codec, pixel format, quality/rate control and PTS cadence plus effective vLLM media-IO settings
in the result contract. The recipe uses the published wheel described under
[Packaging and runtime](#packaging-and-runtime). The installed component supplies the prompt version and hash;
a plan with mismatched component identity aborts the attempt. Persisted results must match the contract digest before reuse.
Stable event IDs alone do not permit reuse after input or contract changes.

### Failure boundaries

The table classifies readiness, episode-preparation and attempt failures. Event-level request-budget and response
outcomes follow the preceding result rules.

| Failure boundary | Conditions |
| --- | --- |
| Readiness: fail the run through `EnrichmentSpec.validate_input` | Unsupported record/media versions; missing/ambiguous selected descriptors; `timestamp_source != "sensor"`; incompatible grid/rate/anchor phase; malformed bounds, fewer than two motion ticks, or inconsistent `sampling_fps`/`row_count`. Checks use metadata without opening media. They do not qualify the physical reference point, common camera/ego clock or 20/17 ms bounds; those remain source-owner responsibilities. |
| Episode preparation: terminal `status="error"`, `events=null` | Confirmed missing/corrupt consumed artifacts, malformed MCAP/MP4 content including corrupt Zstandard chunks or LZ4 frames, frame-count or grid-to-artifact mismatch, unsupported prepared frame dimensions (odd below-cap, zero-floored or inconsistent across retained frames), `pose_valid=False`, missing motion-grid boundary/tolerance coverage, non-increasing full-clip alignment timestamps, decreasing full-clip embedded sensor timestamps, non-increasing selected embedded timestamps, or degenerate horizontal forward projection. |
| Attempt failure: raise and retain compatible recovery state | Exhausted media transport retries, systemic media failures, tunable execution-limit violations, missing runtime dependencies, unexpected decoder/encoder failures, and unrecovered engine, credential or storage failures. Exceeding an immutable descriptor size is an artifact error, not a tunable-limit violation. |

### Checkpoint, replay and publication

New selections default to `execution.max_fragments: 1`; explicit `null` selects all pending fragments.
Resume keeps the saved selection, compatible config and staging root, regardless of a newly supplied fragment limit.
Omitted, empty and partial execution blocks share 1,000-row read-batch/checkpoint defaults.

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

## Implementation overview

The Ray Data plan prepares each episode, expands retained events into requests, runs shared vLLM stages,
and regroups outcomes for complete-episode checkpoints and enrichment publication. Preparation owns motion
derivation, event planning, frame selection and token admission; labeling owns prompts and acceptance.
Model profiles supply matching processor/template settings to admission and inference.

## Packaging and runtime

The `alpamayo-coc` Pixi feature in `dev` and `default` installs the base `coc-autolabeling==2.0.0` wheel
from PyPI, without upstream extras. The recipe requires the qualified component version and source SHA-256;
driver and workers must match that build.
The manifests pin the version and the lockfiles record the wheel URL and artifact hash.

The recipe requires shared vLLM **0.34.0** and registry-pinned model weights and processor assets staged locally;
it performs no runtime model downloads. Use the default runtime image with `libopenh264` for event preparation.
The `tools` environment can template, validate and render configuration without the component.
See the [recipe README](../../../cosmos_curator/next/recipes/multimodal_alpamayo_coc_labeling/README.md)
for installation and execution instructions. Component, model and runtime identities are bound to results.

Preparation and inference workers must run compatible `default` environments and access the same staged
model path, including processor/tokenizer files. Missing worker-local assets abort the attempt;
driver validation does not establish worker availability.

## V1 limitations

- **Input scope.** Aligned 3/6 episodes, one forward-facing camera, and ego longitudinal/lateral actions.
  Source-window 6/10 inputs, multi-camera labeling and lane/map actions are unsupported. The source owner must
  establish the physical reference point, axes and camera/ego clock alignment required by the input contract.
- **Label quality.** Acceptance checks response structure and required content; it does not assess semantic
  correctness. Responses are retained without repair prompts.
- **Known upstream prompt issue.** Motion uses left-positive lateral values, while the upstream prompt describes
  positive as rightward. The recipe preserves the component's prompt.
- **Recovery.** Checkpoints contain complete episodes after regroup. Interruptions before checkpointing can
  replay inference.
- **Runtime.** Event preparation requires `libopenh264`, available in the default runtime image and omitted
  from the royalty-free redistributable image.
- **Preparation scaling.** CPU tasks perform whole-object reads and keep per-process processor caches.
  CPU/memory reservations guide scheduling but impose no separate preparation I/O/concurrency cap.
  Fragment count alone does not bound concurrent episodes or memory use.

Source media, prompts and responses retain their original scene/trajectory content. Apply the
[caption privacy guidance](multimodal-av-captioning.md#extension-privacy-and-unsupported-behavior);
the recipe performs no anonymization or redaction.

## Future enhancements

- **Shared model-family settings.** Consolidate architecture and template/prefill settings across
  multimodal-caption and CoC while keeping recipe policies local. Keep reviewed profiles as the accepted list,
  with explicit opt-in and CPU compatibility checks for unlisted models; bind resolved assets/settings into
  each run's result identity and track GPU evidence separately.
- **Shared input helpers.** Extract the directly reused caption input validation and ego-context configuration
  into shared code.
- **Media and memory.** Reduce payload copies and preparation memory through binary-video or decoded-frame
  handoff, reusable preparation workers, or streaming/disk-backed decode.
- **Token admission.** Reuse the processor in shared vLLM stages for counting; explore cheaper fast paths
  with a proven safe fallback to exact processor counting.
