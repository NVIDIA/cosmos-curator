# Multimodal AV Captioning

Start with [`multimodal-caption`](../../../cosmos_curator/next/recipes/multimodal_caption/README.md) to caption indexed
episodes produced by [`multimodal-split`](../../../cosmos_curator/next/recipes/multimodal_split/README.md).
Each invocation selects one camera and can optionally include recorded Ego-trajectory context. Run separate
configurations for additional cameras or context variants.

For one joint caption combining synchronized camera views, use the separate
[`multimodal-multiview-caption`](../../../cosmos_curator/next/recipes/multimodal_multiview_caption/README.md) recipe,
which currently supports `video_only` with `qwen3_8_27b_fp8`.

## Summary

`multimodal-caption` enriches the canonical `episodes.lance` table produced by
[`multimodal-split`](../../../cosmos_curator/next/recipes/multimodal_split/README.md). Splitting and captioning are
independently runnable: captioning selects one explicitly configured camera from each complete episode row and never
rediscovers sessions or reassembles camera sets.

The separate [`multimodal-embedding` recipe](multimodal-av-video-embedding.md) adds camera video vectors; its documented
workflow still requires the earlier aligned episode format. It reads camera MP4s directly, so caption results and
Ego prompt context are not inputs to those vectors. The
[historical aligned end-to-end guide](../guides/multimodal-av-e2e.md#historical-aligned-workflow) retains that earlier
embedding workflow and its example configs.

Each invocation selects a model, context, prompt, and result identity. Model and context are independent selections:

| Axis | Supported values | Owner |
|---|---|---|
| Model | `qwen3_8_27b_fp8`, `qwen3_8_27b`, `cosmos3_nano`, `cosmos3_super` | Recipe-owned model runtime |
| Context | `video_only`, `ego_trajectory_summary`, `ego_trajectory_absolute_poses`, `ego_trajectory_absolute_poses_with_relative_motion` | Context representation and default prompt |
| Prompt/result | Required `default` or `custom` prompt selection; `output.result_key` defaults to `default` | Caller |

Prompt selection and result identity are per-invocation settings, so each model/context combination can publish
multiple independently keyed field pairs.

There is no model/context pair registry. Any supported model may be combined with any context. Qwen samples video at 2 FPS;
`cosmos3_nano` and `cosmos3_super` share the same runtime binding: 4 FPS video sampling, the native Cosmos3 vLLM
executor, and a closed-reasoning assistant prefill. Each model binding owns its fixed 32,768-token model-length
ceiling. Contexts do not own or configure model runtime.

Tensor parallelism defaults to 1 and remains configurable through `execution.tensor_parallel_size`. Callers choose GPU
placement and batching. Configuration values are validated, but the recipe does not check whether the selected model
and execution settings fit available GPU memory.

The recipe shares `video-caption`'s complete-MP4 media fetch and Ray Data LLM plan and uses
[shared enrichment](curator-next-checkpoint-recovery.md#enrichment-publication) for checkpointing, staging,
recovery, and atomic publication. Caption fields, Arrow metadata, normalized contracts and digests, model settings,
prompts, context serialization, and alignment tolerances retain their existing identities.

## Context modes

All four context modes caption the selected camera video. The three Ego modes additionally use deterministic,
recipe-owned preprocessing to derive canonical trajectory context from the episode-level `egotrajectory` MCAP
produced by `multimodal-split`. This gives the model information about the Ego vehicle's motion without requiring it
to infer that context from video alone.

`video_only` sends the selected complete camera MP4 with this context-owned default prompt:

```text
Elaborate on the visual and narrative elements of the video in detail.
```

The summary and absolute-only modes use the same driving-oriented default prompt, followed by exactly one literal
`{ego_trajectory_context}` sentinel:

```text
The video depicts the view from a camera mounted on a car as it is driving. Pay special attention to the motion of the cars, including the primary car whose point-of-view we observe in the video. Also note important factors that would relate to driving safety like the relative positions of pedestrians, lane markers, road signs, traffic signals, and any aggressive driving behavior of other vehicles. Also pay attention to interesting landmarks and describe them in detail.

Ego trajectory context for this episode (duration is the full episode span; motion covers only the recorded in-span poses):
{ego_trajectory_context}
```

The adapter replaces that literal sentinel once with canonical JSON. It does not use Python format-string rendering,
so unrelated braces remain unchanged.

The three Ego representations share the same decoder, qualification, and numeric summary:

- `ego_trajectory_summary` serializes `frame`, `representation_version`, and `summary` only.
- `ego_trajectory_absolute_poses` adds one `samples` item per qualification request. Each item contains
  `relative_time_ns`, `requested_align_timestamp_ns`, `position_m`, and `orientation_xyzw`.
- `ego_trajectory_absolute_poses_with_relative_motion` retains those absolute samples and summary and adds a
  `relative_motion` object to every sample, with `forward_m`, `left_m`, `up_m`, and `heading_change_deg`.
  It has its own default prompt explaining the relative fields and the limitations below. Custom prompts remain
  available with exactly one literal `{ego_trajectory_context}` sentinel.

Summary metrics use every recorded pose whose `sensor_timestamps_ns` lies in the half-open episode span, in measurement order.
`path_length_m` is the sum of the 3D Euclidean distances between consecutive in-span positions;
`net_displacement_m` is the 3D Euclidean distance from the first in-span position to the last. Both are zero when the
span contains one recorded pose. Path length is sensitive to recording rate and pose noise, so it is descriptive rather
than a trajectory-precision or quality measure. The summary describes the native decoded artifact; it does not infer
missing poses, classify motion, or assume a vehicle-forward axis.

All Ego modes perform the same fixed-grid qualification. Summary mode omits the `samples` array; pose modes
serialize the nearest qualified pose for every request. In each absolute sample, `relative_time_ns` and
`requested_align_timestamp_ns` describe the requested grid instant, not an observed source-pose timestamp. The
associated position and orientation come from the nearest recorded pose within `context.ego.max_delta_s`.

### Absolute poses with relative motion

The absolute poses with relative motion context requires `context.ego.pose_convention: rfu_body_local_enu_v1`.
This declares that source quaternions rotate reported body axes (+X right,
+Y forward, +Z up; left is -X) into local east/north/up (ENU) coordinates.
`context.ego.frame` and `EgoTrajectory.frame` label the world frame; they do
not identify which body axis points forward. Neither a `PoseInFrame` message
nor direction of travel alone establishes that convention. Declare it only
for sources whose producer provenance establishes it; other sources need
separate qualification. The recipe does not verify provenance or recover it
from split media.

The origin is the recorded pose selected for the first qualification request inside the episode. All four origin values are zero.
Project its body-forward direction onto the horizontal ENU plane, normalize it, and use that fixed direction for
`forward_m`. The horizontal direction 90 degrees to its left defines `left_m`; `up_m` follows ENU +Z.
Pitch and roll do not rotate height into forward or lateral displacement. No particular ENU anchor location is required.
Origin subtraction removes a common translation; independently exported tangent frames can still have different orientations.

These are displacements of the producer-reported sensor output point, not a camera, axle, or vehicle centre.
The context applies no calibration or output-point correction. Reported body heading approximates vehicle heading
and does not describe camera direction. Lateral displacement is approximate and can be sensitive to small heading
errors. A negative `forward_m` means the reported point is behind the origin along the initial forward axis.
Reversing or position noise, including GNSS noise, can produce this, but the sign alone does not establish that
the vehicle reversed or indicate its current direction of motion.
Displacement is not distance travelled.

`heading_change_deg` comes from each pose's attitude-derived horizontal forward direction, including at standstill.
It is left-positive offset from the initial heading in `[-180, 180)`, not accumulated turning. A heading can return
toward zero after a turn. Source quaternions are normalized only for derivation; copied absolute values remain exact.
An undefined horizontal heading (projected unit-forward norm at most `1e-8`) produces a deterministic episode item
error with a safe diagnostic. Invalid source values or non-finite derived values also fail that episode.

Derived displacement uses Python float rounding to three decimal places and heading to one decimal place, with
positive numeric zero and heading wrapping after rounding. Decimal precision, the minimum horizontal heading norm,
and the effective convention are bound into the normalized caption contract and its digest.
`representation_version` remains 1; the distinct
context name provides independent fields, workspace, publication, and reuse identity. The metadata struct is unchanged.
Removing `relative_motion` from each sample reproduces the absolute-only payload for the same input.

Episode duration covers the full episode. Summary motion metrics use only recorded in-span poses;
`net_displacement_m` uses the first and last of those poses. Relative displacement uses qualified grid poses,
using the observations retained inside the episode. The final request in a 10-second episode is at 9.5 seconds. The summary
`net_displacement_m` and the magnitude of the final relative displacement may differ because their start and end
poses can differ. No velocity, acceleration, motion classification, video-frame alignment, or claim of improved
caption quality is included.

This context uses the following default prompt:

```text
The video depicts the view from a camera mounted on a car as it is driving. Pay special attention to the motion of the cars, including the primary car whose point-of-view we observe in the video. Also note important factors that would relate to driving safety like the relative positions of pedestrians, lane markers, road signs, traffic signals, and any aggressive driving behavior of other vehicles. Also pay attention to interesting landmarks and describe them in detail.

Ego trajectory context for this episode. Duration covers the full episode. Summary motion metrics use only poses recorded within it.
Absolute position_m and orientation_xyzw are the reported source pose. Relative motion is measured from the origin: the first selected pose within the episode. All four origin values are zero. forward_m and left_m are metres along fixed horizontal axes set by the origin's attitude-derived forward heading; up_m is metres along local ENU up, without pitch or roll rotation. These values describe displacement of the reported sensor output point, not a camera, axle, or vehicle centre, and are not distance travelled. left_m is approximate and can be sensitive to small heading errors. A negative forward_m means the point is behind the origin along the initial forward axis. Reversing or position noise can cause this, so the sign alone does not establish that the vehicle reversed or indicate its current direction of motion. heading_change_deg is the offset in reported body heading from the origin, positive to the left, wrapped to [-180, 180) degrees; it is not accumulated turning and remains defined when stationary if the horizontal heading projection is valid. Reported body heading approximates vehicle heading and is not camera direction. The summary net_displacement_m uses the first and last recorded poses within the episode. Its value may differ from the magnitude of the final relative displacement because their start and end poses can differ.
{ego_trajectory_context}
```

## Input and source binding

The input must be a canonical episode table with globally unique `episode_id` values and the current record and media
contract versions. Every invocation requires one non-empty `context.camera_key`. When the caption field pair is
unregistered, preflight scans the complete table and resolves exactly one matching descriptor from every row's complete,
lexicographically serialized `camera_media` list. For `video_only`, the camera-resolution scan reads `episode_id` and
`camera_media` but does not scan `sensor_media`; separate base-schema and global-identity checks validate the contract
versions and episode IDs. Missing or duplicate camera descriptors fail without claiming the result namespace.
After successful preflight, shared enrichment registers the caption fields and pins its input snapshot. Pinned
validation and reuse of validation evidence follow the [recovery contract](#result-contract).
Its execution projection then carries `materialization_digest` with the selected camera binding.

`materialization_digest` binds the complete published episode artifact set: every camera MP4 and timing sidecar plus
every planned non-camera sensor MCAP. The selected camera's `media_sha256` and, for Ego modes, `ego_media_sha256`
identify the exact artifacts consumed by this invocation. The composite digest and per-artifact hashes therefore serve
different, complementary scopes.

The selected MP4 is checked against its exact byte size and SHA-256 using this processing source binding:

```text
(episode_id, materialization_digest, camera_key,
 media_location, media_size_bytes, media_sha256)
```

Terminal metadata persists `episode_id`, `materialization_digest`, `camera_key`, and `media_sha256` as camera
source-binding evidence. Media location and size are transient processing columns and are not retained in canonical
staged results.

All Ego modes also resolve exactly one `egotrajectory` descriptor and validate the episode's declared
`timestamp_clock` and positive duration. Preflight does not fetch media. Execution carries the canonical episode
metadata, verifies media and index checksums, and requires all indexed measurements to lie in
`[start_ns, exclusive_end_ns)` after any explicit clock mapping. Indexes are required and are never rebuilt here.
The materialization digest binds both the media and index bytes for recovery.

Both `sensor` and `container_pts` episode timestamp sources are supported. The timestamp-source label does not
establish synchronization: each index declares its source clock, and the episode declares the requested clock.

## Sensor decoding, clocks, and sampling

Camera selection composes `Mp4Container`, `CpuVideoDecoder`, `Sensor`, and `NearestTimestampSampler`. The standalone
index supplies the original frame times, independently of the encoded MP4's playback PTS. Sampling uses the selected
model's `video_fps` and the inclusive `context.camera_max_delta_s` bound. Selected frames are encoded as
transient model input. The source MP4 remains unchanged.

Trajectory selection composes `McapContainer`, `ProtobufDecoder`, `Sensor`, and `EgoTrajectorySampler`.
`context.ego.protobuf_mapping` accepts the `foxglove.PoseInFrame` preset, the
`cosmos_curator.sensors.egotrajectory.v1.EgotrajectorySample` preset, or an inline field mapping into `EgoTrajectory`.
`schema_name` can additionally assert the expected embedded schema. Presets assert their own schema names.

The mapped `sensor_timestamp_ns` defines measurement time. Ordinary reads preserve supplied alignment values or
default them to sensor time; sampling assigns its requested grid to `align_timestamps_ns`. MCAP `log_time_ns` remains
recorder metadata and never selects poses or defines summary membership.

`context.ego.clock`, when supplied, asserts the source clock declared by the MCAP index. It does not perform a
conversion. When a source clock differs from the episode's `timestamp_clock`, select an explicit named mapping with
`context.ego.clock_mapping` or `context.camera_clock_mapping`. Top-level `clock_mappings` supports `paired_values`
and connected `chain` declarations using the sensor library's `ClockMap` and `ClockMapChain`. For example:

```yaml
clock_mappings:
  gps_to_ptp:
    kind: paired_values
    source_clock: gps_reference
    target_clock: ptp_shared
    source_timestamps_ns: [10000000000, 20000000000]
    target_timestamps_ns: [30000000000, 40000000000]
    max_extrapolation_ns: 1000000000
# Select this map with context.ego.clock_mapping: gps_to_ptp.
```

Correspondences are caller-supplied evidence. No mapping is inferred from recorder timestamps, numerical proximity,
or a nearest-sample tolerance. Extrapolation is disabled unless a paired map declares `max_extrapolation_ns`,
measured beyond its recorded endpoints in its source clock. Chains enforce each step's allowance; measurements
that remain unsupported fail preparation rather than being silently omitted. Clock declarations, mapping
values/chains and extrapolation limits, decoder mapping digest, and sampling policy are bound into result identity.

### Timestamp tolerances

`context.camera_max_delta_s` defaults to 0.05 s, and `context.ego.max_delta_s` defaults to 0.02 s.
The existing `clock_mappings`, `context.camera_clock_mapping`, `context.ego.clock` and
`context.ego.clock_mapping` keys remain unchanged. CoC uses the same tolerance fields with a
[different camera default](multimodal-av-alpamayo-coc-labeling.md#configure-and-run-the-recipe).

Nearest selection applies tolerances after clock mapping, in the episode's `timestamp_clock`.
Bounds are inclusive; ties choose the earlier measurement; zero requires an exact timestamp.
Seconds must be finite, nonnegative and less than `9.2e9`, and are rounded to integer nanoseconds using
the same conversion for execution and result identity. Video-only contexts have no ego settings.
An uncovered camera request records a terminal error for that episode and allows other episodes to proceed.

The camera-bound contract fields change the digests for all caption variants compared with earlier unbounded
selection. Choose a fresh result key; workspaces are already isolated by caption field and contract digest within
the staging root. Earlier captions remain readable under their original keys. The default ego tolerance remains
0.02 s. Effective nanosecond tolerances are included in the result contract.

### Ego context qualification

Ego context version 1 requires:

- an episode duration of at most 10 seconds;
- at least one recorded pose in the half-open episode span;
- strictly increasing measurement times and `pose_valid == true` for every decoded row;
- requests at `episode_start + k * 500 ms` while the request remains before `exclusive_end_ns`; and
- nearest recorded poses within `context.ego.max_delta_s`, without interpolation or observations outside the episode.

The summary counts recorded measurements in the episode and computes their path length and net displacement.
Sampling uses the original sensor independently of that summary. The recipe does not infer a physical coordinate
convention from `frame`; relative-motion context still requires `pose_convention: rfu_body_local_enu_v1`.

Invalid table identity, unsupported versions, missing or duplicate selected descriptors, and invalid or over-limit
spans fail preflight. Missing/corrupt media or indexes, decode errors, invalid poses, and sampling failures become an
error for the affected episode. Shared storage/runtime failures abort the phase. Only the current splitter contract
(record schema 6, media contract 10) is supported; earlier episode formats must be regenerated.

## Public configuration

Configuration is strict and versioned; unknown fields are rejected. Context and prompt mode are required. The model is
optional and defaults to `qwen3_8_27b_fp8`; the whole output block is optional for a default-prompt run and resolves to
`result_key: default`, `tag_camera_key: false`, and the derived staging root. Omitting output, writing `output: {}`,
and writing the explicit default resolve identically on both single-camera and multicamera tables. The block, key,
and tagging flag are not nullable.

A complete default-prompt invocation is:

```yaml
schema_version: 1
kind: multimodal-caption

input:
  episodes_lance_uri: s3://example-bucket/curated/multimodal-split/episodes.lance

context:
  variant: ego_trajectory_summary
  camera_key: front_wide
  ego:
    sensor_key: ego
    topic: /vehicle/pose
    frame: world

model:
  variant: qwen3_8_27b_fp8

inference:
  prompt:
    mode: default

execution:
  storage_profile: default
```

`cosmos-curator pipeline render <config>` shows `output.result_key: default` and `output.tag_camera_key: false`
when a default-prompt configuration omits them.

A complete invocation for absolute poses with relative motion is:

```yaml
schema_version: 1
kind: multimodal-caption
input:
  episodes_lance_uri: s3://example-bucket/curated/multimodal-split/episodes.lance
context:
  variant: ego_trajectory_absolute_poses_with_relative_motion
  camera_key: front_wide
  ego:
    sensor_key: ego
    topic: /vehicle/pose
    frame: clip_local_enu
    pose_convention: rfu_body_local_enu_v1
model:
  variant: cosmos3_nano
inference:
  prompt:
    mode: default
execution:
  storage_profile: default
```

The existing summary and absolute-only configurations omit `pose_convention` and reject it as an extra field.
The `video_only` configuration omits the entire `ego` block. The four contexts run in separate invocations and retain
independent caption/metadata field pairs; there is no multi-context invocation or relative-only variant.

A custom context-free prompt can use an opaque result identity such as `safety_focus`; that is an example result key,
not a context variant or preset:

```yaml
schema_version: 1
kind: multimodal-caption

input:
  episodes_lance_uri: s3://example-bucket/curated/multimodal-split/episodes.lance

context:
  variant: video_only
  camera_key: rear

model:
  variant: cosmos3_nano

inference:
  prompt:
    mode: custom
    template: >-
      Describe the driving scene visible from this camera, including safety-relevant motion.

output:
  result_key: safety_focus

execution:
  storage_profile: default
```

`output.result_key` is the base label for an independently retained caption result. It defaults to `default` and must
match `^[a-z][a-z0-9_]{0,47}$`. Default prompt mode may use any valid base key. Default-prefixed keys are reserved for
default-prompt results; they do not reserve a key for a particular camera. Custom mode requires an explicit base key
that does not start with `default`, rejecting `default`, `default_front_wide`, and `defaulted` before tagging,
registration, or recovery. Published results remain readable; custom-prompt configurations using default-prefixed
base keys cannot resume or publish additional results under those keys.

With `output.tag_camera_key: false` (the default), the effective key is the literal base key. With tagging enabled,
it is `<result_key>_<camera_key>` using exact configured strings: base `default` and camera `front_wide` produce
`default_front_wide`. Tagging always appends, even if the base already contains the camera name. The effective key
must match the same pattern and 48-character limit. Cameras containing uppercase letters, dots, dashes, or names
too long for the composed key require tagging off and an explicit valid result key; names are never slugified or
truncated. Resolved configuration preserves the base and flag, so reloading cannot append twice.

Custom `video_only` prompts contain zero literal `{ego_trajectory_context}` sentinels. Custom Ego prompts contain
exactly one. A custom template is persisted byte-for-byte after YAML parsing, so scalar folding, indentation, and
chomping affect result identity.

Prompt mode is provenance in resolved configuration only. The exact resolved, unrendered prompt
template—not the mode—is persisted in terminal metadata and bound into the normalized contract and its digest.

`output.staging_root_uri` defaults to `<episodes.lance parent>/staging/multimodal-caption`. Model weights must already
exist under the standard model mount on every inference worker; the recipe never downloads them. Cosmos3 Nano and
Super use their pinned BF16 registry entries, are outside the default weight set, and must be staged explicitly when
used. Download the selected Cosmos3 model:

```bash
pixi run --as-is model-download --models cosmos3_nano
pixi run --as-is model-download --models cosmos3_super
```

## Result contract

Each invocation owns one nullable caption field and one nullable metadata field:

```text
caption_{context_variant}_{effective_result_key}_{model_key}_v1
caption_{context_variant}_{effective_result_key}_{model_key}_v1_metadata
```

For example, the default Qwen FP8 summary fields are
`caption_ego_trajectory_summary_default_qwen3_8_27b_fp8_v1` and its `_metadata` sibling. The same result key can coexist
across contexts because the context is part of the field name. Different effective keys create distinct field
namespaces and contract digests even for identical prompts.

Opt-in tagging is the camera-naming exception: the camera appears through the effective result-key segment, with
no separate camera axis in the v1 formula. The selected camera remains in terminal metadata and the normalized
contract. Model and context already distinguish results; retaining another same-model/context result requires a new
key rather than another episode row. See the [end-to-end guide](../guides/multimodal-av-e2e.md).

Reusing `(table, context_variant, effective_result_key, model_key)` with another camera, prompt, model revision, or
context setting fails before inference or episode-result publication, even if registered fields still contain null
values. The multimodal consumer preserves the original diagnostic and suggests a new result key or enabling camera
tagging; if tagging is enabled, it suggests a new base key. Collision classification uses both fields' schema metadata,
without inspecting rows or guessing which input changed. Partial field pairs and unrelated schema errors keep their
original diagnostics. No retry under another key or replacement occurs. Ambiguous concatenations such as base `a_b`
with camera `c` and base `a` with camera `b_c` are protected by the same full-contract check.

The normalized contract binds result key, context, camera, exact model identity and precision, unrendered prompt,
resolved message, sampling and model runtime, logical result schema, terminal policy, and all applicable Ego source and
representation values. Its digest is attached to both registered top-level fields.

The normalized contract and row metadata use only the effective key as `result_key`; the recovery workspace binds
that contract and its digest. The effective key is no longer a standalone transaction property: shared transactions
identify the field set and contract digest, as described below. The run summary records `base_result_key`,
`tag_camera_key`, and effective `result_key`. Base and flag are configuration provenance, excluded from row metadata,
transaction properties, and contract identity.
A manually named key and a tagged key resolving to the same effective key recover the same matching contract.

Terminal metadata repeats the direct result, context, camera, model, prompt, and contract identifiers. Ego metadata
also carries representation version, frame, cadence, maximum delta, sensor identity and hash, decoder-mapping digest,
and the canonical context digest. Terminal states are `success`, `truncated`, and `error`.

An item-scoped error leaves the caption null and records `status: error` with non-empty `error_type` and
`error_message` values in terminal metadata. For current item-scoped Ego failures, `context_digest` is null because
camera fetch, Ego fetch, decoding, pose validation, and alignment occur before context construction completes.
Multimodal preparation, inference, shared-storage, and runtime failures abort the attempt rather than producing terminal
item rows.

The shared workspace binds the input table, immutable input file layout, exact output schema, normalized contract,
and saved whole-fragment selection. Execution tuning and disjoint output writes do not change compatibility.
One active writer owns each caption pair and its workspace. Each nonempty selection publishes in one atomic
result commit, preserving base and disjoint CoC columns; field registration is separate. By default,
`execution.max_fragments: null` selects all pending fragments. A positive cap publishes a smaller selection sooner;
rerun while `remaining_fragments > 0`. This count covers the input snapshot pinned for that run. If the episode
producer appends during captioning, run again after those appends are visible, even if the previous run reported zero.
Retuning the cap never changes a saved selection.
The generated template intentionally sets `max_fragments: 1` for a bounded first run; remove it or set it to null
to select all pending fragments. `execution.publication_memory_gib` is inherited from shared enrichment (default
8 GiB per fragment-preparation task); size it for one fragment's staged results. This tuning does not affect identity.

Every invocation requires storage format `2.2` and validates required fields by name, including their exact types,
nullability and metadata. Base-field order and unrelated columns do not restrict enrichment. Before first registration,
readiness preflight rejects a wrong camera/Ego selection so invalid input cannot claim digest-bound result fields.
Shared execution then registers the fields, pins a snapshot and validates unique episode IDs, readiness and existing
terminal source bindings unless matching input-validation evidence exists. This second validation covers the actual
pinned input, including any intervening appends. Binding checks compare episode ID, materialization digest, camera
key/hash, and applicable Ego sensor key/type/hash. Terminal `success`, `truncated`, and `error` values are reused.

After shared publication records validation evidence, unchanged inputs can reuse those source-binding checks,
including checks of compatible legacy results. Publication receipts separately let completed shared fragments skip
output-value scans. Legacy fragments without receipts still undergo output-value scans to establish completion;
input proof alone does not skip them. An unchanged, fully receipted rerun skips input SQL and output-value scans
and performs no inference. Appends invalidate input-validation evidence, so source-binding validation rechecks populated
results while filtering pending rows out of the binding scan. Input rewrites also invalidate the evidence and are
unsupported for recovery. Local tables discover S3 access from the selected camera/Ego descriptors' media and index
locations even when durable proof skips readiness.

At cutover, stop the legacy writer for the pair. Published post-alignment captions can be reused after binding
validation. Older incompatible-digest fields remain readable; new captions require a fresh result key.
Restart unpublished work in the shared namespace with recomputation: legacy checkpoints, Parquet, and Phase A markers
are not imported. The staging root can be reused because namespaces differ. Retain old artifacts for operator cleanup.
Replace `execution.parquet_rows_per_file` with `execution.rows_per_checkpoint` (default 1000, formerly 4096).
Transaction properties now use shared `kind`, `field`, and `contract_digest` keys plus publication receipts and
validated-input evidence; JSON and CLI results use the shared selection, error, timing, and cleanup summaries.

**Planned compatibility retirement:** The current caption result-field contract is targeted for retirement in the first
release after January 31, 2027. The planned cutover will retire caption's extra field-level
`cosmos_curator.contract_digest` binding and compatibility with existing caption/metadata pairs; shared owner/field-set
metadata will remain. Further caption enrichment will require fresh pairs, including for results written by the current
`multimodal-caption` recipe. Existing columns will remain readable. Detailed transition instructions will be published
before the cutover release. Caption retirement does not depend on embedding's migration.

Successful runs log the complete structured summary; the module CLI also prints it as JSON. Shared summary keys
describe input, selected and remaining rows, selected and remaining fragments, terminal `errors`, processed rows,
phase timings, processing statistics and
`cleanup_complete`. Recipe additions identify the episode table/version, base and effective result keys, camera tag,
caption and metadata fields, caption contract digest, context variant, camera and model key.
`terminal_counts` retains success/truncated/error counts for this attempt's selected fragments, including recovered
results; it does not count earlier completed fragments. Both retained `selected_fragments` and `terminal_counts`
now describe only the shared selection, rather than the legacy attempt's complete-plus-pending fragments.
The success/truncated split exposes truncation even when shared `errors` is zero. Reporting reads only the nested
status field from selected fragments after publication.
Transient storage failures retry the entire status-count read within `execution.commit_attempts`, without repeating
publication or accumulating partial counts. Invalid terminal statuses and absent selected fragments raise validation
errors without retrying. If reporting exhausts its storage retries, the invocation fails after results have been committed
and workspace cleanup has been attempted; that failure does not roll back publication.

JSON consumers must replace the legacy fragment counters (`pending_fragments`, `skipped_complete_fragments`,
`published_fragments`, `already_committed_fragments`) with shared `selected_fragments`, `remaining_fragments` and
`selected_rows`; these describe atomic selections rather than individual commits. `attempt_version` is removed;
`episodes_lance_version` identifies the resulting table version. `model_id`, `model_revision`, `model_precision`,
`prompt_mode` and `prompt_template` are removed from the summary; exact model and prompt provenance remain in the
normalized result contract and terminal metadata.

Local sanity evidence covers only the exercised inputs and runner; it does not establish release or managed-Ray
deployment qualification.

## Extension, privacy, and unsupported behavior

Joint multi-camera captions belong to the dedicated [multimodal-multiview-caption recipe](../../../cosmos_curator/next/recipes/multimodal_multiview_caption/README.md).
Audio, deriving clock correspondences from recording-specific evidence, new Ego representations, learned motion classifications,
split-and-caption orchestration, and automatic prompt registries are outside this version.

For Ego modes, neither the published Lance result nor the durable staged results store the per-row rendered prompt
or canonical Ego JSON. Published terminal metadata retains the exact unrendered prompt template and source identifiers;
Ego metadata also retains the canonical context digest. Canonical staged results contain only physical addresses,
episode ID and the owned caption pair. Processing validates transient source-binding columns before canonical
staged-result projection removes those columns; terminal metadata retains the persisted source-binding evidence
described above.
Camera MP4s, Ego MCAPs, runtime requests containing rendered context, temporary execution data, and
generated captions may contain sensitive location, trajectory, or scene information. Runtime checkpoints, spills, or
logs may also contain sensitive intermediates. Tests and repository fixtures use synthetic data only. Operators must
apply their storage access, retention, and logging policies to source artifacts, staging workspaces, terminal metadata,
and captions. The recipe records provenance and integrity; it does not anonymize or redact content.
