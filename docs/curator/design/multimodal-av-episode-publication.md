# Canonical Multimodal AV Episode Publication

This document describes the aligned episode contract. For current episode creation and compatibility, see
the [multimodal-split recipe](../../../cosmos_curator/next/recipes/multimodal_split/README.md).

## Purpose

`multimodal-split` publishes one canonical Lance row for each complete synchronized multimodal episode. Camera MP4s,
their MP4 indexes, and planned non-camera sensor MCAPs remain external payloads, while the row records their
locations, sizes, and strong hashes. This gives downstream captioning and sensor-alignment recipes a stable episode
identity without requiring them to traverse source sessions or infer whether the planned artifact set is complete.

One row represents a synchronized interval, not one individual sensor. That keeps shared episode facts authoritative
and prevents different views of the same interval from receiving inconsistent episode-level enrichments.

## Background and use cases

Driver discovery skips sessions with compatible canonical session results.
Ray Data plans sessions, splits episode groups, and groups the resulting metadata by session:

```mermaid
flowchart LR
    D[Discover unfinished sessions] --> P[plan_episodes_batch]
    P -->|Groups of up to four episodes| S[EpisodeSplitter]
    P -->|Session expectations| V[Validate session outcomes]
    S -->|Episode metadata| V
    V --> C[Checkpoint session result]
    C --> F[Publish session_results.lance]
    F --> L[Append episode and error catalogs]
```

1. **Plan.** Resolve participating sensors and indexed camera timelines, calculate common coverage, and pack up to
   four adjacent episodes with identical sources together. Planning reads metadata, not camera packets. Plans are
   transient, not recovery checkpoints. There is no global planning barrier: ready groups can start splitting while
   another session is still planning.
2. **Split.** One `EpisodeSplitter` owns all modalities for a group, including reads, splitting, uploads, and local
   episode assembly. It reuses storage clients, a lazily pinned input manifest, and an LRU camera cache capped at the
   configured camera count. Observed source size and planned timeline fingerprints are checked; failed setup is not
   cached. Compatible camera receipts bypass encoding. Each camera shares a decoder pass across adjacent episodes.
   GPS is aligned to the episode grid; IMU and egotrajectory retain source messages and the preceding boundary sample.
   Assembly requires every planned sensor to succeed, plus the episode's `clip.json` manifest. An incomplete episode
   becomes a terminal data-error outcome. Infrastructure and unclassified failures propagate; successful sibling
   artifacts remain available to the next run.

The recipe's `camera_source.make_video_read_plan` includes keyframe preroll and decode dependencies and merges
ranges separated by up to 64 KiB. The recipe's `camera_source.RangeReader` serves those ranges through a
buffered file-like source in original file coordinates. Shared storage supplies the source size and byte-range
opener, handling local/S3 access and response validation. The recipe closes each response and hands the proxy to
the existing sensor API. A frame-index slice bounds the decoder's packet window, preserving original offsets and
clocks, and flushes delayed B-frames at its end. Invalid later packet claims fall back to individual episode reads
so a readable prefix survives. Input/decode failures reset the shared pass; transient storage failures retry up to three times for the
affected clip without repeating successful siblings.

A decoder thread feeds the encoding thread through two prefetched frames. Each encoded MP4 stays in a temporary
local file through publication: the actor writes the MP4 and its index artifact, then the create-only camera receipt. Upload
retries reuse that file without re-encoding. Competing or ambiguous commits are checked; an acknowledged receipt
commit needs no immediate read-back. Receipt comparison uses Arrow values rather than undefined null-buffer contents.
Other modalities retain their existing MCAP write contract. Producer work is joined before closing its generator,
including on encoder or decoder failure.

Ray transports plans and terminal metadata. Compressed camera bytes, decoded frames, and encoded payloads stay
inside the splitter. A metadata-only session grouping stage validates exact episode coverage, then the shared
checkpoint writer stages one complete session result containing its successful episodes and terminal data errors.
Standard append publication commits the session results before deriving the episode and error catalogs.

`execution.read_buffer_bytes` controls buffered camera reads, defaulting to 8 MiB. A two-frame queue adds roughly
50 MiB for two 4K RGB frames, excluding frames currently consumed and codec-internal buffers. GPS, IMU, and
egotrajectory still buffer one full MCAP source per group, with a 2 GiB input limit. Indexes, moov bytes, and codec
state use additional memory; resource reservations and Ray backpressure are not process memory caps.

Discovery, ordinary stream reads, client reuse, and transport-error classification
also use shared storage helpers. Session selection, sensor matching, MP4 packet planning, and retry policy remain
recipe-owned. The supported locations remain local paths, file URIs, and S3 URIs.

Resource tuning is separate from output identity:

- `execution.span_planner.num_cpus` reserves each session planner, defaulting to 0.125.
- `execution.create_episode.num_cpus` defaults to 1.0 and `memory_gb` to null, reserving CPU and heap per splitter.
  Ray grows the actor pool from current resources and backlog, with one in-flight call per actor and no fixed maximum.
  CPU/heap admission bounds concurrent readers as part of the combined actor; it consumes no separate `curator_io` slot.

Optional missing sensors are omitted from the planned set. Known source-data defects become terminal errors;
transport failures and unclassified exceptions remain retryable and prevent session completion. A session with no
full-length episodes has an explicit empty result, and a classified planning failure has an explicit planning-error
result. Both survive session grouping.

Completed sessions skip planning and creation. An uncheckpointed session may repeat episode work; matching camera
output indexes reuse durable MP4s before transcoding. Sensor-specific MCAP indexing, range reads,
and caching remain deferred; LiDAR is the driver for that work.

The published row has three complementary shapes:

- `episode_id` names the logical source-session interval. It excludes camera selection, encoding, and downstream
  models, providing the join key for later episode-scoped data.
- `camera_media` is the complete nested list of materialized camera descriptors planned for the episode, serialized
  lexicographically by `camera_key`.
- `sensor_media` is the complete nested list of materialized non-camera sensor descriptors planned for the episode,
  serialized lexicographically by `sensor_key`; it is empty when none is planned.

```text
episode_id = one synchronized source interval
├── camera_media
│   ├── front_left
│   │   └── MP4 location + size/hash
│   │       timeline location + hash
│   │       sensor timestamps location + hash
│   ├── front_right
│   │   └── MP4 and timing-artifact bindings
│   └── front_wide
│       └── MP4 and timing-artifact bindings
└── sensor_media
    └── ego
        └── sensor type + MCAP location + size/hash
```

The displayed camera and sensor names are example keys stored as list items, not fields in either item struct.

### Why a list of structs

`camera_media` is one top-level `large_list` whose item type is a fixed struct. Lance stores that struct's children as
nested fields. The list and the nested fields are stacked parts of one representation, not competing designs:

```text
camera_media                         large_list
└── item                             fixed struct
    ├── camera_key                   nested primitive field
    ├── media_location               nested primitive field
    ├── media_sha256                 nested primitive field
    └── ...                          nested primitive fields
```

`sensor_media` uses the same list-of-fixed-structs pattern with its own descriptor fields.

| Representation | Shape | Decision |
|---|---|---|
| List of fixed structs | `camera_media: large_list<struct<...>>` | Selected: variable camera count with one typed descriptor contract |
| Struct keyed by camera | `struct<front_left: struct<...>, front_right: struct<...>>` | Camera names become schema fields; a rig change is schema evolution |
| Top-level camera columns | `front_left_uri`, `front_right_uri`, … | Duplicates field families and binds the table to one rig |
| One row per camera | `(episode_id, camera_key)` per row | Every consumer must regroup rows and prove the camera set is complete |

Existing clip-oriented recipes intentionally use different row units. `video-cut` publishes one row per `span_id`,
which `video-transcode` enriches with one flat MP4 and `clip_id`. `robot-action-split` publishes one independently
appendable view row per `clip_id`; a consumer needing
synchronized views groups those rows by `span_group_id`. Here the complete multimodal episode artifact set, rather
than an individual camera clip, is the canonical row.

Different episodes may have different list lengths under one schema. An already-published `episode_id` whose resolved
camera or non-camera sensor set does not match is incompatible and fails before rewrite. The publisher writes
`camera_media` and `sensor_media` as complete values; it does not grow an existing row.

Camera count and camera names are list data. The item struct is schema. A new per-camera descriptor property is
producer-owned schema evolution. Consumer enrichments read `camera_media`; they do not add children inside it.

The same base row supports:

1. **Single-view captioning.** Resolve one required `camera_key`, verify that view's MP4, and bind the visual result
   using:

   ```text
   (episode_id, materialization_digest, camera_key,
    media_location, media_size_bytes, media_sha256)
   ```

2. **Multiview captioning or fusion.** Resolve an explicit ordered camera selection from one already-assembled list
   instead of discovering and joining separate camera rows. The consumer records that selection in its own result
   contract and binds the result to `materialization_digest`, which identifies the complete published artifact set.

3. **Stacked episode enrichment.** Free-form captions, other caption styles, quality passes, and later typed modality
   tables remain independent result contracts on the same episode. Each owns its fields or table and joins through
   `episode_id`; none rediscovers source camera paths or reassembles the camera set. A visual result additionally records
   `materialization_digest`, its explicit camera selection, and the applicable artifact hashes so the episode-level join
   does not erase visual provenance. Adding another result style does not change the base episode schema.

4. **Artifact verification.** Use `media_size_bytes` and the per-artifact hashes to verify only the MP4, timing, or
   sensor MCAP files a consumer reads. `materialization_digest` identifies the complete published artifact set. Row
   presence alone does not prove that referenced objects remain intact in storage.

5. **Publication completeness.** At publication time, a canonical row means every planned camera and every planned
   non-camera sensor required by that split contract produced a successful terminal outcome. Any missing or failed
   planned sensor drops the episode. Successful sibling artifacts may remain on storage for diagnosis or retry, but no
   partial Lance row is published.

This is the multi-phase consequence of assembling the complete artifact set at publication: later phases join an
already-complete interval and select from its published descriptors instead of reconstructing a rig. Those phases share
the episode and, when consuming media, materialization identity; they do not share result identity. Each retains its
own model, prompt, schema, version, and writer contract.

For an unchanged source interval, adding, removing, or renaming a camera or non-camera sensor leaves `episode_id`
unchanged while changing `split_contract_digest` and `materialization_digest`. A changed sensor set can also change the
synchronized intervals that planning produces.

## State and output layout

The output root has one fixed layout:

```text
<output.path>/
  episodes.lance
  errors.lance
  session_results.lance
  .recovery/<table-contract-digest>/
  sessions/<source_session_id>/<split_clip_id>/
    clip.json
    <camera_key>.mp4
    <camera_key>.mp4.index.arrow
    <camera_key>.mp4.index.lance/
    <sensor_key>.mcap
  errors/<source_session_id>/span_planner.json
```

`episodes.lance` is the canonical episode authority. Once referenced by a row, the clip's artifacts are immutable by
contract. The per-clip `clip.json` and per-session planning JSON under `errors/` are path-local diagnostics.
Planning and splitting failures are published in `errors.lance`. Sensor outcomes are transient assembly inputs.
Validated session results are staged in the shared recovery workspace; canonical completion is the corresponding
full row in `session_results.lance`.

`clip.json` records each camera's selected indexed clock in `camera_alignment_fields`.

Each re-encoded MP4 is indexed from its own bytes. Its MP4 and mp4-index artifact (frame index, metadata, and decoder
`moov`, naming the published MP4) are published with conditional writes before `<camera>.mp4.index.lance` is
atomically created with its complete single row.
A successful Lance commit acknowledges publication without a receipt read-back. Competing creates and ambiguous
commit responses resolve the winning receipt with bounded read-back retries instead of appending rows. That committed
index row is the per-camera completion receipt. Episode assembly requires a consistent planning expectation and
successful terminal descriptors for every planned camera and non-camera sensor. It validates those descriptors
without reopening remote artifacts.

The splitter finalizes each encoded MP4 on local disk and publishes that file and its prepared output index directly.
Decoded frames stay within the splitting process, and uploads stream from the local file with bounded memory,
including in `whole_session` mode. Payload publication uses conditional writes and verifies existing bytes only on a
collision.

Each camera has a one-row manifest, avoiding a shared index-table commit bottleneck. Its schema extends
`VIDEO_MANIFEST_SCHEMA` with non-null `alignment_timestamps_ns` and
`source_timestamps_ns` arrays, both in output presentation order, plus `media_sha256`, `index_artifact_sha256`, and
`split_contract_digest`. Its `index_location` names the artifact, whose frame byte offsets, decode order, metadata,
and `moov` describe the generated MP4, never the source recording. The original source timestamps may repeat; the alignment grid must strictly increase.
The manifest's `source_session_id` retains the original source session ID.
Its `video_id` identifies the individual output MP4.
`index_sha256` hashes the complete single-row index as compact, sorted UTF-8 JSON with binary values encoded
as hexadecimal strings and non-finite numbers rejected. Logical values determine the hash; Arrow chunking, null
buffers, and Lance serialization do not; the artifact's bytes enter it through `index_artifact_sha256`.
Media contract version 6 replaces the `.moov` payload with the index artifact.
Media contract version 7 also preserves source MCAP channel metadata in copied and GPS clips.
Older media contracts require a fresh output root.

A restart validates and reuses completed receipts without re-encoding. An attempt interrupted before index commit
can replay media/header writes and index publication. Existing payloads are checked with a streaming SHA-256 comparison;
conflicts fail without overwriting them. Already-published episodes and their payloads remain immutable by contract.
Empty index tables left by the previous bootstrap/append writer are rejected with a fresh-output-directory error;
new publication never commits an empty table.

## Episode record

The ordered producer-owned Arrow schema is:

| Field | Arrow type | Meaning |
|---|---|---|
| `record_schema_version` | `int32 not null` | Base row field and semantic version |
| `media_contract_version` | `int32 not null` | `multimodal-split` media contract version |
| `episode_id` | `string not null` | Stable logical source-interval identity |
| `split_clip_id` | `string not null` | Split lineage and artifact-path identity |
| `source_id` | `string not null` | Digest of the normalized source-session location |
| `source_session_id` | `large_string not null` | Human-visible source-session child name |
| `source_session_location` | `large_string not null` | Resolved source-session location |
| `start_ns` | `int64 not null` | Inclusive selected episode-clock start |
| `exclusive_end_ns` | `int64 not null` | Exclusive selected episode-clock end |
| `sampling_fps` | `int32 not null` | Shared regular-grid rate |
| `row_count` | `int64 not null` | Grid points and encoded frames per camera |
| `timestamp_source` | `string not null` | Sensor Library timestamp provenance; `sensor`, or `container_pts` when any camera selects `pts_ns` or `edited_pts_ns` |
| `split_contract_digest` | `string not null` | Result-defining split configuration identity |
| `materialization_digest` | `string not null` | Exact complete published artifact-set identity |
| `camera_media` | `large_list<struct<...>> not null` | Complete camera descriptors, sorted by `camera_key` |
| `sensor_media` | `large_list<struct<...>> not null` | Complete non-camera descriptors, sorted by `sensor_key`; empty when none is configured |

Every list item and every child of the `camera_media` struct is non-nullable:

| Child | Arrow type | Meaning |
|---|---|---|
| `camera_key` | `string not null` | Stable configured camera key |
| `source_media_location` | `large_string not null` | Source camera recording |
| `media_location` | `large_string not null` | Materialized camera MP4 |
| `media_size_bytes` | `int64 not null` | Exact MP4 byte count |
| `media_sha256` | `string not null` | SHA-256 of MP4 bytes |
| `mp4_index_uri` | `large_string not null` | Output MP4 index manifest; select the row by media location |
| `index_sha256` | `string not null` | Hash of the index record, including both episode clocks and payload hashes |

Every list item and every child of the `sensor_media` struct is likewise non-nullable. It carries no grid or
sensor-timestamp sidecars, whichever way its clip was produced. A copied sensor was never put on the episode's grid, so
there is no grid to record. An aligned one sits on the episode's own grid rather than a timeline of its own and records
per-row provenance inside the rows, so there is nothing to write beside them.

| Child | Arrow type | Meaning |
|---|---|---|
| `sensor_key` | `string not null` | Stable configured sensor key |
| `sensor_type` | `string not null` | Configured sensor kind, such as `egotrajectory` or `gps` |
| `source_media_location` | `large_string not null` | Resolved session artifact the clip was cut from |
| `media_location` | `large_string not null` | Materialized clip MCAP |
| `media_size_bytes` | `int64 not null` | Exact MCAP byte count |
| `media_sha256` | `string not null` | SHA-256 of MCAP bytes |

Camera storage order is lexicographic serialization, not a model-input order. A schema-level resolver requires an
explicit `camera_key` and returns exactly one descriptor, rejecting missing or duplicate keys. A visual consumer uses:

```text
(episode_id, materialization_digest, camera_key,
 media_location, media_size_bytes, media_sha256)
```

The base record intentionally has no default camera. Each consumer owns its camera choice or explicit multiview order.

## Identity and timeline contracts

All identities are SHA-256 hashes of compact, sorted canonical JSON. The layers answer different questions:

- `episode_id` identifies the logical source interval and is the durable join key.
- `split_clip_id` preserves the delivered split identity used by paths and diagnostics.
- `split_contract_digest` identifies the result-defining multimodal artifact transformation.
- `materialization_digest` binds downstream results to the complete set of exact published camera, timing, and sensor
  MCAP bytes.

`split_clip_id` includes the media-contract version and excludes encoder settings, camera selection, and sampling, so
a rerun addresses the same object paths for unchanged camera keys. Changes to result-defining settings are instead
visible in `split_contract_digest`, while the per-artifact hashes bind the exact payload bytes.

### Logical episode identity

```text
{
  "kind": "multimodal-av-episode",
  "episode_identity_version": 1,
  "source_id": <source session location digest>,
  "start_ns": <inclusive start>,
  "exclusive_end_ns": <exclusive end>
}
```

The identity excludes cameras, encoders, sampling, and derived models so episode-keyed sensor data remains joinable
across rendering choices.

### Split contract identity

```text
{
  "kind": "multimodal-av-split-contract",
  "split_contract_digest_version": 7,
  "media_contract_version": <media contract version>,
  "clip": {
    "duration_ns": <resolved integer duration>,
    "sampling_fps": <resolved sampling rate>
  },
  # Required; changing the indexed timeline source is a contract change.
  "index_manifest_uri": <input.mp4_index_uri>,
  "cameras": [
    {"camera_key": <key>, "sensor_type": <type>, "uri_pattern": <pattern>, "required": <bool>,
     "camera_alignment_fields": <ordered list>},
    ... sorted by camera_key
  ],
  "mcap_sensors": [
    {
      "sensor_key": <key>,
      "sensor_type": <type>,
      "uri_pattern": <pattern>,
      "required": <bool>,
      "topic": <topic or null>,
      "sampling": <policy or null>,
      "sampling_bound_ns": <bound the policy consults, or null>
    },
    ... sorted by sensor_key
  ],
  "video": {
    "max_delta_ns": <resolved tolerance>,
    "encoder": {
      "video_encoder": <encoder>,
      "video_bitrate": <canonical bitrate>,
      "gop_size": <GOP size>,
      "faststart": <fast-start setting>
    }
  }
}
```

Discovery limits, input/output roots, credentials, resources, concurrency, progress, buffering, retries, and
publication block sizing are excluded. Source-selection patterns and required/optional sensor settings participate
in compatibility because completed sessions skip source resolution. Source identity binds the session location;
resolved `source_media_location` remains explicit in episode rows and artifact compatibility checks.

### Materialization identity

```text
{
  "kind": "multimodal-av-episode-materialization",
  "materialization_digest_version": 4,
  "episode_id": <episode_id>,
  "split_clip_id": <split_clip_id>,
  "split_contract_digest": <split contract digest>,
  "sampling_fps": <sampling rate>,
  "row_count": <row count>,
  "camera_artifacts": [
    {
      "camera_key": <key>,
      "media_sha256": <MP4 hash>,
      "index_sha256": <output index record hash>
    },
    ... sorted by camera_key
  ],
  "sensor_artifacts": [
    {
      "sensor_key": <key>,
      "sensor_type": <type>,
      "media_sha256": <MCAP hash>
    },
    ... sorted by sensor_key; empty when no non-camera sensor is planned
  ]
}
```

Artifact locations and sizes are excluded from this digest; `media_size_bytes` remains a separate inexpensive
truncation check. This does not make arbitrary source relocation identity-preserving: `source_id` is derived from the
normalized source-session location, so moving a source session changes `source_id`, `episode_id`, and the downstream
materialization identity.

The per-artifact hashes and the composite digest serve different scopes. Each `*_sha256` verifies one external
artifact, allowing a consumer to validate only the files it reads. `materialization_digest` is a derived manifest
fingerprint over those stored hashes and the episode, split, and grid facts above; it is not an additional checksum of
the bytes. It gives a consumer one compact binding to the complete published artifact set and changes whenever any
published MP4, index record, or non-camera sensor MCAP changes.

Canonical row presence alone does not prove that external objects remain intact. Byte verification requires reading
the selected artifacts and comparing their stored hashes. Routine reads and staging do not rehash
already-canonical media, so this contract enables detection, not automatic repair: a normal retry will not repair a
damaged already-canonical artifact. Repair requires an explicit verification-and-repair workflow.

### Episode clock and grid

Record schema version 3 publishes half-open intervals `[start_ns, exclusive_end_ns)` with
`timestamp_source="sensor"` for recorded EOF/SOF/MOE. Each camera's ordered
`camera_alignment_fields` chooses the first complete indexed column for the whole video,
defaulting to `[eof_ns]`. Selecting `pts_ns` or `edited_pts_ns` on any camera marks the
whole episode `"container_pts"`. The former uses container PTS before playback edits;
the latter applies supported edit-list shifts. Media contract version 4 replaces both output timestamp
sidecars with indexed episode timing. Input camera indexes are required; timestamp NPY
sidecars are not read or written.

Split contract version 6 includes the ordered preferences. It replaces the former
`allow_pts_fallback` setting and is incompatible with outputs from earlier
split contracts; use a fresh output root.

There is no in-place migration from the previous record or media contract. An existing
`episodes.lance` table written under an older record schema fails schema validation, and older media
contracts are also incompatible with current output indexes. Run this version against a fresh output root.

```text
step_ns = 1_000_000_000.0 / sampling_fps
offset[k] = round(step_ns * k) using NumPy float64 ties-to-even rounding
timestamp[k] = start_ns + offset[k]
grid = consecutive timestamp[k] values in [start_ns, exclusive_end_ns)
row_count = len(grid)
```

The delivered `make_ts_grid` half-open grid is authoritative for row count. Offsets are independently rounded from the
origin; they are neither floored nor built by accumulating a rounded period. The regular grid is stored in each
camera's output index as `alignment_timestamps_ns`, while the corresponding selected source timestamps are
stored as `source_timestamps_ns`. Read them together with indexed pixels through
`multimodal_split.output_index.open_episode_camera(episode, camera_key)`; the context must remain open while
iterating the returned `StreamingCameraData.frames()`. Caption and embedding consumers continue to read MP4
pixels directly; neither requires NPY files.

Together, `source_id` and `timestamp_source` record the provenance of the selected session-local episode clock. A
non-camera enrichment must either rely on a producer contract that places its timestamps in that domain or record the
mapping used to transform them.

The delivered `multimodal-caption` Ego contexts rely on the producer contract that required Ego MCAP `log_time` and
the episode clock share a session-local domain; captioning does not independently verify that relationship. They
require `timestamp_source: sensor`, which means the camera timelines came from recorded sensor timestamps rather than
a selected container clock, but does not prove camera-to-Ego clock equivalence. Within the Ego MCAP,
alignment uses `log_time`; the embedded
`PoseInFrame.timestamp` is decoded as non-serialized source provenance. The `video_only` context does not consume the
Ego clock and continues to support canonical `container_pts` episodes.

## Publication and recovery

`session_results.lance` is the completion authority: one immutable row per source session containing the exact
expected episode IDs, all successful episode records, all terminal data errors, a completion status (`complete`,
`empty`, or `planning_error`), and an outcome digest. A session is terminal when every expected episode has either
succeeded or received a classified data error. Infrastructure and unclassified failures propagate without completing
the session. Empty and failed-planning sessions retain explicit canonical rows.

All publication uses the existing `AppendSpec` / `run_append` lifecycle, in three passes:

1. Plan and split sessions, group their metadata, checkpoint one full session result per source ID, and atomically
   append the selected results to `session_results.lance`.
2. Select canonical sessions with successful episodes and append their episode records to `episodes.lance`.
3. Select canonical sessions with errors and append their diagnostics to `errors.lance`.

Each pass uses `source_id` as its work-item and completion identity. Catalog selections include only parents with
nonempty corresponding lists, so every selected item contributes rows. `episodes.lance` retains its success-only
schema. Both catalogs append new fragments, preserving existing downstream enrichment columns and values.

`execution.max_items` bounds only the first pass's new selections; catalog passes always catch up with every published
session. The run summary's `phase_seconds`, `processed_items`, and `processing_stats` describe the first pass;
`elapsed_seconds` covers the whole run, including both catalog passes.

The canonical parent commit completes the session. The recipe run succeeds only after both catalogs have caught up
to its pinned parent snapshot. Readers can observe a completed parent before its catalog rows; a restart finishes
catalog publication for existing parents before admitting new media work. A resumed append selection defers discovery,
so catalog synchronization repeats until discovery confirms no pending parents remain. Catalog work reads only
canonical metadata and never reopens media.

Native checkpoint filtering skips durable session results before planning, including when a processing marker is
lost. Plans remain transient; work within an uncheckpointed session may repeat. Matching camera output indexes still
reuse durable media. Canonical rows prove completion after publication, even if cleanup removed staged results before
crashing. Each table's workspace and its cleanup remain owned by `run_append`.

Source artifacts and indexed records must remain immutable. Corrected inputs use a new session location and source
identity. Tables bind one producer and split contract; incompatible development outputs require a fresh location.
Execution tuning is excluded from recovery compatibility. One active producer owns the output tables and workspaces.
Session write counters describe the work captured by that session's checkpoint; the outcome digest covers logical
records, excluding these observational counters. Planning JSON files remain diagnostics and do not drive recovery.

All three passes run the shared append conformance suite and the fresh-cluster checkpoint scenario. Recipe integration
tests also interrupt each canonical table commit and partial workspace cleanup, then compare the recovered tables
with a clean reference run. These tests do not qualify managed worker churn.

## Downstream extension seam

Base-schema validation requires the producer-owned fields in exact order, type, nullability, and metadata while allowing
additional nullable top-level fields. Later base appends omit those fields, preserving existing enrichment values and
presenting null for newly appended rows.

This section governs *downstream* consumers -- work that runs after base publication and enriches an already-published
episode. It does not govern the split producer, which owns every column it writes.

Compact singular results may use consumer-owned nullable top-level episode fields. Dense, repeated, or independently
versioned data belongs in typed tables or immutable sidecars keyed by `episode_id`. A visual result records the
applicable `materialization_digest` in its own contract. A downstream non-camera modality does not become an entry in
`camera_media` or `sensor_media`; the episode identity and episode-clock interval/grid are its join seam.

A modality the splitter itself cuts is not downstream work. It is base data the producer owns, catalogued in
`sensor_media` alongside `camera_media` and committed in the same fragment, so one clip is one row rather than a join
a reader has to reconstruct.

Concrete field names, result metadata, completion semantics, and concurrent enrichment publication belong to the
consumer that introduces them. Base publication does not reserve placeholder columns or define a universal result
lifecycle.

`multimodal-caption` validates canonical rows before registering its own caption/metadata pair, using the effective
result key in `caption_{context_variant}_{effective_result_key}_{model_key}_v1` and its `_metadata` sibling.
Opt-in `output.tag_camera_key: true` appends the selected camera key to the base key; custom-prompt base keys cannot
start with `default`.
These consumer-owned results enrich existing episode rows without changing the base schema; the
[captioning design](multimodal-av-captioning.md) owns their configuration, contract, provenance, publication, and
recovery rules.

`multimodal-embedding` independently reads selected camera MP4s from these same rows and adds a vector/metadata pair
per camera. One run can select a camera list or `all`; the selected pending results become visible together in one
Lance result update. Captions are not required for video embedding. The
[embedding design](multimodal-av-video-embedding.md) owns its result and recovery contracts, and the
[end-to-end guide](../guides/multimodal-av-e2e.md) connects the split, caption, and embedding examples.

## Configuration and boundaries

Terminal failures are logged when their stage produces them. Planning failures, including sessions that produce no
episodes, also travel through the processing graph as diagnostic control rows. Completion counts current-run failures
from validated session results; it does not list or reread newly written reports. Planning error JSON remains
available for diagnosis. The final table version comes from the acknowledged episode commit or the original empty table when
nothing was appended.

Canonical publication does not bump the configuration schema. It is an unconditional completion step of version 1:
existing configs remain valid, always use `<output.path>/episodes.lance`, and have no publication setting or opt-out.

```yaml
schema_version: 1
kind: multimodal-split

output:
  path: s3://bucket/av-mvp

execution:
  storage_profile: default
```

Local input and output locations may be written as bare filesystem paths,
`file:///...` URIs, or `file://localhost/...` URIs. Storage preflight resolves
those forms through the shared local-URI boundary before checking the input
directory or creating the temporary output probe; diagnostics retain the
original configured location. Persisted diagnostic objects use the same boundary. The
open boundary resolves `file://localhost/...` itself rather than relying on a
dependency that only handles the empty-authority form. A `file://` URI with any
other authority is refused because it does not name a path on the local machine.

Canonical tables use fixed names beneath `output.path`. `execution.rows_per_checkpoint` defaults to one session;
`commit_attempts` defaults to five. The invocation succeeds after canonical publication. Interrupted publication
retains processing checkpoints and compatible artifacts for the next invocation.

The contract does not migrate incompatible base schemas or artifacts from earlier record or media contracts, coordinate
concurrent base publishers, proactively detect out-of-band artifact replacement without a reader verifying the stored
hashes, or define general output-root cleanup. Cleanup must preserve `episodes.lance` and every artifact referenced by a
canonical row.

## Implementation ownership

`multimodal_split.plan` owns synchronized span facts and resolved source references. `split` retains the
per-sensor processing within one group worker and emits a locally validated result for every episode. `output_index` owns output MP4 indexing,
conditional payload publication, index receipts, and downstream frame/timestamp reads.
`records` owns the successful episode schema, construction invariants, and exact camera resolver. `publication`
assembles complete episode metadata. `recovery` owns engine-independent session/error schemas, exact coverage validation, and canonical lookups.
`pipeline` owns workspace selection, the Ray Data stages and checkpoint writer, ordered publication through shared
append primitives, and invocation accounting.

The existing split URI, grid, identity, storage, and diagnostic helpers remain authoritative for their delivered
contracts. Digest-bound nullable caption-field registration is an extension precedent, not a dependency of base
publication.
