# Data Integrity Pipeline

## Summary

`data-integrity` is a [Curator Next](curator-next.md) recipe that runs the existing
data-integrity metrics across many autonomous-vehicle sessions with Ray Data, and persists
the resulting measurements and evaluations into one store root. The first target is a large
multi-session autonomous-vehicle recording bucket.

Where `di` measures one session, this recipe takes an input that identifies many sessions,
fans out to one Ray task per session, and commits everything a single invocation measured
under one `run_id`.

It adds no metric, no modality and no evaluation policy: the metric kernel
(`cosmos_curator/sensors/data_integrity/`) is consumed as it is. It does add to the
Lance store (`cosmos_curator/next/recipes/data_integrity/store.py`), which grew the three
session-grain tables this recipe writes alongside the per-stream ones — additively, so every
reader of sections 1–4 of the [store schema][store-schema] is untouched.

---

## Motivation

[Data Integrity Design](data-integrity-design.md) draws its boundary explicitly: the kernel
"measures and judges", and "everything needed to *run* it at recording scale is
deliberately not designed here". Of the six open problems that section lists, `di` answered
one — an end-to-end entry point — at single-session granularity. This recipe carries that
same problem to many sessions. Of the other five it
resolves none outright: full-fidelity sensor input, composing metrics into checks, declaring
checks as data, and generalizing one-read-many-metrics past the camera path all stand. The
fifth, multi-sensor metrics, is under way rather than untouched — two of them exist in the
kernel, and this recipe computes and stores them per session — but the problem as the design
doc states it is broader than two camera-timing checks.

That same section also places three constraints on any solution, and all three are met
without touching the kernel:

- **An undefined measurement must not be evaluated.** The engine still decides this per
  metric, the store still records `is_defined` in three states, and a skipped metric's
  verdict row still carries a null `margin` and `threshold`.
- **The input is a stream of full-fidelity windows, larger than memory, and one read should
  drive many metrics.** A session is the unit of distributed work, but its streams are still
  measured one at a time by the existing engine, which reads each once and folds it into
  every instrument. Nothing buffers a recording.
- **Measurement stays separate from evaluation policy.** Both go through the same builders
  the CLIs use, into the same separate tables.

## Constraints

- Build directly on Ray Data, not the Xenna stage model in `core/interfaces` that
  `pipelines/video/` is built on. (`pipelines/ray_data/` is already Ray-Data-native.)
- Every session processed by one invocation lands in one store root.
- Preserve the store's append, commit, identity, measurement, evaluation and
  re-evaluation compatibility semantics.
- A run that covered its input exits 0 regardless of data-quality findings. A nonzero exit
  means the pipeline could not meet its operational contract — invalid config, Ray failure, a
  failed write — or could not cover everything it was asked to.
- Data-quality failures are persisted as findings, and a session that cannot be measured
  through as an INCOMPLETE session row; the run continues.
- A failure to *reach* data is not a finding about it, and is never persisted as one.
- Consume the recipe's library APIs, not the internals of its entry points.
- The recipe package must not import Ray at import time, so
  `python -m cosmos_curator.next.recipes.data_integrity.session_cli --help` stays fast and
  Ray-free.

---

## Current Behavior

### The APIs this recipe consumes

| Symbol | Location | Purpose |
| --- | --- | --- |
| `plan_session` | `session_runner.py` | list one session and resolve each declared sensor to exactly one file: none is *missing*, several *ambiguous* |
| `measure_session` | `session_runner.py` | open the resolved files as sensors and run the kernel's `run_metrics` then `judge`, retrying the whole session on a transient transport error |
| `open_sensor` | `sources.py` | open one file as a declared sensor: a composed, unmapped sensorlib `Sensor` |
| `run_metrics` | `sensors/data_integrity/engine.py` | the kernel's session entry point: each sensor's declared metrics, then the cross-sensor groups from the sensors' bounds |
| `judge` / `judge_metric` | `sensors/data_integrity/judge.py`, `instruments.py` | apply a threshold policy to a session's measurements, or to one stored outcome |
| `new_run_id` | `store.py:100` | `uuid4().hex`, shared by every row in one run |
| `content_identity` | `store.py:130` | provenance `HEAD` / `stat` for one source; best-effort, never raises |
| `stream_key` | `store.py` | the dedup key one sensor input's rows agree on |
| `session_rows` | `store.py` | every store row one session's result produces; both executors use it |
| `INSTRUMENTS` / `instrument` | `sensors/data_integrity/instruments.py` | the per-stream instrument specs, and the name → spec lookup both row builders take |
| `append_rows` | `store.py:312` | create-or-append rows to one Lance dataset |
| `commit_run` | `store.py:329` | the commit point; must be the last dataset write |
| `write_run` | `store.py` | the CLI's one-session path: append the rows, commit, write the manifest |
| `write_manifest` | `store.py:533` | overwrite `manifest.json` to describe the most recent run |
| `SessionMeasurements` / `SessionJudgment` | `sensors/data_integrity/results.py` | what a session measured, per sensor and per group, and the verdicts on it |

All paths are under `cosmos_curator/next/recipes/data_integrity/` unless noted. This recipe
imports nothing from `cli.py` or `session_cli.py`.

`plan_session` lists one session once (local directories via a recursive `rglob`, cloud
prefixes via `storage_cli.list_storage_objects`) and matches each declared source's `glob` /
`exclude_glob` against the path below the session. Each declared sensor must match exactly one
file per session. A sensor whose source matches nothing is *missing*, one matching several is
*ambiguous*; either leaves the session INCOMPLETE and nothing is opened. Two sensors may read
different topics of one MCAP file. A session holding no files at all is empty, which reads as a
wrong path rather than as every sensor missing. Files under another session of the same run
are left to that session, so a parent selected alongside a nested session does not measure
the nested one's files.

### What a session is

The session layout is already settled, and already exercised against the target bucket.
`session_cli.py` defines a session as "one recording -- typically a `clips/<uuid>/`
directory (or cloud prefix) holding one video per camera", and its usage block gives
`input.sessions: ["s3://<bucket>/clips/<uuid>/"]` as a worked example.

One recording can span several recorder computers: a vehicle with multiple recorders writes
a `recorder-<NN>/` directory per recorder under one session uuid, and their clocks are
expected to be synchronized. So the session is the uuid, not the recorder — splitting it per
recorder would ask `multi_sensor_spread` and `multi_sensor_overlap` whether each recorder
agrees with itself, which is not the question those metrics exist to answer.

That makes each source's `glob` load-bearing rather than a convenience. Listing recurses,
and an observed bucket kept copies of the same cameras beside the recorders (`__original/`,
`triage/`, `derived/` siblings), which a loose glob would measure several times and present
as one rig with twenty sensors. `glob: ["recorder-*/front.mp4"]` keeps the session whole while
measuring each camera once, and `exclude_glob` drops what a glob still catches. Patterns are matched against the path below
the session with `PurePosixPath.full_match`, anchored there: `*` stops at a `/`, so
`recorder-*/*` does not reach `triage/recorder-00/front.mp4`, and `**` spans depth for a
recorder that nests its cameras further down.

### Nothing enumerates sessions

`storage_cli.list_storage_objects` (`cosmos_curator/core/utils/storage_cli.py`) lists
**objects**, with no `Delimiter` / `CommonPrefixes` support, so asking which sessions
exist under a dataset root means paging every object beneath it. Session enumeration is the
one capability this recipe needs that the DI code does not have — but it is not unwritten:
`multimodal-split` has the same listing, and the [Input Contract](#input-contract) hoists and
shares it rather than adding a second one.

### `write_run` is per-session by construction

`write_run` takes `session_path` as a single scalar, stamps it onto every stream,
measurement and evaluation row, then commits — "Last, and deliberately so: until this lands,
nothing written above is visible to a reader" (`store.py:506`) — and writes the manifest.
Because the commit lives inside it, `write_run` cannot be called once per session and still
produce one run. Everything it composes is public, though — see [Persistence](#persistence)
— except two row builders, `_stream_row` and `_measurement_row`, which this recipe promotes.

### How config-backed recipes run today

A recipe registers its kind by adding one `module:attribute` reference to the
`BUILTIN_PIPELINE_KINDS` registry in
[builtin_pipeline_kinds.py](../../../cosmos_curator/pipelines/builtin_pipeline_kinds.py) — for
this recipe, `cosmos_curator.next.recipes.data_integrity.pipeline_kind:PIPELINE_KIND`.
`PipelineKindRegistry` (`cosmos_curator/next/core/pipeline_kind.py`) imports a kind's module
only when that kind is selected and checks that the kind declares the name it is registered
under, and both CLI entry points resolve a kind through it.

A kind is a name plus six operations: `template_yaml`, `template_payload`, `validate`,
`render`, `schema_json` and `prepare_run`. Next recipes build theirs with `ConfigPipelineKind`
(`cosmos_curator/next/core/config_kind.py`), which derives all of them from the recipe's
config model. The name comes from its `kind` literal. The template prints the recipe's
validated example, the schema documents the settings, and rendering a config expands its
defaults. The recipe supplies the model, the example inputs, and a `run` function.
Every rule a run needs lives in the model, and
`validate`, `render` and `prepare_run` all resolve the config through it, so they refuse the
same configs; that is why this recipe's model is `DataIntegrityPipelineConfig` (see [Config
Contract](#config-contract)). `pipeline template` / `validate` / `render` / `schema` call the
first five, and `prepare_run` is the run path: `pipeline_runtime.main` reads the config's
`kind`, fetches that kind, calls `prepare_run(config, set_overrides=...)` for a deferred
`PreparedPipelineRun`, and invokes it to get a `PipelineRunOutput` carrying a JSON payload
and a one-line message.

The `kind` string is matched exactly — `load_pipeline_kind_name` returns it verbatim and the
registry looks it up unchanged — so hyphen and underscore are different kinds rather than two
spellings of one. For example, `robot-action-split` is registered and `robot_action_split`
is rejected. The remaining `video_split` kind selects the legacy pipeline. This recipe is
`data-integrity` everywhere: in `kind:`, as the CLI's kind argument, and as the registered
name. `test_robot_action_split_underscore_spelling_is_not_supported` pins the rule.

That runtime already implements the exit-status behavior this recipe needs. An `OSError`,
`TypeError`, `ValueError` or pydantic `ValidationError` from the lookup or from `prepare_run`
becomes `typer.Exit(2)` — and because `prepare_run` resolves the config before it returns its
callable, a bad config fails there rather than after Ray has started. An exception from the
run itself propagates (or becomes `_fail("runtime", ...)` under `--json`), nonzero either
way. A completed run echoes its message or payload and exits 0. `caption_judge` is the
precedent for findings — it returns `passed: False` in its payload and still exits 0. There is
no third status between those two, which is why a run that committed its rows but covered less
than its input has to say so by raising: see [Failure Isolation and Exit
Status](#failure-isolation-and-exit-status).
Execution is `pixi run run-pipeline`; there is deliberately no `cosmos-curator pipeline run`
subcommand, and `test_pipeline_run_is_not_host_cli_command` pins that.

---

## Recipe Design

### New Kind: `data-integrity`

A distinct kind, structured like other Next recipes: a Pydantic config module, a
`pipeline_kind.py` exposing the config and runtime surface, and a `pipeline.py` driver that
owns the Ray Data work. Unlike the other Next recipes, there is no media output — the only
output is store rows.

The recipe lives beside the DI code it drives, under
`cosmos_curator/next/recipes/data_integrity/`. The original, now removed `video-split` provided
the precedent: a Ray Data pipeline under `next/` whose `pipeline_kind.py` imported Ray only to
run, so the CLI stayed Ray-free, with `run_config(resolved) -> dict` as the shape the run
wrapped. It refused an input selection that realized nothing rather than publishing an empty
result — the same rule this recipe applies to an empty session expansion.

The Ray conventions are already in `next/core/ray_runtime.py`: `ensure_ray_initialized`,
`configure_ray_data_progress` and `configure_ray_data_stability`, called in that order at the
top of the original splitter's driver. This recipe imports the same three. The helpers that would
size the stage from the live cluster — `capped_slots_for_items` and `live_ray_node_count`,
with `DEFAULT_IO_SLOTS_PER_NODE` — have no public home: they are private to
`pipelines/ray_data/_runtime.py` and `pipelines/ray_data/constants.py:19`, which
`next/AGENTS.md` forbids importing from `next/`. `session_concurrency` therefore takes a
plain default.

### Config Contract

Nothing runs unless it is declared. A config names its **sources** (files of each session),
its **sensors** (how each source is read), and its **metrics** (which metrics run, on one
sensor or across several). Every declared sensor must be measured by some metric group,
since a declared sensor is read, and its source required, in every session.

```yaml
schema_version: 2
kind: data-integrity

input:
  sessions: [s3://example-bucket/clips/0a1b2c/]  # explicit session paths
  session_list_uri: null    # file of session paths: one per line, or a JSON array
  session_roots: []         # dataset roots to expand into session paths
  session_depth: 1          # prefix levels below each root that name a session

sources:                    # files of each session, by session-relative glob; each must match exactly one file
  gps_source:
    glob: ["recorder-*/gps.mcap"]
    exclude_glob: ["derived/*"]
  front_camera_source:
    glob: ["recorder-*/front.mp4"]

sensors:                    # how each source is read; two sensors may read two topics of one MCAP
  gps_sensor:
    type: gps               # gps | camera | imu (imu is refused until it can be read)
    source: gps_source
    expected_hz: 1.0        # null = the container's nominal rate; mcap has none, so required for rate/gap/jitter
    container: {kind: mcap, topic: /gps}
  front_camera:
    type: camera
    source: front_camera_source
    expected_hz: null
    container:
      kind: mp4
      index_uri: s3://example-bucket/mp4-index/manifest.lance  # unreadable or unbuilt fails the run
      timestamp_fields: [eof_ns]  # clock preference; without index_uri, list edited_pts_ns or pts_ns
    clock: vehicle          # named clock of the sensor timestamps; required in a cross-sensor group, else null = named after the sensor
    clock_mapping: null     # a clock_mappings entry from this sensor's clock onto the compared one

metrics:                    # only these run
  gps_timing:
    sensor: gps_sensor      # per-stream metrics: one sensor
    metrics: [timestamp_ordering, rate, timestamp_gap, jitter]
  gps_position:
    sensor: gps_sensor      # GPS-only metrics; refused on any other sensor type
    metrics: [gps_invalid_position, gps_max_speed]
  front_camera_timing:
    sensor: front_camera
    metrics: [timestamp_ordering, rate, timestamp_gap, jitter, frame_reordering_present]
  rig_sync:
    sensors: [front_camera] # cross-sensor metrics: a list of sensors; a metric may run in several groups
    metrics: [multi_sensor_spread, multi_sensor_overlap]

clock_mappings: {}          # named measured clock pairs (paired_values) or chains of them

checks:
  batch_size: 0             # samples per metric update; 0 = each reader's default
  thresholds:               # shown at their kernel defaults; omit any key to keep it
    max_strict_violations: 0
    max_rate_deviation_percent: 5.0
    max_gaps: 0
    max_jitter_percent: 10.0
    allow_frame_reordering: false
    max_invalid_position_percent: 0.0  # GPS: share of fixes with no usable position
    max_gps_speed_m_s: 70.0            # GPS: fastest speed consecutive fixes may imply
    max_sensor_spread_ns: 1000000000  # session-grain, as is the key below
    max_non_overlap_percent: 5.0

output:
  store_root: s3://example-bucket/di_store/

execution:                  # all fields optional; shown with defaults
  s3_profile_name: null
  endpoint_url: null
  session_concurrency: 8      # concurrent session-measurement tasks
  stream_concurrency: 1       # streams di measures at once; a pipeline task measures them in sequence
  session_attempts: 3         # attempts per session when the failure looks transient
  append_batch_size: 512      # sessions per driver-side append
  progress: false             # Ray Data progress bars
  no_progress_timeout_s: 7200 # how long one session may run before Ray calls it wedged; -1 disables
```

Config validation refuses a sensor reading an unknown source, a group naming an unknown
sensor or metric, a per-stream metric declared under `sensors` (or a cross-sensor one under
`sensor`), a metric whose input type the sensor's data does not provide (frame reordering
reads `CameraData`, so it cannot run on GPS), and a metric declared twice for one sensor. A
sensor's container kind follows its type: cameras are `mp4` (MP4/MOV files), GPS is an `mcap`
topic. `kind` selects the container's own options, so `topic` exists only for MCAP and a future
kind brings its own. An `mp4` container without `index_uri` must list `pts_ns` or
`edited_pts_ns`, since EOF/SOF/MOE exist only in an index. A cross-sensor group naming a sensor
that declares no `clock`, or whose sensors end on different clocks after each one's
`clock_mapping`, is refused too: see
[Which clock sensors are compared on](#which-clock-sensors-are-compared-on).

`examples/data-integrity.yaml` declares what the v1 recipe ran implicitly: timing and frame
reordering on every camera, timing and position checks on GPS, and spread/overlap across the cameras.
`cosmos-curator pipeline template data-integrity` declares the same checks with
`timestamp_fields: [eof_ns, edited_pts_ns]`, so a first run can measure ordinary MP4s using
container presentation times without building an index. To require recorded EOF timestamps,
set the camera's `container.index_uri` and use `[eof_ns]`, the model default.
`cosmos-curator pipeline schema data-integrity` documents every setting.

`execution.no_progress_timeout_s` widens Ray Data's own 30-minute window, which is far too
short here: one task measures a session's streams in sequence, emitting nothing until the
whole session is done, and a recorder holding several multi-gigabyte videos that need a full
packet scan takes over an hour of cloud reads. At Ray's default such a run dies on its
slowest session — after every other one was measured, and before the commit that would have
made them readable. The two-hour default is not a bound anyone can prove, since neither the
stream count nor the stream size is capped, so the field is configurable: raise it for larger
sessions, or set `-1` to drop the check entirely. It stays finite by default so a genuine
deadlock is still reported rather than waited on.

Leaving a sensor's `expected_hz` null is the right default across a heterogeneous dataset,
since `resolve_expected_hz` then takes each stream's own nominal rate
(`ExpectedHzSource.HEADER`). Where a container reports no nominal rate it resolves to
`UNAVAILABLE`, and `run_metrics` builds no rate, gap or jitter metric at all — they come back
undefined for that stream rather than wrong. That is the `is_defined` null row in the
exit-status table. MCAP declares no nominal rate, so the config refuses rate, gap or jitter on an `mcap`
sensor without `expected_hz` rather than letting them skip.

**Metrics take sensor-data batches.** Each per-stream metric's `update(batch)` takes the
sensor library's data class (`GpsData`, `CameraData`) and reads its `sensor_timestamps_ns`,
the capture clock (the GPS position metrics read its positions too); for a camera, `container.timestamp_fields` decides which clock fills it.
The engine reads each stream once, feeding each batch to its sensor's per-stream metrics, so
memory stays bounded by the batch size. A cross-sensor metric then takes each finished
stream's first and last `sensor_timestamps_ns` with `add(start_ns, end_ns)`; a stream that
errored has no bounds, so only measured streams are compared, and a retried one counts once.

**GPS** is an MCAP topic of `foxglove.LocationFix` messages, opened with the same schema and
mapping `multimodal-split` uses:

- **Clock.** It is measured on the timestamp inside each message, the receiver's own record
  of the fix, so its row reports `timestamp_source: sensor`. Messages are read in the order
  they were written, not sorted by `log_time`, so a clock that steps backwards fails ordering
  even when `log_time` steps back with it. They are read through
  `McapContainer.scan(topic=...)` and `ProtobufDecoder` in bounded `GpsData` batches that
  check structure without sorting, so the defects this tool counts are kept.
- **Resampled clips.** Earlier `multimodal-split` versions used the output grid as each
  fix's timestamp and recorded the resampling method in each fix's `cosmos_curator.sampling`
  metadata. Measuring those clips would verify the grid. The first fix's resampling metadata
  is checked, and its presence causes a stream error.
- **Reads.** The file is streamed once in written order, one chunk at a time.
- **Empty recording.** A topic with no fixes is a stream error, since every check would skip
  and skipped checks pass.
- **Store.** A GPS stream row uses the `mcap_topic` selector with its topic as the value,
  and leaves `codec_name` and `has_bframes` null.

**Missing and ambiguous sources.** A declared sensor whose source matches no file in a
session, or more than one, leaves the session INCOMPLETE rather than passing on its other
sensors: nothing is read, and the session row records each unresolved sensor and why. A
session holding no files at all is empty instead, so a wrong session path still reads as one.

**Session metrics are declared.** `multi_sensor_spread` and `multi_sensor_overlap` run only
for a declared cross-sensor group, over its sensors' bounds. One metric may run in several
groups, such as a cameras-only group beside a cameras-plus-GPS one; each group's rows carry
its name. A GPS stream at
one fix a second starts and stops up to a second from the cameras by sampling alone, so a
group that should pass on healthy rigs lists cameras only.

`execution` names the three credential fields explicitly rather than taking the single
`storage_profile` that `robot-action-split` and `multimodal-split` take, because
`open_stream`, `list_session_files` and `content_identity` already take them individually and
this recipe passes them through. The two are not the same field under different names —
`storage_profile` selects a Curator profile while `s3_profile_name` selects an AWS one — and
[Root expansion](#root-expansion-shares-one-lister-with-multimodal-split) is where that
difference has to be handled.

`output.store_root` must be a local directory or an `s3://` prefix.
`get_lance_storage_options` raises on an `az://` root rather than silently writing an
unauthenticated store, so the config rejects one while resolving — because the store is
written last, and a typo should not cost a whole session. Both entry points share that one
check, in `DataIntegrityOutputConfig`. Sessions are local or `s3://` too: the config and
session expansion reject `az://` session paths, roots and session lists.

A null `store_root` is valid on `ResolvedDataIntegrityConfig`, because `di` shares this `kind`
and may report without persisting. A pipeline run may not, and one `kind` gives a field
validator nothing to tell the two apart by, so the pipeline resolves its configs with
`DataIntegrityPipelineConfig`, the same model with `output.store_root` required. The schema,
`pipeline validate`, `pipeline render`, and `run-pipeline` all refuse a null root before Ray
starts, and so does a run started through `python -m ...pipeline`, which resolves with the
same model.

### Input Contract

`input` accepts any combination of three forms:

- **`sessions`** — explicit session paths. The primitive case, and what the tests use.
- **`session_list_uri`** — a newline-delimited or JSON file of session paths, for large
  runs where the list is produced elsewhere.
- **`session_roots`** with **`session_depth`** — expand a dataset root by listing the
  prefixes below it. This is what makes a whole recording bucket usable directly.
  `session_depth` is validated at 1, the shared lister's native scope and the layout
  `di` documents; a deeper root is rejected rather than silently flattened, and
  supporting one is additive (see [Open Questions](#open-questions)).

At least one must be non-empty, and an expansion that yields zero sessions is a
configuration error rather than a successful empty run — the same rule `video_split` applies
to an input selection that realizes nothing.

#### Root expansion shares one lister with `multimodal-split`

Root expansion needs a delimiter listing, `list_objects_v2(Delimiter="/")`, and nothing
shared offered one: `S3Client.list_recursive_directory` in
`core/utils/storage/s3_client.py` pages every object beneath a prefix, and so does the
CLI listing wrapped around it. `multimodal-split` already had the listing this recipe needs,
private to that recipe: `_list_child_session_ids` in
`next/recipes/multimodal_split/discovery.py`, S3 through a paginated delimited list and local
through a `scandir` of immediate children. The primitive is storage-level rather than
recipe-level, so it is hoisted once and consumed twice rather than written a second time
here:

- `list_child_prefixes(s3_client, *, bucket, prefix)` in `core/utils/storage/s3_client.py`,
  holding the paginated delimited loop and its `FileNotFoundError` for a prefix that holds
  nothing. A thin `S3Client.list_child_prefixes(uri)` method delegates to it, so
  `multimodal-split` keeps the ergonomics it had.
- `list_child_directories(path)` in `core/utils/storage/storage_utils.py`, the `scandir`
  half, symlink semantics unchanged.

`multimodal_split._list_child_session_ids` keeps its own scheme dispatch and now calls both;
its tests pass untouched, which is what makes the hoist observably behavior-preserving.

**The hoisted S3 helper takes a client rather than building one**, and this recipe hands it
one built the same way as every other cloud read here:
`storage_cli.make_s3_client(source, s3_profile_name, endpoint_url)` — an AWS named profile
plus an explicit endpoint override, with boto3's default credential chain behind it. What it
must *not* do is build its own through `get_s3_client_config`, which reads Curator's own
creds file at `S3_PROFILE_PATH` and falls back to the NVCF secret store, raising when neither
exists. Those are two different credential namespaces, and a lister on the second one would
let a run measure a bucket it cannot enumerate. Since the client is now always an `S3Client`,
`sessions.py` calls the bound `S3Client.list_child_prefixes(prefix)` rather than the
module-level function.

Data integrity is local or `s3://` only, so `session_roots` on `az://` is rejected along with
any other `az://` session input.

Consuming it settles four smaller things:

- **The unit of reuse is the lister, not `discover_candidate_sessions`.** That entry point is
  typed to `MultimodalSplitInputConfig` and returns a `pa.Table` of
  `CANDIDATE_SESSION_SCHEMA` (`source_session_id`, `session_uri`). This recipe keeps its own
  three input forms above the lister rather than adopting that config.
- **No store column is renamed.** Their `session_uri` is the string this doc calls
  `session_path`, and their `source_session_id` is the child directory name — which is *not*
  the store's `session_id`. That stays `identity.session_id(session_path)`, a
  backend-namespaced digest. The child name belongs in logs, not in a row.
- **`limit` caps sessions there.** Theirs caps sessions, applied after dedup and sort. A
  session cap is worth having here too, as `session_limit`.
- **Local sessions stay absolute paths, not `file://` URIs.** The shared local lister resolves them with
  `os.path.abspath`, which is what `identity.normalize_source` does to a scheme-less source.
  A `file://` URI would keep its scheme verbatim there and hash to a different `stream_id`
  than the same file named by path.

---

## Work Granularity

**One Ray Data record per session, not per stream.** A task lists its session and then
measures every stream in it, in sequence.

The session is the unit because a session is what a check is about. Most metrics judge one
stream on its own, but the cross-sensor ones do not: how far apart the rig's sensors started,
how much of the session they were all recording for. Those have no per-stream task to run
in. Giving one worker the whole session is what makes them expressible without another
change to the execution model — and it is what the two session-grain metrics now use.

Throughput is a separate question from what the measurement is about, and it does not argue
the other way in practice. A rig carries the same sensor suite from session to session, so
sessions hold similar stream counts rather than skewed ones, and Ray Data hands the next
session to whichever worker frees up first. If a session ever does run long enough to matter,
the lever is inside the task — `measure_session` already takes `max_workers` for exactly this —
not a different record.

Aligning the unit of work first is what kept the store's session-grain half a schema
addition rather than a rewrite: each task now judges its session as well as its streams and
emits the three tables in [data-integrity-store-schema.md][store-schema] section 5. Both
tools reach that verdict through one function, the kernel's `run_metrics`, so a
session the CLI fails is not one the pipeline records as passing — and a session the CLI
skips for want of a shared sensor clock is not one the pipeline records at all.

Within a session the kernel's requirement is unchanged: each stream is read once, through
`open_stream`, which takes exactly one URI, and folded into every declared metric. The
cross-sensor groups then read only each finished stream's bounds, so they cost no second read.

### Ray Dataset Record Structure

Two record shapes — what the driver feeds in and what the stage emits — each a flat dict so
every record shares one Arrow schema:

```python
# driver-built input: one record per session
{"session_path": str, "nested": list[str]}   # nested: the run's sessions under this one

# after map(check_session): one record per session
{
    "session_path": str,
    "expected_sensor_inputs": int,  # sensors the plan needs
    "measured_sensor_inputs": int,  # all of them, or 0 when not measured through
    "incomplete": str,      # "" unless the session was not measured through, else why
    "listing_failed": bool, # whether the reason is that it could not be listed
    "failed_metrics": int,
    "failed_session_metrics": int,  # of the groups' verdicts, how many failed
    "rows": bytes,          # serialized {dataset_name: [store row, ...]}, the whole session
}
```

Every column is present on every record, whatever happened to the session, and one
constructor builds them all for that reason. `iter_batches` concatenates blocks, and a
column that is a string in one block and null in another has no common Arrow type to
concatenate under — which is why `incomplete` is `""` rather than null when the session was
measured through, and why an unlistable session still reports zeroed counters.

The counters are what the run summary is built from, and — for the last two — the exit
status: the driver cannot count sensor inputs before the run, since listing happens inside
the tasks, so it sums them as batches arrive.

Workers build the store rows rather than handing the session result back for the driver to
convert, for two reasons. The first is the per-stream `content_identity` HEAD: `write_run`
avoids issuing those serially only because the session CLI hands it `storage_stats` gathered
for its progress display, and a Ray driver has no such collection, so building rows
centrally would mean one blocking HEAD per stream inside that loop. Doing it in the worker
puts the request where the stream is already being opened. The second is that rows arrive
already stamped with their own session, which leaves the driver a plain appender with
nothing to regroup.

`rows` is opaque because the store keeps one Lance dataset per metric, each with its own
schema (`store_schema.MEASUREMENT_SCHEMAS`), so a session's rows do not share a single
Arrow type and cannot travel as typed columns of a single Ray record. The flat sibling
columns carry everything logging and the run summary need, so nothing reads `rows` except
the append step.

All Lance writes stay on the driver. Concurrent `append_rows` from many workers would race
to create the table on first write; Curator Next producers avoid that by creating or opening
their table once on the driver before any work (shared append publication's `open_target`),
and there is no reason to inherit the race.

A camera always measures video stream 0: a container holding more than one video stream has
only its first measured. `check_session` builds its rows through `store.session_rows`, the
same builder `di` uses, because `stream_key` hashes the selector alongside the source: a
second builder could fork stream identity from what `di` writes for the same file. `run_id` and `created_at` are
computed once on the driver and passed into `check_session`, so every row in one run shares
them.

## Pipeline Execution

```text
pipeline.run(config)
  │
  ├─ expand_sessions(config.input)          → list[str] of session paths
  │      explicit list + list file + root expansion; distinct; a session nested
  │      in another is kept, and the parent leaves its files to it; empty is a config error
  │
  ├─ run_id = store.new_run_id()            → one id for the whole invocation
  │
  ├─ ray.data.from_items([{"session_path": p, "nested": [...]} for p in sessions])
  │      .map(check_session)                → one record per session, carrying its rows
  │           lists the session, resolves one file per sensor, then measures them
  │           never raises: a session not measured through (unlisted, a sensor
  │           missing or ambiguous, a read that keeps failing) is an INCOMPLETE
  │           session row saying why, and nothing else
  │      .iter_batches()                    → finished sessions arrive on the driver
  │
  ├─ per batch, on the driver:
  │      sum the counters, then
  │      append_rows(...) → stream.lance, measurements/<metric>.lance (x5), evaluation.lance
  │                         session.lance, session_measurements/<metric>.lance (x2),
  │                         session_evaluation.lance
  │
  ├─ zero rows across every session         → error, before the commit; nothing visible
  ├─ commit_run(root, run_id=run_id, ...)   → run.lance; everything above becomes visible
  ├─ write_manifest(root, run_id=run_id, ...)  → manifest.json
  ├─ any session unlisted or incomplete     → IncompleteRunError, after the commit
  └─ return summary dict                    → PipelineRunOutput; runtime echoes it; exit 0
```

Items are wrapped into single-key dicts because `from_items` on bare strings names the
column `item`. Seeding from
`from_items` also spreads the sessions across blocks on its own. Were this recipe to seed
from `multimodal-split`'s discovery table instead, it would have to repartition first —
`ray.data.from_arrow` maps one table to one block however the table is chunked, so the whole
run would collapse into a single task.

One stage means the driver never holds the run: nothing is materialized between listing and
measurement, and a batch of finished sessions is the most that crosses it. It also means
there is one concurrency knob rather than two. Listing is IO-bound and measurement is
decode-bound, which would argue for sizing them separately, but a task now does both, so
`session_concurrency` sizes the pair; each task takes Ray's default single CPU, since the
engine decodes one stream at a time.

The cost of one stage is that the run's stream count is not known until every session has
been listed. Two things follow. The summary counts are summed from the batch counters as they
arrive rather than known up front, and the "nothing measured anywhere" error can only be
raised after the append loop — which leaves rows written but uncommitted, and therefore
invisible, exactly as any other run that does not reach its commit. That error names *every*
way it got there, not the first one it found, because they ask different things of an
operator: sessions that could not be listed (the paths or the credentials), streams that
could not be reached (the credentials or the endpoint), and sessions that genuinely hold no
files (the session paths). A session that holds files but none a sensor's source matches is
INCOMPLETE instead, with that sensor recorded as missing. A run can arrive by several of those roads at once — one
stale path beside two empty sessions is a mix, not a single cause — and naming one would send
an operator after the wrong thing, with no summary and no readable row behind it to correct
the impression.

De-duplicating sources is no longer possible mid-run, and does not need to be: a session
leaves the files of any session nested inside it to that session (see [One source reached
twice in one run](#one-source-reached-twice-in-one-run)), so no source is reachable from two
of them.

Retries happen inside the worker, not around it, because nothing escapes the worker at all.
`configure_ray_data_stability` (`next/core/ray_runtime.py`) sets
`DataContext.max_map_retries = 3` with `retried_map_errors` limited to transient transport
failures — `OSError`, `ConnectionError`, `TimeoutError`, `EndpointConnectionError`,
`ReadTimeoutError`, `IncompleteRead` — which is the class of error a long S3 `GET` hits. That
machinery only sees exceptions that *escape* the map function, and `check_session` never lets
one out, so it never fires here; the helper's own docstring says as much of any recipe that
turns IO errors into per-item outcomes. The call stays because it is the shared default for a
`next/` Ray Data driver and would still cover a genuine bug escaping the UDF, but no failure
this design reasons about reaches it.

Two things about that machinery are worth stating, because reaching for it was the earlier
plan. Its patterns are matched as substrings of the formatted `"ClassName: message"`, so the
`OSError` entry only ever matches an exception literally *named* `OSError` — a
`FileNotFoundError` from a stale session path never qualified. And a map error that exhausts
its retries aborts the dataset, since `max_errored_blocks` is 0 by default and a block holds
several sessions, so the run that dies takes every session already measured with it.

The retry that does fire is in `session_runner.measure_session`, which reads
`execution.session_attempts`. One `run_metrics` call is one attempt, so a transient transport
error reopens every source and measures the session again. A session that fails every attempt
is one INCOMPLETE session row saying why, not a failed run, and a read timeout is never
recorded as a data-quality finding. `di` uses the same loop through `run_session`, so one
config cannot mean three attempts under Ray and one without it.

Listing has no retry, which is a real cost of catching it here rather than letting it escape:
a transient blip while listing costs that session its measurement for this run, where the
map-level retry would have given it two more attempts. Accepted rather than overlooked. The
retry only ever applied to a listing failure that had already put the whole block at risk,
the run now names the unlisted session and exits nonzero rather than quietly covering less,
and a bounded retry around the listing itself — the shape the session retry already has — is
additive if blips prove common in practice.

Which failures count as transient is decided by a short list of exception class names in
`session_runner`, matched against the raised exception's MRO — a third copy of Ray's own list
in principle, but not in practice: the two existing copies (`_MAP_RETRY_PATTERNS` in
`next/core/ray_runtime.py` and its twin in the legacy `_runtime.py`) are private, and
`next/AGENTS.md` forbids `next/` importing the legacy tree at all. Matching the hierarchy,
which Ray's string match cannot do, is also what lets this list be shorter: bare `OSError` is
deliberately absent, because here it would drag in `FileNotFoundError` and `PermissionError`
and spend the whole budget re-confirming that a path is still missing.

---

## Persistence

One `run_id` for the whole invocation, and one commit as the last dataset write, so a run
that dies partway through leaves rows that are present but never believed by a reader. See
[Data-Integrity Store — Lance Schema](data-integrity-store-schema.md), section "One run,
several tables — so a run needs a commit point". This recipe does not change that rule,
only how many sessions precede it.

The driver's whole sequence is already public API, and not a novel use of it: `reevaluate`
already writes this way, calling `append_rows` and then `commit_run` directly rather than going
through `write_run`. `storage_options` is built once with
`get_lance_storage_options(root, ...)` — the `storage_cli` helper that `store.py` and every
`read_*` already use — and passed to the appends and the commit below; `write_manifest` takes
the profile and endpoint themselves instead:

1. `append_rows(rows, join(root, dataset), schema, storage_options)` per dataset, as
   batches of finished sessions arrive — `stream.lance`, the `measurements/<metric>.lance`
   (`store_schema.metric_dataset_path`, one per entry in `INSTRUMENTS`), and
   `evaluation.lance`; then the session-grain three, `session.lance`, two
   `session_measurements/<metric>.lance` (`store_schema.session_metric_dataset_path`, one
   per entry in `SESSION_INSTRUMENTS`) and `session_evaluation.lance`.
2. `commit_run(...)` once, appending the single `run.lance` row that makes everything above
   visible. Its `num_streams` is every sensor input the invocation recorded in
   `stream.lance`. `reevaluate` is the only caller passing null there, because a re-judge
   touches no sensor.
3. `write_manifest(...)`, overwriting the store's single `manifest.json` to describe the
   most recent run.

What remains unproven is scale and the cloud paths, not the store contract.

Nothing is grouped by session on the way in. Every row already carries its own
`session_path`, stamped by the worker that produced it, so the driver appends in arrival
order and per-session provenance survives without a groupby. Row payloads cross the driver a
batch at a time rather than a run at a time, and for the whole run it holds only the session
list and the counters.

### What this needs from `store.py`

Two renames: `_stream_row` and `_measurement_row` become `stream_row` and
`measurement_row`, joining the already-public `build_evaluation_row`, with `write_run`
updated to the new names. `write_run` gathers a whole session before writing anything, which
a driver measuring thousands of streams across many sessions cannot do, so the builders it
uses are the public seam a driver needs. Workers then build every row through public API —
`content_identity` for provenance, `stream_key(result)` for the dedup key, `instrument` for
each result's spec, and the three per-stream builders — plus `session_key` and the three
session-grain builders for the session's own rows. `content_identity` has to be handed the
run's `s3_profile_name` / `endpoint_url`, exactly as `write_run` hands
them: it never raises, so an unprofiled `HEAD` records empty provenance instead of failing.

The session-grain half then added what it needed: three builders, `session_key`, three dataset
names and a dedup key of their own, and `STORE_SCHEMA_VERSION` at 2 — all of it additive, so a
version-1 store still reads (see [data-integrity-store-schema.md][store-schema] section 5).
Sensor timestamps then took it to 3 by adding `timestamp_source` to `stream.lance`, which is
*not* additive: an append has to match the dataset's schema, so a store written at 1 or 2 needs
a fresh root rather than a migration. Version 5 adds the declared sensor names and the named
clocks (`stream.lance.timestamp_field` and `clock`, and `clock` on every session metric row),
also with a fresh root.
What did not change is the commit rule, or `write_run`'s one production call site,
`store_cli.persist_run`, which is what both entry points go through, so neither changes.

### The run row's `session_path` is null

`commit_run` and `write_manifest` both take a scalar `session_path` describing the run as a
whole. A multi-session run passes `None`, which the schema permits
(`store_schema.py:157`). A single-session run has one session path to name and passes it;
this is the only caller that has none.

This is not the rejected alternative below. That one passes `None` *down into every row*,
erasing `session_id`, `session_path` and `relative_key` per stream. Here only the
run-level summary is null and the data rows keep their own session. Nothing reads a run row
by session either: `completed_runs` selects the `run_id` column alone, and `read_runs`
sorts by `(committed_at, run_id)` without filtering.

### `session_rollup` answers a wider question now

`session_rollup(root)` takes no session argument: it reads every committed stream and verdict
under the root and reduces them to one status. On a store `di` wrote, that is a session
verdict; on a store this recipe wrote, it is a whole-dataset verdict under the same name. No
stored row changes, and nothing in the pipeline calls it — `session_id` and `session_path` are
on every row, so a per-session rollup is a group-by away. Adding that argument is follow-up
work rather than part of this recipe.

### One source reached twice in one run

`stream.lance` and the metric tables de-duplicate on `stream_id` alone, ordered by
`created_at` DESC then `run_id` DESC. `stream_id` hashes the absolute source, its
`(selector_type, selector_value)` pair and the sensor name, deliberately independent of the
session it was discovered under, so `di` and this recipe produce one row for the same bytes rather than
two (store schema, "Dedup keys" and "Stream identity").

Every row in one invocation shares one `run_id` and one `created_at`. So if a source is
reached through two session paths — overlapping `session_roots`, a repeated entry, or a root
nested inside another — its two rows collide on the key with nothing left to break the tie.
`_latest_per_key` sorts on `(created_at, run_id)` and keeps the first row per key, so the tie
falls through to Lance's physical row order: stable for a given dataset, but decided by which
Ray task finished first rather than by anything meaningful. One row wins, the other's
`session_path` goes with it, and nothing reports that it happened. Writing one run this way
confirms it: two sessions sharing a source leave a single stream row, carrying whichever
session was appended first. This is the one way the design can lose the per-session
provenance it exists to preserve.

Expansion is therefore the only place this is prevented, since each session is measured on
its own and no later stage sees two of them together. `expand_sessions` returns distinct
paths and keeps every one of them. A session nested inside another — matching whole path
segments, so `clips/a` encloses `clips/a/b` but not `clips/ab` — is measured on its own, and
the enclosing session's listing leaves out every file under it. Each file is therefore
listed by exactly one session: the innermost selected one that holds it.

Two spellings of one path and two paths for one source are all this catches. Two genuinely
distinct sessions that both point at the same bytes — through a symlink, or a bucket alias —
would still collide, and are out of scope: nothing in a listing distinguishes them.

`tool` is `"data-integrity"`, joining the existing `di` / `di-reevaluate` values; the comment
in `store_schema` that enumerates them needs the new entry.

One invocation applies one threshold policy. `commit_run` takes a single `thresholds` and
stamps `policy_id(thresholds)` on the run row and on every evaluation row, so the `checks:`
block configures the run rather than individual sessions.

## Failure Isolation and Exit Status

Nothing propagates out of `check_session`. A session is measured through or it is not:
`run_metrics` reads every sensor the plan needs in one attempt, and any error reading one
propagates to `measure_session`. A transient transport error is retried, a whole session at a
time; anything else, or a transport error that exhausts `execution.session_attempts`, leaves
the session INCOMPLETE. Its `session.lance` row carries the error, and it has no rows in any
other dataset.

That applies to bad data too, for now: a corrupt file makes its session INCOMPLETE rather than
producing a per-stream error row. Telling corrupt data from an unreachable source needs a
sensorlib media-error base class (MP4 has a partial one, `UnindexableVideoError`; MCAP and
protobuf raise bare `ValueError` or `EOFError`), which is a follow-up. Writing no measurement
rows for an INCOMPLETE session also means a token that expires halfway through a fleet run
cannot supersede an earlier healthy measurement with a manufactured error.

Data-quality FAILs are ordinary evaluation rows. Neither they nor INCOMPLETE sessions reach
the pipeline's exit status directly: the run commits what it measured and then raises
`IncompleteRunError` when any session was not measured through.

`sources.error_chain`, `sources.error_code` and `sources.http_status` read an S3 failure's code
and status through `smart_open`'s `IOError` wrapper, which keeps the `botocore` error only as
`backend_error` and `__cause__`.

**Which clock a stream is measured on.** A camera's `container.timestamp_fields` is an
ordered preference shared with `multimodal-split`: `eof_ns`, `sof_ns`, `moe_ns`, `pts_ns`,
`edited_pts_ns`, defaulting to `[eof_ns]`. Each stream is measured on the first field available
to it, and a stream with none leaves its session INCOMPLETE — the run carries on. A stream with a
current `mp4-index` row takes its clock from that row alone; EOF/SOF/MOE come from an index
extension, and plain `mp4-index` output has none of them. For any other stream, EOF/SOF/MOE
are unavailable; explicitly selected `pts_ns` and `edited_pts_ns` are read from the video's
own index, without and with the edit list; a non-MP4/MOV file is an error naming the
container. `dts_ns` is not offered, because decode order
always ascends and so cannot fail the ordering metric.

**Presented frames on `edited_pts_ns`.** `edited_pts_ns` measures only the frames a sequential
decode presents (`Mp4Index.presentation_positions()`), so samples an edit list trims, such as a
stream-copy trim's lead-in, are left out whether the timeline comes from a manifest row or the
video. The measured timestamps keep the edit shift; an edit starting mid-frame is not rebased so
that the first presented frame sits at zero. `pts_ns` measures every sample. Selection refuses the
layouts listed under
[presentation selection](sensor-library-mp4-parsing.md#complete-timelines-and-presentation-selection)
— a zero-length edit segment on a nonfragmented track, and an edit list on a track with samples in
both `moov` and fragments — which leaves an `edited_pts_ns` session INCOMPLETE like any other read
failure. Earlier releases measured the full edit-shifted timeline on `edited_pts_ns` on both paths,
trimmed samples included. Re-evaluation only rejudges stored measurements, so rerun measurement on
affected streams to refresh their sample counts and bounds.

**Timestamp-only access.** A camera is a composed sensorlib `Sensor` over an `Mp4Index`
(`Mp4Container` + `CpuVideoDecoder`); its batches carry the index's timestamps in presentation
order, and the container's source refuses every read, so decoding a frame raises. A file with
a usable manifest row is measured from that row without opening the video. Any other file is
indexed with the sensor library's `index_video`. Batches preserve the presentation order,
duplicates, and recorded-clock regressions.

**Recorded clocks require an index.** Data-integrity never probes or reads timestamp NPY
sidecars or derived-clip marker files. A stream without a usable index cannot supply
EOF/SOF/MOE, even if legacy artifacts exist beside its video. With the default `[eof_ns]`,
that leaves its session INCOMPLETE. Explicitly listing `pts_ns` or `edited_pts_ns` permits
measurement on container PTS instead. An index remains optional for those modes.

**This recipe grades source sessions.** Container PTS describes the mux's timeline rather
than the recorder's clock. Indexed EOF/SOF/MOE must have established acquisition-time
provenance; a resampling grid does not establish rig synchronization.

The selected clock also decides the session grain. `run_metrics` rolls each group's
sensors' clocks into one value — `sensor` only when every one of them
reported it, else `container_pts` or `mixed` — and both session-grain metrics declare
`requires_sensor_timestamps`, so on anything but `sensor` they never run. Their rows are
written all-null and their verdicts are `SKIPPED`, naming the clock that was measured instead.
Storing the numbers would be worse than storing nothing: a mux puts every camera on one
regenerated grid, so the zero spread it produces is the encoder's, and a stored zero is one
`di-reevaluate` would rebuild into a pass. `session.lance.timestamp_source` carries the cause,
because a null row cannot.

### Which clock sensors are compared on

Sensor timestamps on every stream are not enough to compare them: a camera's EOF and a GPS
fix can both be sensor timestamps on clocks that never agreed. Each stream therefore records
the `TimeAxis` it was read on, the timestamp field and a named clock, in
`stream.lance.timestamp_field` and `clock`:

- **Sensor timestamps** are on the sensor's `clock`. A cross-sensor group may name only sensors
  that declare one, since an undeclared clock is named after the sensor and so is shared with
  no other.
- **Container PTS** is on each video's own media timeline, `media:<source>`, shared with no
  other file.

A cross-sensor group compares bounds only when every stream lands on one clock. A sensor's
`clock_mapping` names a `clock_mappings` entry (`paired_values` or a `chain`, as in
`cosmos_curator.sensors.clock_config`), and each stream's start and end are mapped through it
before comparing. The clock compared on is stored in each session metric row's `clock`.

For example, cameras on the vehicle clock and GPS on its receiver clock, compared on the
vehicle clock:

```yaml
sensors:
  front_camera:
    type: camera
    source: front_camera_file
    clock: vehicle                  # EOF/SOF/MOE are on this clock
    container: {kind: mp4, index_uri: s3://example-bucket/mp4-index/manifest.lance, timestamp_fields: [eof_ns]}
  rear_camera:
    type: camera
    source: rear_camera_file
    clock: vehicle
    container: {kind: mp4, index_uri: s3://example-bucket/mp4-index/manifest.lance, timestamp_fields: [eof_ns]}
  gps:
    type: gps
    source: gps_recording
    expected_hz: 1.0
    clock: gps                      # without clock_mapping, rig_sync below is refused at load
    clock_mapping: gps_to_vehicle
    container: {kind: mcap, topic: /gps}

metrics:
  camera_sync:
    sensors: [front_camera, rear_camera]
    metrics: [multi_sensor_spread, multi_sensor_overlap]
  rig_sync:                         # multi_sensor_spread again: each group's result is stored under its name
    sensors: [front_camera, rear_camera, gps]
    metrics: [multi_sensor_spread]

clock_mappings:
  gps_to_vehicle:
    kind: paired_values
    source_clock: gps
    target_clock: vehicle
    source_timestamps_ns: [0, 100000000000]           # the same events, read on the gps clock
    target_timestamps_ns: [5000000000, 105000000000]  # and on the vehicle clock: GPS reads 5 s behind
```

Two sensors that already share a clock need only the same `clock:` name and no mapping.

Where there is no common clock, the outcome depends on when it is known:

| Case | Result |
| --- | --- |
| A group's sensor declares no `clock` | Config refused at load |
| Declared clocks of a group's sensors differ, and no mapping joins them | Config refused at load |
| A sensor is on container PTS | `SKIPPED`, naming the clock, as above |
| A sensor's bounds fall outside its mapping's measured pairs | `SKIPPED`: no common clock |
| A group's sensor has no file, or two | the session is INCOMPLETE and nothing is measured |

A bound outside the mapping is a skip, not an error: the sensors themselves are fine, and
the mapping does not extrapolate past its measured pairs unless `max_extrapolation_ns`
allows it.

**We could not reach the session.** A listing failure — a stale path, a moved bucket, a
denied prefix, an expired token — comes back as `listing_failed`, with the cause in
`incomplete`, on that session's record *and* as a `session.lance` row with `error` set. Writing the row is the only way that path
is recorded at all. The run still raises `IncompleteRunError` — the row explains the gap, it does not make
the run complete.

Sessions not measured through, for either reason, are why a run has a third outcome: **completed, but did not cover its input.**
The driver commits everything it measured, writes the manifest, and only *then* raises
`IncompleteRunError`. Ordering is the whole point — the measurements are durable and readable,
and the nonzero exit says only that the coverage is short. A stale entry in a manifest of
thousands of session paths is close to inevitable, and it should cost the run its exit status,
not its rows. A raising run is reported by its exception's text and nothing else —
`{"ok": false, "error": "runtime", "message": ...}` under `--json`, the propagated traceback
otherwise — so that message has to stand alone: it names the run id, the store root, the
counts, and up to five unlisted or incomplete paths before summarising the rest.

Closing the gap means re-running, which re-measures the sessions that already succeeded as
well: the store keeps the newest row per key, so the result is correct
rather than cheap. Covering only what was missed is incremental restart, which stays a
[non-goal](#non-goals).

A session that lists cleanly and holds nothing is not a failure of the *run* — an empty
session is a legitimate finding about the input — but it is counted and reported, because a
stale S3 prefix lists clean and empty too, and the count is the only thing that separates
"the prefix moved" from "this session has no video in it". Its own verdict is a different
question: nothing was measured, so the session rolls up `INCOMPLETE`, exactly as a live
report grades one.

| Situation | Persisted as | Exit |
| --- | --- | --- |
| Metric FAIL against the thresholds | evaluation row | 0 |
| Cross-sensor metric FAIL against the thresholds | `session_evaluation` row, keyed by group | 0 |
| Metric ran but was undefined on too little data | measurement row with `is_defined` false, plus a `SKIPPED` evaluation row | 0 |
| Metric never ran, with no usable rate | measurement row with `is_defined` null, plus a `SKIPPED` evaluation row | 0 |
| No sensor clock, with container PTS listed in `container.timestamp_fields` | stream row measured on `container_pts`, recorded in `timestamp_source` | 0 |
| Group whose sensors were not all on sensor times | session measurement row with `is_defined` null and every metric column null, and a `SKIPPED` verdict naming the clock. A re-judge cannot turn it into a pass | 0 |
| Group of one sensor, on sensor times | session measurement row with `is_defined` false and `num_sensors` 1, plus a `SKIPPED` verdict | 0 |
| A sensor's source matched no file, or several | `session.lance` row: INCOMPLETE, with `unresolved_sensor_names` / `unresolved_reasons`, nothing else | nonzero, after the commit |
| A read failed: unreadable or corrupt file, no requested clock, expired token, 403, 5xx, or an exhausted transport budget | `session.lance` row: INCOMPLETE, with the error, nothing else | nonzero, after the commit |
| Session listed cleanly and held no files | `session.lance` row: INCOMPLETE, "the session holds no files" | nonzero, after the commit |
| Session that could not be listed | `session.lance` row with `error` set, and nothing else; counted and named by the failure | nonzero, after the commit |
| Invalid config, or an input set expanding to zero sessions | nothing | nonzero |
| Nothing measured anywhere | rows may exist, uncommitted and unread | nonzero |
| Ray execution failure | rows may exist, uncommitted and unread | nonzero |
| Store write or commit failure | nothing visible to a reader | nonzero |
| Interrupted with Ctrl-C | rows may exist, uncommitted and unread | nonzero |

A run that covered its input returns `{"run_id", "sessions", "sensor_inputs",
"unlisted_sessions", "incomplete_sessions", "failed_metrics", "failed_session_metrics",
"store_root"}`, which the kind's `run` wraps in a `PipelineRunOutput` — the dict as
`json_payload`, plus a one-line `message` naming the run id, the sensor-input count and the
findings. Findings are counted there, never encoded in the exit status.
`unlisted_sessions` and `incomplete_sessions` are always zero in that payload, since a run
reaching it has none; when they are not, the same counts arrive in the exception's message
instead. Per-session progress is logged at INFO.

---

## Module Inventory

New, under `cosmos_curator/next/recipes/data_integrity/`:

| File | Contents |
| --- | --- |
| `config.py` | Strict, frozen Pydantic models for `kind: data-integrity`. Field descriptions in `ResolvedDataIntegrityConfig` and its sections supply the schema. `DataIntegrityPipelineConfig` requires a store root for pipeline runs. The `di` tool can use the base model without a store. Both accept dotted overrides through `.resolve` and `.resolve_data`. |
| `sessions.py` | `expand_sessions(input_config, *, execution)` for the three input forms, over the shared child-prefix listers |
| `processing.py` | `check_session(record, *, config, run_id, created_at) -> dict`, the Ray UDF, over `discover_session(session_path, *, config) -> list[str]`; nothing raises, and every outcome is a column |
| `pipeline.py` | driver `run_config(config) -> dict` plus an argparse `main()`, and `IncompleteRunError`; the only module that imports Ray |
| `pipeline_kind.py` | `PIPELINE_KIND = ConfigPipelineKind(...)`: the `DataIntegrityPipelineConfig` model, the template's example inputs, and a `_run` that imports the pipeline lazily (`noqa: PLC0415`) and builds the run message; template, validation, rendering and schema are derived from the model, and `prepare_run` resolves the config before returning the run |

Modified: `store.py` (the two renames above), `session_runner.py` (`plan_session`,
`measure_session` and the session retry), `store_schema.py` (the `tool` comment at `:155`,
one word), `core/utils/storage/s3_client.py` and `storage_utils.py` (the two hoisted listers),
`next/recipes/multimodal_split/discovery.py` (repointed at them), and
`pipelines/builtin_pipeline_kinds.py` (one `module:attribute` entry). The two
composition-root tests that pin the registered names —
`tests/cosmos_curator/pipelines/test_builtin_pipeline_kinds.py` and
`test_pipeline_app.py`, which spells the same list into an error message — change with it.

## Relationship to the `di` tool

`di` is the single-session tool, and takes the same config this recipe does rather than its
own flags; a lone video is simply a session of one sensor.

| Concern | `di` | `data-integrity` |
| --- | --- | --- |
| Unit of input | one session, which may be a lone video | many sessions |
| Session enumeration | `input.sessions`, exactly one entry | expanded from `input`, all three forms |
| Concurrency | `ThreadPoolExecutor` over sensors (`execution.stream_concurrency`) | Ray Data over sessions (`execution.session_concurrency`) |
| Entry point | config file + four output flags | config file + `pipeline_runtime` |
| Metric kernel | shared | shared |
| Store | optional (`output.store_root` may be null); `write_run` | required; `append_rows` then `commit_run` |
| Exit status | `PASS` / `FAIL` / `INCOMPLETE` as 0 / 1 / 2 | 0 on full coverage, nonzero on operational failure or short coverage |
| Session not measured through | `INCOMPLETE` with the reason, in the report | a session row with the reason, and the run exits nonzero |

The last three rows are the only ones where this recipe deliberately behaves *differently*
rather than simply doing more, and all three follow from scale. A nonzero code on FAIL is
useful in an interactive tool; a pipeline over thousands of sessions must not report a
data-quality finding as a job failure. Likewise, for one session an incomplete session is a
line in a report the operator is already reading, while for a fleet run it is a row and a
nonzero exit after the commit. And a pipeline run's committed rows are its entire
output, so it cannot be allowed the null store root that lets `di` print a report in an
environment carrying neither Lance nor Ray.

---

## Alternatives Considered

**One run per session, N runs per invocation.** Call `write_run` once per session and skip
the two renames entirely. Rejected because it writes N rows to `run.lance` and overwrites
`manifest.json` N times for one invocation, so "what did this invocation do" stops being
answerable from the store and no row's `num_streams` describes the invocation as a whole —
which is the run-level provenance this recipe exists to add.

**Aggregate every session into one `write_run(session_path=None)` call.** Also needs no
store change. Rejected because a null `session_path` there propagates into every stream,
measurement and evaluation row, nulling `session_id`, `session_path` and `relative_key`
per row — the provenance that has to survive. Passing null for the run row alone, as
[Persistence](#persistence) does, is a different thing.

**Stream-granularity Ray records, listed in a stage of their own.** Buys one thing today: a
global listing pass can de-duplicate sources, where the single stage relies on the nesting
guard instead. Rejected because a cross-sensor check has no per-stream task to run in, so
this would need the decision reversed later rather than extended — see [Work
Granularity](#work-granularity).

**Session-grain store rows to match.** A `session.lance` table, and verdicts that hang off a
session rather than a stream, is what a cross-sensor check ultimately needs. Deferred at the
time and since built: aligning the unit of work first is what kept it an additive schema
change, and the three tables are specified in [data-integrity-store-schema.md][store-schema]
section 5.

**Reuse `session_runner.run_session` inside a Ray task.** Attractive because it is the
existing single-session orchestrator. Rejected for what surrounds the loop rather than the
loop itself: it re-runs discovery and owns the progress hooks a CLI needs. `check_session` calls `measure_session` directly
instead, which is the part that is shared. Its `max_workers` pool is the shape an
intra-session concurrency knob would take if one is ever wanted — deferred, not rejected,
and until then there is only one knob because the pool's default is a single worker.

**Keep measuring the readable sensors of a session when one fails.** What the first
implementation did, recording the failed one as an errored or dropped stream. Rejected with the
move to sensor inputs: a cross-sensor verdict judged without one of its sensors describes a
different rig, an errored row's `error` reads as a claim about the data that an expired token
can manufacture, and a dropped stream let a session PASS with a file missing. A session is now
measured through or reported INCOMPLETE with the reason.

**A per-session error row for an unlistable session.** Deferred while there was no
session-grain table to write it to, and now what happens: the row carries `error` and the
run still raises, so a reader can query the stale path instead of reading it out of an
exception message. The count in that message stays, since a run's coverage is a fact about
the run.

**Validate the whole manifest up front, before Ray starts.** Attractive because it makes a
stale path cheap to find. Rejected as the primary answer: proving a path listable is proving
it listable *now*, so it is one more round trip per session against the same failure modes,
and a token that expires mid-run is untouched by it. It is additive later as a fast-fail
convenience, not as the contract.

One narrow case does validate up front: each camera's `container.index_uri`. `run_config`
opens each named `mp4-index` manifest on the driver, before it lists a session and before Ray
starts, so a configured manifest that cannot be opened, or is not built, fails the run early.
Each worker process then opens it again, once, and reuses it across its sessions. That is not
the rejected alternative above: it proves a config setting rather than a path's liveness. It fails rather than falling back because the index decides which *clock* the run
measures on: scanning the videos instead would put part of the run on media PTS
where the rest is on indexed EOF, a difference no stored row explains. A manifest that is readable but
does not cover a video, or whose row no longer matches its bytes, still falls back to reading
that one video's explicitly selected container PTS, or leaves the session INCOMPLETE when
none of the requested clocks is available — that is a miss, not a misconfiguration. A
configured manifest that does not exist fails `di` and a run alike: it is read as a typo,
not as an index still to build.

**A bespoke argparse entry point reusing `di`'s exit codes.** Rejected: that returns
1 on a data-quality FAIL. `pipeline.py` keeps an argparse `main()` for local iteration, but
it mirrors the runtime's contract.

**A recipe-local delimiter lister.** Rejected because `multimodal-split` already has the same
listing: `curator-next.md`'s rule is that reuse waits until something else needs
it, and something else now does.

---

## Delivery Plan

1. **Prep** — the two store renames with `write_run` following, the per-stream retry, and the two listers hoisted out of `multimodal-split`. Each is
   small enough to review on sight, and together they unblock everything else.
2. **Config, input contract, processing, CLI registration** — everything except Ray. This
   establishes the exit-status and summary contract early, as `robot_action_split` did.
3. **Ray Data wiring** — the per-session `map` stage, the concurrency knob, and the
   local-Ray tests.
4. **Example config** — plus a run against a multi-session cloud subset, which is the one
   claim on this page that a local run cannot make.

## Testing Strategy

Under `tests/cosmos_curator/next/recipes/data_integrity/`:

| Test | Asserts |
| --- | --- |
| `test_config.py` | resolution, dotted overrides, the pipeline model's required store root, and the rejections: an empty input block, an `az://` or bucketless store root, a deeper `session_depth`, the underscored kind |
| `test_sessions.py` | all three input forms, S3 roots against a fake lister; empty expansion raises; overlapping roots and repeated entries collapse to distinct sessions; a nested session is kept and its parent leaves its files to it, while a session merely sharing a name prefix is not nested |
| `test_processing.py` | a session yields a row per sensor input, its measurement and evaluation rows, and its own `session.lance` row with its groups' measurements and verdicts; a failing group metric is counted in `failed_session_metrics`; an unlistable, ambiguous or unreadable session is recorded as an INCOMPLETE session row saying why, with nothing beneath it; every record carries every column, at one type |
| `test_pipeline.py` | local Ray over several sessions: one committed `run_id`, each session's `session_path` on its own rows; a stale or incomplete session alongside good ones raises `IncompleteRunError` *after* the good sessions are committed and readable; a run where nothing was measured commits nothing and names every cause; a nested session path is measured on its own, its files left out of its parent's; an unwritable store root fails the run |
| `test_pipeline_kind.py` | The example permits container timestamps on unindexed cameras. The schema and config operations require a pipeline store root. The run message reports findings while allowing the run to succeed. |
| `test_store.py` (extend) | a caller can assemble a run from the public builders, `append_rows` and `commit_run` |
| `test_session_runner.py` | each sensor resolves to exactly one file, and a missing or ambiguous one leaves the session INCOMPLETE without opening anything; a transport error retries the whole session up to `session_attempts`, and a malformed file or a missing path is never retried; an interrupt cuts the backoff short instead of waiting it out |

In `test_builtin_pipeline_kinds.py`, `test_every_recipe_kind_is_registered` checks the registry against
the recipe exports on disk. The CLI uses the registered names in its help and unknown-kind errors.
`test_importing_composition_root_pulls_in_no_third_party_dependency` covers lazy imports.
`test_next_kind_templates_are_runnable_and_documented` validates each printed template, and
`test_config_operations_load_only_client_packages` checks the host dependency boundary.

The boundary is this recipe's own seams. `open_sensor`, the instruments and the evaluators
are already covered by the kernel and recipe suites and are not re-tested here.

---

## Open Questions

**How should `session_depth` reach a lister that only returns immediate children?** The
shared lister stops at one level, which is all `multimodal-split` needs, since a session there
is always a direct child of the prefix. Depth 1 is therefore what ships, and a deeper root is
rejected. Supporting one later means either walking level by level from the driver — one
delimited list per prefix, which fans out quickly — or giving the shared lister a depth
argument and letting it walk for both recipes. The same question decides whether a glob is
worth supporting instead of a fixed depth: more general, but it invites recursive listing
costs on a dataset this size. Either way it is additive, and nothing above needs rework for
it.

Three earlier questions are settled, and the sections above describe the outcome rather than
the choice:

- The two store row builders are public, so a driver can compose a run from one place instead
  of per-call `noqa`s or one run per session.
- `check_session` reuses `measure_session` rather than restating its wide catch, and the
  bounded retry is the session retry there, read from `execution.session_attempts`.
- `session_concurrency` takes a plain default. `next/AGENTS.md` forbids `next/` importing
  the legacy `pipelines/ray_data` tree, which is where the helpers that would size it from
  the live cluster live, so promoting them is that migration's work rather than this
  recipe's.

---

## Acceptance Criteria

The first implementation is complete when:

- one invocation over multiple sessions writes exactly one `run_id` into one store root,
  and every row carries the `session_path` and `session_id` of the session it came from
- a run whose inputs include data-quality failures exits 0, persisting them as evaluation
  rows; a session with an unreadable, missing or ambiguous input is an INCOMPLETE session
  row saying why, and the run commits the rest before exiting nonzero
- invalid config, a Ray execution failure, and a failed store write each exit nonzero, and
  no data-quality finding produces a nonzero exit
- a run whose input includes a session that cannot be listed still commits every session it
  did measure, exits nonzero, and names the unlisted path in what it reports
- a session not measured through leaves no sensor rows, so an earlier run's measurement of
  its sensors is still the newest row a reader resolves to
- an input set that expands to zero sessions is rejected as a configuration error
- a session path nested inside another configured session is measured on its own, and its
  files are left out of the enclosing session's, so no two rows in a run collide on `stream_id`
- a store written by `di` is readable and appendable by the pipeline, and a store
  written by the pipeline is re-judgeable by `reevaluate.reevaluate()` (which stamps
  `tool="di-reevaluate"` and keys off `measurement_run_id`), across both grains and with
  only additive schema change — a version-1 store still reads
- `di` keeps its current output and exit codes
- `cosmos-curator pipeline template` and `pipeline schema` accept `data-integrity` as their
  kind argument, `pipeline validate` / `pipeline render` accept a `kind: data-integrity`
  config, and the underscored spelling is not accepted anywhere
- `pixi run run-pipeline` executes the recipe from a config file
- `python -m cosmos_curator.next.recipes.data_integrity.session_cli --help` still does not
  import Ray
- the pipeline runs end to end over a multi-session subset of the target bucket and
  persists a committed run

## Non-Goals

- new metrics or new modalities
- distributed re-evaluation from stored measurements
- restarts after failure, and idempotent re-runs
- any change to the shared storage CLI helpers, or to `di` behavior
- any *non-additive* change to the Lance schema: the session-grain tables were added at
  `STORE_SCHEMA_VERSION` 2, and no existing dataset, column or dedup key moved. (Scoped to
  this recipe. Sensor timestamps later took the store to version 3 non-additively, on their
  own terms — see [data-integrity-store-schema.md][store-schema] section 2.)

[store-schema]: data-integrity-store-schema.md
[metrics-provenance]: data-integrity-metrics.md#timestamp-provenance
